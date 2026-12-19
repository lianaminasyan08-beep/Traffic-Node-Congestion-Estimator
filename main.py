"""Local edge node: camera -> YOLOv8n -> ontology -> ledger / libp2p."""
from __future__ import annotations
import argparse,atexit,os,threading,time
from collections import deque
from pathlib import Path
import cv2
import numpy as np
from flask import Flask,Response,jsonify,render_template,request
from automation.signal_controller import SignalController,VirtualSignalCycle
from congestion.classifier import CongestionClassifier,operational_congestion
from detection.detector import VehicleDetector
from detection.roles import RoleAnnotations
from detection.tracker import VehicleTracker
from detection.overlay import OverlaySnapshot,draw_vehicles,fit_frame
from knowledge.inference import KnowledgeEngine
from ledger.event_logger import EventLedger
from networking.broadcaster import Broadcaster
from networking.factory import create_network
from networking.p2p_node import TrafficNode
from traffic.lane_manager import LaneManager
from traffic.metrics import build_traffic_snapshot
from traffic.playback import FramePacket,LatestFrame,PlaybackClock,sanitize_fps,display_stride
from config import *

app=Flask(__name__)
state_lock=threading.RLock();frame_condition=threading.Condition();stop_event=threading.Event();restart_event=threading.Event()
capture=None;model=None;current_jpeg=None;current_serial=0;frame_number=0;worker=None;analysis_thread=None
latest={'status':'starting','mode':'initializing','node_id':NODE_ID,'congestion':{'state':'Unknown','score':0,'reasons':[]},'traffic':{},'signal':{},'network':{},'processing':{},'playback':{},'decision':{},'events':[]}
tracker=VehicleTracker();lanes=LaneManager(LANE_SETTINGS);classifier=CongestionClassifier()
knowledge=KnowledgeEngine();signal_controller=SignalController();virtual_cycle=VirtualSignalCycle(LANE_SETTINGS)
ledger=EventLedger(LEDGER_PATH);node=TrafficNode(NODE_ID)
network=create_network(node,ledger,NODE_ID,P2P_HOST,P2P_PORT,P2P_PEERS,CONGESTION_BROADCAST_THRESHOLD);broadcaster=Broadcaster(network,node,ledger)
last_state=None;last_overall_state=None;last_above=False;last_emergency=set();last_sample=0.;emergency_until=0.;emergency_lane=None
demo_mode=False;source_fps=20.;annotations=RoleAnnotations();latencies=deque(maxlen=120)
mailbox=LatestFrame();overlay_lock=threading.Lock();overlay=None;generation=0
source_frame_count=0

def demo_frame(index):
    h,w=FRAME_HEIGHT,FRAME_WIDTH;f=np.full((h,w,3),(30,34,38),dtype=np.uint8)
    cv2.rectangle(f,(0,int(h*.30)),(w,h),(65,68,65),-1)
    cv2.line(f,(w//2,int(h*.3)),(w//2,h),(180,180,180),2)
    detections=[]
    # Deliberately asymmetric demo: stationary packed ascending side, free descending.
    for i in range(9):
        if i<8:
            x=int(w*(.10+.18*(i%2)));y=int(h*(.39+.14*(i//2)))
        else:
            x=int(w*.70);y=int(h*.36+(index*4)%int(h*.50))
        bw,bh=int(w*.11),int(h*.12)
        box=(x,y,x+bw,y+bh)
        detections.append({'bbox':box,'class_id':2,'class_name':'car','confidence':.95,'role':'private'})
        cv2.rectangle(f,(x,y),(x+bw,y+bh),(130,145,168),-1)
        cv2.rectangle(f,(x+8,y+7),(x+bw-8,y+20),(190,203,210),-1)
    return f,detections

def resolve_video(path):
    p=Path(path).expanduser()
    if p.is_file():return p.resolve()
    candidates=[p for p in (BASE_DIR/'videos').glob('*') if p.suffix.lower() in ('.mp4','.avi','.mov','.mkv','.webm') and p.is_file()]
    if path==VIDEO_PATH and Path(path)==BASE_DIR/'videos'/'video3.mp4' and len(candidates)==1:return candidates[0].resolve()
    raise FileNotFoundError(f'Video not found: {path}. Use --video "C:\\path\\video.mp4" or put one video in videos/.')
def initialize(video_path=None,model_path=None,force_demo=None,annotation_path=None,start_worker=True):
    global model,capture,demo_mode,worker,analysis_thread,source_fps,annotations,source_frame_count
    global LANE_SETTINGS,LANE_CONFIG,lanes,virtual_cycle
    demo_mode=(DEMO_MODE in ('1','true','yes','demo')) if force_demo is None else force_demo
    # Select the matching geometry before the worker starts, including --demo
    # overrides of the environment's default. Explicit TRAFFIC_LANES is retained.
    profile=lane_profile_path(demo_mode)
    LANE_SETTINGS=load_lane_settings(profile)
    LANE_CONFIG={k:v['polygon'] for k,v in LANE_SETTINGS.items()}
    lanes=LaneManager(LANE_SETTINGS);virtual_cycle=VirtualSignalCycle(LANE_SETTINGS)
    print(f'Lane profile: {profile}',flush=True)
    if not demo_mode:
        source=resolve_video(video_path or VIDEO_PATH);weights=Path(model_path or MODEL_PATH).expanduser().resolve()
        if not weights.is_file():raise FileNotFoundError(f'Copy your existing yolov8n.pt to models/ or use --model: {weights}')
        capture=cv2.VideoCapture(str(source))
        if not capture.isOpened():raise RuntimeError(f'Could not open video: {source}')
        source_fps=sanitize_fps(capture.get(cv2.CAP_PROP_FPS))
        count=capture.get(cv2.CAP_PROP_FRAME_COUNT)
        source_frame_count=int(count) if np.isfinite(count) and count>0 else 0
        model=VehicleDetector(weights,CONFIDENCE_THRESHOLD,YOLO_IMGSZ,YOLO_DEVICE,YOLO_CPU_THREADS);model.load()
        annotations=RoleAnnotations(annotation_path or os.getenv('TRAFFIC_ROLE_ANNOTATIONS'))
    network.start()
    with state_lock:latest.update(status='running',mode='DEMO · SYNTHETIC' if demo_mode else 'YOLOv8n · LOCAL VIDEO')
    ledger.append('NODE_STARTED',{'node_id':NODE_ID,'mode':latest['mode'],'p2p_port':P2P_PORT})
    if start_worker:
        # Keep OpenCV image operations from competing with every CPU inference thread.
        cv2.setNumThreads(1)
        analysis_thread=threading.Thread(target=analysis_worker,name='flowstate-analysis',daemon=True)
        worker=threading.Thread(target=video_worker,name='flowstate-video',daemon=True)
        analysis_thread.start();worker.start()
def reset_video():
    tracker.reset();classifier.reset()
    if capture is not None:capture.set(cv2.CAP_PROP_POS_FRAMES,0)
def process_frame(frame,detections=None,source_frame=None,media_time=None):
    # Synchronous interface for the benchmark and existing P2P simulation harness.
    frame=fit_frame(frame,FRAME_WIDTH,FRAME_HEIGHT) if detections is None else frame.copy()
    tracked=analyze_frame(frame,detections,source_frame,media_time)
    return draw_vehicles(frame,tracked)

def analyze_frame(frame,detections=None,source_frame=None,media_time=None,inference_ms=0.,started=None,epoch=None):
    global last_state,last_overall_state,last_above,last_emergency,last_sample,frame_number
    started=time.perf_counter() if started is None else started;now=time.monotonic()
    if detections is None:detections,inference_ms=model.detect(frame)
    annotations.apply(detections,source_frame or 0,frame.shape)
    tracked=tracker.update(detections,media_time if media_time is not None else now)
    lane_data=lanes.measure(frame.shape,tracked);snapshot=build_traffic_snapshot(lane_data,tracked)
    congestion=classifier.classify(snapshot,now);decision=knowledge.infer(snapshot,congestion)
    signal=signal_controller.recommend(decision,snapshot)
    with state_lock:manual_lane=emergency_lane if time.monotonic()<emergency_until else None
    if manual_lane:signal=signal_controller.emergency_override(manual_lane)
    cycle=virtual_cycle.update(signal,now)
    operational=operational_congestion(congestion)
    if hasattr(network,'observe'):network.observe(snapshot,operational,decision)
    above=operational['score']>=CONGESTION_BROADCAST_THRESHOLD
    crossed=above and not last_above
    changed=operational['state']!=last_state
    if changed or crossed:
        event={'type':'TRAFFIC_STATE_CHANGED','node_id':NODE_ID,'state':operational['state'],'score':operational['score'],'overall_state':congestion['state'],'overall_score':congestion['score'],'decision':decision,'timestamp':time.time()}
        broadcaster.broadcast(event)
        if changed:ledger.append('TRAFFIC_STATE_CHANGED',event)
        if crossed:
            ledger.append('CONGESTION_THRESHOLD_EXCEEDED',{'threshold':CONGESTION_BROADCAST_THRESHOLD,'score':operational['score'],'overall_score':congestion['score'],'lane_scores':decision['lane_scores'],'direction_scores':congestion['direction_scores'],'action':'REROUTE','affected_intersection':NODE_ID})
    if last_above and not above:ledger.append('CONGESTION_CLEARED',{'score':operational['score'],'overall_score':congestion['score']})
    last_state=operational['state'];last_above=above
    if congestion['state']!=last_overall_state:
        ledger.append('OVERALL_STATE_CHANGED',{'state':congestion['state'],'score':congestion['score'],
                      'alert_state':operational['state'],'alert_score':operational['score']})
        last_overall_state=congestion['state']
    current_emergency=set(decision['emergency_lanes'])
    for lane in current_emergency-last_emergency:
        event={'type':'EMERGENCY_VEHICLE_REPORTED','node_id':NODE_ID,'lane_id':lane,'source':'classified_or_simulated_metadata','active_seconds':45,'timestamp':time.time()}
        ledger.append(event['type'],event);broadcaster.broadcast(event)
    last_emergency=current_emergency
    if now-last_sample>=5:
        ledger.append('TRAFFIC_OBSERVATION',{'state':congestion['state'],'score':congestion['score'],'alert_state':operational['state'],'alert_score':operational['score'],'lane_scores':decision['lane_scores'],'role_counts':snapshot['role_counts'],'signal_plan':signal})
        last_sample=now
    frame_number+=1
    elapsed=(time.perf_counter()-started)*1000
    net=network.status() if hasattr(network,'status') else {}
    with state_lock:
        latest.update(status='running',error=None,congestion=congestion,traffic=snapshot,decision=decision,signal=signal,virtual_signal=cycle,
                      network={'connected_peers':network.peer_ids(),'broadcasts':net.get('messages_published',0),'last_event':broadcaster.last_event,
                               'transport':getattr(network,'transport_name','disabled'),'p2p':net,'received_messages':net.get('messages_received',len(node.recent(200)))},
                      processing={'inference_ms':round(inference_ms,2),'frame_processing_ms':round(elapsed,2),'frame_number':frame_number,'source_frame':source_frame,
                                  'fps':round(1000/max(elapsed,1),1),'generation':epoch,'media_time':media_time},events=ledger.recent(15),peer_messages=node.recent(10))
    return tracked

def begin_clip():
    """Called only by capture owner. The analyzer resets its own tracking on epoch change."""
    global generation,overlay
    with overlay_lock:
        generation+=1
        overlay=None
    mailbox.clear()
    with state_lock:
        latest['playback'].update(generation=generation,overlay_state='pending',analysis_age_ms=None)
    if capture is not None:capture.set(cv2.CAP_PROP_POS_FRAMES,0)
    return generation

def analysis_worker():
    """Run the single YOLO/ontology owner on fresh, timestamped frames."""
    global overlay
    last_serial=0;last_generation=None;last_completed=None
    while not stop_event.is_set():
        last_serial,packet=mailbox.receive(last_serial,stop_event)
        if packet is None:continue
        try:
            if packet.generation!=last_generation:
                tracker.reset();classifier.reset();latencies.clear()
                last_generation=packet.generation;last_completed=None
            started=time.perf_counter()
            if packet.detections is None:dets,inference_ms=model.detect(packet.image)
            else:dets,inference_ms=packet.detections,0.
            # A previous loop/restart must not publish obsolete detections.
            with overlay_lock:valid=packet.generation==generation
            if not valid or stop_event.is_set():continue
            tracked=analyze_frame(packet.image,dets,packet.index,packet.media_time,inference_ms,started,packet.generation)
            finished=time.perf_counter();latencies.append((finished-started)*1000)
            snapshot=OverlaySnapshot.from_analysis(packet,tracked)
            with overlay_lock:
                if packet.generation==generation:overlay=snapshot
            with state_lock:
                if latest['processing'].get('generation')==packet.generation:
                    latest['processing'].update(frame_processing_ms=round(latencies[-1],2),p95_ms=round(float(np.percentile(latencies,95)),2),
                        samples=len(latencies),fps=round(1/(finished-last_completed),1) if last_completed is not None and finished>last_completed else 0)
            last_completed=finished
        except Exception as exc:
            with state_lock:latest.update(status='error',error=f'Analysis: {exc}')
            stop_event.wait(.25)

def video_worker():
    """Decode and present a native-rate clip independently from analysis speed."""
    global current_jpeg,current_serial
    clock=PlaybackClock();frame_index=0;previous_media=None;pts_offset=None;display_times=deque(maxlen=30)
    stride=display_stride(source_fps,STREAM_FPS)
    epoch=begin_clip()
    while not stop_event.is_set():
        try:
            if restart_event.is_set():
                restart_event.clear();epoch=begin_clip();frame_index=0;clock.reset();display_times.clear();previous_media=None;pts_offset=None
                ledger.append('VIDEO_RESTARTED',{'node_id':NODE_ID})
            if demo_mode:
                frame,dets=demo_frame(frame_index)
            else:
                ok,frame=capture.read();dets=None
                if not ok:
                    if frame_index==0:raise RuntimeError('Cannot decode first video frame')
                    # Native EOF loop: no jumps forward while inference is busy.
                    epoch=begin_clip();frame_index=0;clock.reset();display_times.clear();previous_media=None;pts_offset=None
                    if stop_event.wait(.01):break
                    continue
            media_time=frame_index/source_fps
            if not demo_mode:
                pts=capture.get(cv2.CAP_PROP_POS_MSEC)/1000
                if np.isfinite(pts) and pts>=0:
                    if pts_offset is None:pts_offset=pts-media_time
                    candidate=pts-pts_offset
                    if candidate>=0 and (previous_media is None or candidate>previous_media):
                        media_time=candidate
                if previous_media is not None and media_time<=previous_media:
                    media_time=previous_media+stride/source_fps
            previous_media=media_time
            frame=fit_frame(frame,FRAME_WIDTH,FRAME_HEIGHT)
            packet=FramePacket(epoch,frame_index,media_time,frame,dets)
            # Schedule from source timestamps, even if YOLO is much slower.
            due=clock.deadline(media_time,time.perf_counter())
            # Let analysis work on the image before presentation when decode is ahead;
            # there is still only one pending frame and no inference backlog.
            mailbox.publish(packet)
            with overlay_lock:snapshot=overlay
            boxes,kind=snapshot.project(packet,OVERLAY_MAX_AGE) if snapshot is not None else ([], 'pending')
            shown=draw_vehicles(frame.copy(),boxes)
            ok,encoded=cv2.imencode('.jpg',shown,[cv2.IMWRITE_JPEG_QUALITY,JPEG_QUALITY])
            if not ok:raise RuntimeError('JPEG encoding failed')
            # Rendering is part of the frame budget, not an additional delay on top.
            while due>time.perf_counter() and not restart_event.is_set():
                if stop_event.wait(min(.05,max(0.,due-time.perf_counter()))):break
            if stop_event.is_set():break
            if restart_event.is_set():continue
            output=time.perf_counter();clock.presented(media_time,output)
            with frame_condition:
                current_jpeg=encoded.tobytes();current_serial+=1;frame_condition.notify_all()
            display_times.append(output)
            fps=round((len(display_times)-1)/(display_times[-1]-display_times[0]),1) if len(display_times)>1 else 0
            with state_lock:
                processing=latest['processing']
                analysis_age=media_time-processing.get('media_time',media_time) if processing.get('generation')==epoch and processing.get('media_time') is not None else None
                latest['playback']={'generation':epoch,'source_fps':round(source_fps,2),
                    'display_fps':fps,'source_frame':frame_index,'source_frame_count':source_frame_count,
                    'media_time':round(media_time,3),'duration':round(source_frame_count/source_fps,3) if source_frame_count else None,
                    'target_fps':round(source_fps/stride,2),'overlay_state':kind,'overlay_boxes':len(boxes),
                    'analysis_age_ms':round(max(0.,analysis_age)*1000) if analysis_age is not None else None,
                    'error':None}
            # Optional user-configured FPS cap only (not load-sensitive skipping).
            # At native rate stride is one and every decoded image is displayed.
            frame_index+=1
            for _ in range(stride-1):
                if not demo_mode and not capture.grab():break
                frame_index+=1
        except Exception as exc:
            with state_lock:latest['playback'].update(error=str(exc))
            stop_event.wait(.25)
def frame_generator():
    last=-1
    while not stop_event.is_set():
        with frame_condition:
            if not frame_condition.wait_for(lambda:(current_jpeg is not None and current_serial!=last) or stop_event.is_set(),timeout=2):continue
            if stop_event.is_set():return
            last=current_serial;data=current_jpeg
        yield b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(data)).encode('ascii')+b'\r\n\r\n'+data+b'\r\n'
@app.route('/')
def index():return render_template('index.html')
@app.route('/video_feed')
def video_feed():return Response(frame_generator(),mimetype='multipart/x-mixed-replace; boundary=frame',headers={'Cache-Control':'no-store, no-cache, must-revalidate','X-Accel-Buffering':'no'})
@app.route('/api/metrics')
@app.route('/metrics')
def metrics():
    with state_lock:return jsonify(latest)
@app.route('/api/health')
def health():
    with state_lock:return jsonify({'status':latest['status'],'mode':latest['mode'],'node_id':NODE_ID,'network':network.status().get('state')})
@app.route('/api/events')
def events():return jsonify(ledger.recent(100))
@app.route('/api/peers')
def peers():return jsonify({'node_id':NODE_ID,'peers':network.peer_ids(),'transport':getattr(network,'transport_name','disabled'),'messages':node.recent(50),'p2p':network.status()})
@app.route('/api/restart',methods=['POST'])
def restart():
    restart_event.set();return jsonify({'status':'queued'})
@app.route('/api/simulate/emergency',methods=['POST'])
def emergency():
    global emergency_until,emergency_lane
    data=request.get_json(silent=True) or {};lane=str(data.get('lane_id','lane_1'))
    if lane not in LANE_CONFIG:return jsonify({'status':'error','message':'Invalid lane'}),400
    with state_lock:emergency_lane=lane;emergency_until=time.monotonic()+45
    event={'type':'EMERGENCY_VEHICLE_REPORTED','node_id':NODE_ID,'lane_id':lane,'source':'dashboard_simulation','active_seconds':45,'timestamp':time.time()}
    ledger.append(event['type'],event);broadcaster.broadcast(event)
    return jsonify({'status':'ok','event':event})
def shutdown():
    stop_event.set()
    with frame_condition:frame_condition.notify_all()
    if worker and worker.is_alive():worker.join(timeout=4)
    if analysis_thread and analysis_thread.is_alive():analysis_thread.join(timeout=4)
    if capture is not None:capture.release()
    network.close()
atexit.register(shutdown)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Local-only traffic congestion edge node')
    parser.add_argument('--video',help='Local video file');parser.add_argument('--model',help='Local YOLOv8n weights')
    parser.add_argument('--annotations',help='Optional simulator role annotations JSON');parser.add_argument('--demo',action='store_true',default=None)
    args=parser.parse_args()
    try:initialize(args.video,args.model,args.demo,args.annotations)
    except Exception as exc:parser.exit(1,f'Startup failed: {exc}\n')
    print(f'Dashboard: http://{APP_HOST}:{APP_PORT}',flush=True)
    app.run(host=APP_HOST,port=APP_PORT,threaded=True,debug=False,use_reloader=False)
