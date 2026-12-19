"""Local edge node: camera -> YOLOv8n -> ontology -> ledger / libp2p."""
from __future__ import annotations
import argparse,atexit,os,threading,time
from collections import deque
from pathlib import Path
import cv2
import numpy as np
from flask import Flask,Response,jsonify,render_template,request
from automation.signal_controller import SignalController,VirtualSignalCycle
from congestion.classifier import CongestionClassifier
from detection.detector import VehicleDetector
from detection.roles import RoleAnnotations
from detection.tracker import VehicleTracker
from knowledge.inference import KnowledgeEngine
from ledger.event_logger import EventLedger
from networking.broadcaster import Broadcaster
from networking.factory import create_network
from networking.p2p_node import TrafficNode
from traffic.lane_manager import LaneManager
from traffic.metrics import build_traffic_snapshot
from config import *

app=Flask(__name__)
state_lock=threading.RLock();frame_condition=threading.Condition();stop_event=threading.Event();restart_event=threading.Event()
capture=None;model=None;current_jpeg=None;current_serial=0;frame_number=0;worker=None
latest={'status':'starting','mode':'initializing','node_id':NODE_ID,'congestion':{'state':'Unknown','score':0,'reasons':[]},'traffic':{},'signal':{},'network':{},'processing':{},'decision':{},'events':[]}
tracker=VehicleTracker();lanes=LaneManager(LANE_SETTINGS);classifier=CongestionClassifier()
knowledge=KnowledgeEngine();signal_controller=SignalController();virtual_cycle=VirtualSignalCycle(LANE_SETTINGS)
ledger=EventLedger(LEDGER_PATH);node=TrafficNode(NODE_ID)
network=create_network(node,ledger,NODE_ID,P2P_HOST,P2P_PORT,P2P_PEERS,CONGESTION_BROADCAST_THRESHOLD);broadcaster=Broadcaster(network,node,ledger)
last_state=None;last_above=False;last_emergency=set();last_sample=0.;emergency_until=0.;emergency_lane=None
demo_mode=False;source_fps=20.;annotations=RoleAnnotations();latencies=deque(maxlen=120)
STREAM_FPS=max(1,min(60,int(os.getenv('STREAM_FPS','25'))))
COLORS={'ascending':(162,210,69),'descending':(46,178,238),'unknown':(190,190,190)}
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
    global model,capture,demo_mode,worker,source_fps,annotations
    demo_mode=(DEMO_MODE in ('1','true','yes','demo')) if force_demo is None else force_demo
    if not demo_mode:
        source=resolve_video(video_path or VIDEO_PATH);weights=Path(model_path or MODEL_PATH).expanduser().resolve()
        if not weights.is_file():raise FileNotFoundError(f'Copy your existing yolov8n.pt to models/ or use --model: {weights}')
        capture=cv2.VideoCapture(str(source))
        if not capture.isOpened():raise RuntimeError(f'Could not open video: {source}')
        source_fps=capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(source_fps) or source_fps<=0:source_fps=25.
        model=VehicleDetector(weights,CONFIDENCE_THRESHOLD,YOLO_IMGSZ,YOLO_DEVICE);model.load()
        annotations=RoleAnnotations(annotation_path or os.getenv('TRAFFIC_ROLE_ANNOTATIONS'))
    network.start()
    with state_lock:latest.update(status='running',mode='DEMO · SYNTHETIC' if demo_mode else 'YOLOv8n · LOCAL VIDEO')
    ledger.append('NODE_STARTED',{'node_id':NODE_ID,'mode':latest['mode'],'p2p_port':P2P_PORT})
    if start_worker:
        worker=threading.Thread(target=video_worker,name='flowstate-video',daemon=True);worker.start()
def reset_video():
    tracker.reset();classifier.reset()
    if capture is not None:capture.set(cv2.CAP_PROP_POS_FRAMES,0)
def process_frame(frame,detections=None,source_frame=None,media_time=None):
    global last_state,last_above,last_emergency,last_sample,frame_number
    started=time.perf_counter();now=time.monotonic()
    frame=cv2.resize(frame,(FRAME_WIDTH,FRAME_HEIGHT))
    if detections is None:detections,inference_ms=model.detect(frame)
    else:inference_ms=0.
    annotations.apply(detections,source_frame or 0,frame.shape)
    tracked=tracker.update(detections,media_time if media_time is not None else now)
    lane_data=lanes.measure(frame.shape,tracked);snapshot=build_traffic_snapshot(lane_data,tracked)
    congestion=classifier.classify(snapshot,now);decision=knowledge.infer(snapshot,congestion)
    signal=signal_controller.recommend(decision,snapshot)
    with state_lock:manual_lane=emergency_lane if time.monotonic()<emergency_until else None
    if manual_lane:signal=signal_controller.emergency_override(manual_lane)
    cycle=virtual_cycle.update(signal,now)
    if hasattr(network,'observe'):network.observe(snapshot,congestion,decision)
    above=congestion['score']>=CONGESTION_BROADCAST_THRESHOLD
    crossed=above and not last_above
    changed=congestion['state']!=last_state
    if changed or crossed:
        event={'type':'TRAFFIC_STATE_CHANGED','node_id':NODE_ID,'state':congestion['state'],'score':congestion['score'],'decision':decision,'timestamp':time.time()}
        broadcaster.broadcast(event)
        if changed:ledger.append('TRAFFIC_STATE_CHANGED',event)
        if crossed:
            ledger.append('CONGESTION_THRESHOLD_EXCEEDED',{'threshold':80,'score':congestion['score'],'lane_scores':decision['lane_scores'],'direction_scores':congestion['direction_scores'],'action':'REROUTE','affected_intersection':NODE_ID})
    if last_above and not above:ledger.append('CONGESTION_CLEARED',{'score':congestion['score']})
    last_state=congestion['state'];last_above=above
    current_emergency=set(decision['emergency_lanes'])
    for lane in current_emergency-last_emergency:
        event={'type':'EMERGENCY_VEHICLE_REPORTED','node_id':NODE_ID,'lane_id':lane,'source':'classified_or_simulated_metadata','active_seconds':45,'timestamp':time.time()}
        ledger.append(event['type'],event);broadcaster.broadcast(event)
    last_emergency=current_emergency
    if now-last_sample>=5:
        ledger.append('TRAFFIC_OBSERVATION',{'state':congestion['state'],'score':congestion['score'],'lane_scores':decision['lane_scores'],'role_counts':snapshot['role_counts'],'signal_plan':signal})
        last_sample=now
    frame_number+=1
    for v in tracked:
        x1,y1,x2,y2=v['bbox'];color=COLORS[v['direction']]
        cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
        label=f"#{v['track_id']} {v['class_name']}"+(' EMERGENCY' if v['role']=='emergency' else '')
        cv2.putText(frame,label,(max(0,x1),max(18,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
    # Lane polygons and grid cells are NEVER rendered on the live feed.
    elapsed=(time.perf_counter()-started)*1000
    net=network.status() if hasattr(network,'status') else {}
    with state_lock:
        latest.update(status='running',error=None,congestion=congestion,traffic=snapshot,decision=decision,signal=signal,virtual_signal=cycle,
                      network={'connected_peers':network.peer_ids(),'broadcasts':net.get('messages_published',0),'last_event':broadcaster.last_event,
                               'transport':getattr(network,'transport_name','disabled'),'p2p':net,'received_messages':net.get('messages_received',len(node.recent(200)))},
                      processing={'inference_ms':round(inference_ms,2),'frame_processing_ms':round(elapsed,2),'frame_number':frame_number,'source_frame':source_frame,
                                  'fps':round(1000/max(elapsed,1),1)},events=ledger.recent(15),peer_messages=node.recent(10))
    return frame
def video_worker():
    global current_jpeg,current_serial
    last_output=None;frame_index=0;playback_start=time.perf_counter()
    interval=1/min(STREAM_FPS,source_fps)
    while not stop_event.is_set():
        started=time.perf_counter()
        try:
            if restart_event.is_set():
                restart_event.clear();reset_video();frame_index=0;playback_start=time.perf_counter()
                ledger.append('VIDEO_RESTARTED',{'node_id':NODE_ID})
            if demo_mode:
                frame,dets=demo_frame(frame_index);processed=process_frame(frame,dets,frame_index,frame_index*interval);frame_index+=1
            else:
                ok,frame=capture.read()
                if not ok:
                    reset_video();frame_index=0;playback_start=time.perf_counter();stop_event.wait(.05);continue
                frame_index=int(capture.get(cv2.CAP_PROP_POS_FRAMES))-1
                processed=process_frame(frame,source_frame=frame_index,media_time=frame_index/source_fps)
            ok,encoded=cv2.imencode('.jpg',processed,[cv2.IMWRITE_JPEG_QUALITY,78])
            if ok:
                t=time.perf_counter();latencies.append((t-started)*1000)
                with state_lock:
                    latest['processing'].update(frame_processing_ms=round(latencies[-1],2),p95_ms=round(float(np.percentile(latencies,95)),2),
                        samples=len(latencies),fps=round(1/(t-last_output),1) if last_output is not None and t>last_output else 0)
                last_output=t
                with frame_condition:current_jpeg=encoded.tobytes();current_serial+=1;frame_condition.notify_all()
            remaining=interval-(time.perf_counter()-started)
            if remaining>0:stop_event.wait(remaining)
            # Keep playback near native media time when inference is slower: skip
            # stale frames rather than queueing latency. Every processed frame is fresh.
            if not demo_mode:
                target_index=int((time.perf_counter()-playback_start)*source_fps)
                next_index=int(capture.get(cv2.CAP_PROP_POS_FRAMES))
                skip=max(0,target_index-next_index)
                for _ in range(min(skip,30)):
                    if not capture.grab():break
        except Exception as exc:
            with state_lock:latest.update(status='error',error=str(exc))
            stop_event.wait(.5)
def frame_generator():
    last=-1
    while not stop_event.is_set():
        with frame_condition:
            if not frame_condition.wait_for(lambda:(current_jpeg is not None and current_serial!=last) or stop_event.is_set(),timeout=2):continue
            if stop_event.is_set():return
            last=current_serial;data=current_jpeg
        yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'+data+b'\r\n'
@app.route('/')
def index():return render_template('index.html')
@app.route('/video_feed')
def video_feed():return Response(frame_generator(),mimetype='multipart/x-mixed-replace; boundary=frame')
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
