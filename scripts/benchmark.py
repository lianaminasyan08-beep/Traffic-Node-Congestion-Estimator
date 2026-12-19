"""Measure real decode + inference + inference rules + overlays + JPEG; no remote APIs."""
import argparse,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('P2P_TRANSPORT','off')
os.environ.setdefault('TRAFFIC_LEDGER',str(ROOT/'data'/'benchmark.jsonl'))
import cv2
import numpy as np
import main
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--video');p.add_argument('--model');p.add_argument('--frames',type=int,default=120)
    p.add_argument('--warmup',type=int,default=10);p.add_argument('--demo',action='store_true');a=p.parse_args()
    if a.frames<1 or a.warmup<0:p.error('Choose positive frames and nonnegative warmup.')
    main.initialize(a.video,a.model,force_demo=a.demo,start_worker=False);samples=[]
    for i in range(a.frames+a.warmup):
        t=time.perf_counter()
        if a.demo:
            f,d=main.demo_frame(i);f=main.process_frame(f,d,source_frame=i,media_time=i/25)
        else:
            ok,f=main.capture.read()
            if not ok:
                main.reset_video();ok,f=main.capture.read()
            if not ok:raise RuntimeError('Unable to decode video')
            j=int(main.capture.get(cv2.CAP_PROP_POS_FRAMES))-1
            f=main.process_frame(f,source_frame=j,media_time=j/main.source_fps)
        ok,_=cv2.imencode('.jpg',f,[cv2.IMWRITE_JPEG_QUALITY,78])
        if not ok:raise RuntimeError('JPEG failed')
        if i>=a.warmup:samples.append((time.perf_counter()-t)*1000)
    p95=float(np.percentile(samples,95));print(f'Mode: {"SYNTHETIC, no YOLO" if a.demo else "real YOLO video"} | {len(samples)} frames | mean={np.mean(samples):.2f} ms | p95={p95:.2f} ms | max={max(samples):.2f} ms')
    print('Target p95 <100 ms:', 'PASS' if p95<100 else 'NOT MET')
    main.shutdown()
