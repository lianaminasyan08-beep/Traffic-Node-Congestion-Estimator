"""Isolated integration test: generated 30fps MP4 and intentionally slow stub detector.

This tests actual capture, MJPEG, thread isolation and restart, not YOLO accuracy.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import main

def run(folder):
    path=folder/'clock.mp4'
    out=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),30,(320,180))
    assert out.isOpened(), 'MP4 writer unavailable'
    rng=np.random.default_rng(42)
    texture=rng.integers(5,250,(35,45,3),dtype=np.uint8)
    for i in range(150):
        f=np.full((180,320,3),50,np.uint8)
        f[80:115,30+i%90:75+i%90]=texture
        out.write(f)
    out.release()
    weights=folder/'test-only.pt';weights.touch()
    # The stub has no YOLO-dependent state and is never used in production.
    main.VehicleDetector.load=lambda self:None
    def slow(self,image):
        time.sleep(.16)
        return [{'bbox':(30,80,75,115),'class_id':2,'class_name':'car',
                 'role':'private','confidence':.9}],160.
    main.VehicleDetector.detect=slow
    main.initialize(str(path),str(weights))
    try:
        seen={};start=None
        deadline=time.monotonic()+6
        while time.monotonic()<deadline:
            with main.state_lock:
                pb=dict(main.latest['playback']);metrics=dict(main.latest['processing'])
            if 'source_frame' in pb:
                now=time.monotonic()
                if start is None:start=now
                seen.setdefault(pb['source_frame'],now)
                if now-start>=2.1:break
            time.sleep(.004)
        # The camera is expected to play ~63 frames in 2.1s even though the detector
        # can handle only ~6 frames/s. Allow a modest tolerance on shared CI hardware.
        source_range=max(seen)-min(seen)
        measured=source_range/(max(seen.values())-min(seen.values()))
        assert 24<=measured<=32, f'wrong playback speed: {measured:.2f} FPS'
        assert len(seen)>=source_range-2, f'jumped source frames: {len(seen)} / {source_range}'
        assert metrics['frame_number']>=3 and metrics['frame_number']<source_range/2, metrics
        with main.app.test_client() as client:
            assert client.get('/').status_code==200
            assert client.get('/api/metrics').json['playback']['source_fps']==30
            response=client.get('/video_feed',buffered=False)
            assert b'Content-Type: image/jpeg' in next(response.response)
            response.close()
            before=pb['generation']
            assert client.post('/api/restart').status_code==200
        for _ in range(100):
            with main.state_lock: restarted=dict(main.latest['playback'])
            if restarted.get('generation',0)>before and restarted.get('source_frame',999)<8:break
            time.sleep(.015)
        else:raise AssertionError('Restart did not rewind source clock')
        print(f'PLAYBACK PASS: {measured:.2f} display FPS at 30 source FPS; {metrics["frame_number"]} analyzed, {len(seen)} displayed; restart and MJPEG passed')
    finally:
        main.shutdown()

if __name__=='__main__':
    run(Path(sys.argv[1]))
