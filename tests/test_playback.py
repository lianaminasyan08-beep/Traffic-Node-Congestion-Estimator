"""Regression tests for recorded-rate playback and independent analytics."""
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np

from detection.overlay import OverlaySnapshot, fit_frame
from detection.tracker import VehicleTracker
from traffic.playback import FramePacket, LatestFrame, PlaybackClock, display_stride, sanitize_fps


class PlaybackTests(unittest.TestCase):
    def test_recorded_rate_and_no_catchup(self):
        clock = PlaybackClock()
        self.assertEqual(clock.deadline(0, 10), 10)
        clock.presented(0, 10)
        self.assertAlmostEqual(clock.deadline(1/30, 10.005), 10+1/30)
        # If a frame is unavoidably late, don't send subsequent frames in a burst.
        self.assertEqual(clock.deadline(1/30, 10.3), 10.3)
        clock.presented(1/30, 10.3)
        self.assertAlmostEqual(clock.deadline(2/30, 10.305), 10.3+1/30)
        clock.reset()
        self.assertEqual(clock.deadline(0, 12), 12)

    def test_fps_validation_and_explicit_cap(self):
        for bad in (float('nan'), float('inf'), -1, 0, None):
            self.assertEqual(sanitize_fps(bad), 25)
        self.assertEqual(sanitize_fps(29.97), 29.97)
        self.assertEqual(display_stride(30, 0), 1)
        self.assertEqual(display_stride(60, 30), 2)
        self.assertEqual(display_stride(25, 30), 1)

    def test_mailbox_never_queues_stale_input(self):
        slot = LatestFrame()
        stop = threading.Event()
        for i in range(30):
            slot.publish(FramePacket(1, i, i/30, None))
        serial, packet = slot.receive(0, stop)
        self.assertEqual((serial, packet.index), (30, 29))
        self.assertIsNone(slot.receive(serial, stop, timeout=.001)[1])
        slot.clear()
        self.assertIsNone(slot.receive(0, stop, timeout=.001)[1])
        slot.publish(FramePacket(2, 0, 0, None))
        self.assertEqual(slot.receive(serial, stop)[1].generation, 2)
        stop.set()
        self.assertIsNone(slot.receive(0, stop)[1])

    def test_optical_flow_and_generation_guard(self):
        rng = np.random.default_rng(9)
        img = np.zeros((180, 320, 3), np.uint8)
        img[60:105, 80:140] = rng.integers(10, 245, (45, 60, 3), dtype=np.uint8)
        vehicle = {'bbox': (80,60,140,105), 'track_id': 1, 'class_name': 'car',
                   'role': 'private', 'direction': 'ascending'}
        packet = FramePacket(1,0,0,img)
        self.assertEqual(fit_frame(np.zeros((600,800,3),np.uint8),960,540).shape[:2],(540,720))
        self.assertEqual(fit_frame(img,960,540).shape,img.shape)
        self.assertEqual(OverlaySnapshot.from_analysis(packet,[]).project(packet),([], 'empty'))
        overlay = OverlaySnapshot.from_analysis(packet,[vehicle])
        self.assertEqual(overlay.project(packet),([vehicle],'detected'))
        moved = cv2.warpAffine(img, np.float32([[1,0,8],[0,1,-4]]),(320,180))
        boxes,state = overlay.project(FramePacket(1,1,.04,moved))
        self.assertEqual(state,'tracked')
        self.assertEqual(len(boxes),1)
        for x,y in zip(boxes[0]['bbox'],(88,56,148,101)):
            self.assertLessEqual(abs(x-y),3)
        self.assertEqual(overlay.project(FramePacket(1,40,1.6,moved)),([], 'pending'))
        self.assertEqual(overlay.project(FramePacket(2,0,0,img)),([], 'pending'))

    def test_sampled_motion_association(self):
        tracker = VehicleTracker(max_distance=50)
        ids=[]
        for t,x in [(0,0),(.15,30),(.5,105),(.8,165)]:
            result=tracker.update([{'bbox':(x,20,x+30,55),'class_id':2,'class_name':'car'}],t)
            ids.append(result[0]['track_id'])
        self.assertEqual(len(set(ids)),1)

    def test_video_clock_when_detector_is_slow(self):
        # Isolate the Flask singleton, fake slow model and temp data from P2P tests.
        with tempfile.TemporaryDirectory() as folder:
            env={**os.environ,'P2P_TRANSPORT':'off','TRAFFIC_LEDGER':str(Path(folder)/'traffic.jsonl'),
                 'FRAME_WIDTH':'320','FRAME_HEIGHT':'180','STREAM_FPS':'0'}
            result=subprocess.run([sys.executable,str(Path(__file__).with_name('playback_probe.py')),folder],
                                  cwd=Path(__file__).resolve().parent.parent,env=env,text=True,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=30)
            self.assertEqual(result.returncode,0,result.stdout)
            self.assertIn('PLAYBACK PASS',result.stdout)

if __name__=='__main__':
    unittest.main()
