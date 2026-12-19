"""Direction geometry regressions based on normalized positions in the reported highway view.

These are synthetic vehicle boxes approximating the screenshot, not YOLO accuracy tests.
"""
import unittest
from config import DEFAULT_LANES_PATH, DEMO_LANES_PATH, load_lane_settings, lane_profile_path
from traffic.lane_manager import LaneManager
from traffic.metrics import build_traffic_snapshot
from unittest.mock import patch


def vehicle(box, track_id, motion='descending'):
    x1,y1,x2,y2=box
    return {'bbox':box,'center':((x1+x2)/2,(y1+y2)/2),'class_name':'car',
            'track_id':track_id,'direction':motion,'speed_blps':0}


class HighwayDirectionTests(unittest.TestCase):
    def test_reported_vehicles_on_same_carriageway(self):
        # Video area is 1024×580 in the screenshot; these boxes use its
        # approximate pixel coordinates relative to the actual video area.
        lm=LaneManager(load_lane_settings(DEFAULT_LANES_PATH))
        ascending=[(181,391,275,459),(327,451,414,565),
                   (471,374,534,481),(568,492,669,580),
                   (562,389,618,445),(547,317,580,350)]
        descending=[(785,350,851,394),(850,335,908,371),
                    (637,292,656,313),(710,313,748,337)]
        for width,height in ((1024,580),(960,544),(480,272)):
            with self.subTest(size=(width,height)):
                boxes=[vehicle(tuple(round(v*(width/1024 if i%2==0 else height/580))
                                     for i,v in enumerate(b)),n,
                               'descending' if n<len(ascending) else 'ascending')
                       for n,b in enumerate(ascending+descending)]
                measured=lm.measure((height,width,3),boxes)
                self.assertEqual([b['direction'] for b in boxes],
                    ['ascending']*len(ascending)+['descending']*len(descending))
                snapshot=build_traffic_snapshot(measured,boxes)
                self.assertEqual(snapshot['direction_counts']['ascending'],len(ascending))
                self.assertEqual(snapshot['direction_counts']['descending'],len(descending))
                self.assertEqual(snapshot['vehicle_count'],len(boxes))

    def test_divider_and_nonroad_detections_are_neutral(self):
        lm=LaneManager(load_lane_settings(DEFAULT_LANES_PATH))
        # Center lies in a lane, but the road-contact point is in the median.
        median=vehicle((595,225,675,435),1)
        outside=vehicle((20,10,80,100),2)
        # Previously assigned metadata must not survive an unmatched observation.
        median['lane_id']='lane_2'
        result=lm.measure((580,1024,3),[median,outside])
        self.assertEqual(sum(l['vehicle_count'] for l in result.values()),0)
        self.assertTrue(all(v['direction']=='unknown' and 'lane_id' not in v
                            for v in (median,outside)))

    def test_clipped_bottom_and_right_edge_are_counted(self):
        lm=LaneManager(load_lane_settings(DEFAULT_LANES_PATH))
        left=vehicle((575,505,654,615),1)
        right=vehicle((980,470,1055,600),2,'ascending')
        measured=lm.measure((580,1024,3),[left,right])
        self.assertEqual(left['direction'],'ascending')
        self.assertEqual(right['direction'],'descending')
        self.assertEqual([v['vehicle_count'] for v in measured.values()],[1,1])

    def test_demo_profile_is_separate_and_custom_override_retained(self):
        with patch('config.CUSTOM_LANES_PATH',None):
            self.assertEqual(lane_profile_path(False),DEFAULT_LANES_PATH)
            self.assertEqual(lane_profile_path(True),DEMO_LANES_PATH)
            lm=LaneManager(load_lane_settings(DEMO_LANES_PATH))
            v=vehicle((10,40,40,65),1)
            self.assertEqual(lm.measure((100,100,3),[v])['lane_1']['vehicle_count'],1)
        with patch('config.CUSTOM_LANES_PATH','my-camera.json'):
            self.assertEqual(str(lane_profile_path(False)),'my-camera.json')
            self.assertEqual(str(lane_profile_path(True)),'my-camera.json')
