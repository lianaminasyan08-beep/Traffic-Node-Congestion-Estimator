import json,tempfile,time,unittest
from pathlib import Path
import numpy as np
from congestion.classifier import CongestionClassifier,operational_congestion
from detection.tracker import VehicleTracker
from detection.roles import RoleAnnotations
from detection.detector import class_role
from knowledge.inference import KnowledgeEngine
from knowledge.rules import pressure
from automation.signal_controller import SignalController,VirtualSignalCycle
from traffic.lane_manager import LaneManager
from traffic.metrics import build_traffic_snapshot
from ledger.event_logger import EventLedger

def lane(direction,occupancy=0,count=0,slow=1,capacity=10):
    return {'direction':direction,'occupancy':occupancy,'vehicle_count':count,'vehicle_classes':{'car':count},
            'role_counts':{'private':count,'public':0,'emergency':0},'capacity':capacity,'jam_occupancy':50,
            'grid_occupancy':min(100,occupancy*1.6),'slow_fraction':slow}
def snap(a,b,hour=12):return {'hour':hour,'lanes':{'lane_1':a,'lane_2':b},'role_counts':{}}
class ImprovementsTests(unittest.TestCase):
    def test_asymmetric_jam(self):
        s=snap(lane('ascending',45,9),lane('descending',5,1))
        c=CongestionClassifier().classify(s,1)
        self.assertEqual(c['direction_scores'],{'ascending':90.,'descending':10.})
        self.assertEqual(c['score'],50.);self.assertEqual(c['state'],'Impeded')
        self.assertEqual(c['alert_score'],90.);self.assertEqual(c['alert_state'],'Gridlocked')
        self.assertTrue(c['alert_active'])
        op=operational_congestion(c)
        self.assertEqual((op['score'],op['state'],op['overall_score']),(90.,'Gridlocked',50.))
        decision=KnowledgeEngine().infer(s,c)
        self.assertEqual(SignalController().recommend(decision,s)['green_seconds'],55)
        self.assertEqual(c['context']['mean_lane_pressure'],50.)
    def test_inverse_asymmetry(self):
        c=CongestionClassifier().classify(snap(lane('ascending',0,0),lane('descending',50,10)),1)
        self.assertEqual(c['direction_scores'],{'ascending':0.,'descending':100.})
        self.assertEqual(c['score'],50);self.assertEqual(c['alert_score'],100)
    def test_slow_vs_moving(self):
        self.assertGreater(pressure(lane('ascending',50,10,1))['score'],pressure(lane('ascending',50,10,0))['score'])
    def test_time_weight_and_threshold(self):
        s=snap(lane('ascending',37.5,7),lane('descending'),12)
        self.assertEqual(CongestionClassifier().classify(s,1)['alert_state'],'Gridlocked')
        self.assertFalse(CongestionClassifier().classify(s,1)['alert_active'])
        s['hour']=8;self.assertGreaterEqual(CongestionClassifier().classify(s,1)['alert_score'],80)
    def test_no_congestion_from_empty_road(self):
        self.assertEqual(CongestionClassifier().classify(snap(lane('ascending'),lane('descending'),8),1)['score'],0)
    def test_temporal_release(self):
        c=CongestionClassifier();jam=snap(lane('ascending',50,10),lane('descending'))
        clear=snap(lane('ascending'),lane('descending'))
        for t in (1,1.1,1.2):
            self.assertEqual(c.classify(jam,t)['alert_score'],100)
        # A missed detection is filtered, while two empty samples clear the jam.
        self.assertEqual(c.classify(clear,1.3)['alert_score'],100)
        self.assertEqual(c.classify(clear,1.4)['alert_score'],0)
        self.assertEqual(c.classify(jam,1.5)['alert_score'],0)
        self.assertEqual(c.classify(jam,1.6)['alert_score'],100)
        self.assertEqual(c.classify(clear,2.5)['alert_score'],0)

    def test_sparse_close_up_vehicles(self):
        # Even enormous nearby boxes/grid coverage must not dominate a quiet road.
        for slow in (0,None,1):
            one=lane('ascending',45,1,slow,capacity=8);one['grid_occupancy']=95
            two=lane('ascending',45,2,slow,capacity=8);two['grid_occupancy']=95
            c=CongestionClassifier().classify(snap(one,lane('descending'),18),1)
            self.assertLess(c['alert_score'],20)
            self.assertLess(c['score'],10)
            c=CongestionClassifier().classify(snap(two,lane('descending'),12),1)
            self.assertLess(c['alert_score'],35)
            self.assertFalse(c['alert_active'])

    def test_empty_lane_with_inconsistent_pixel_metrics(self):
        empty=lane('ascending',45,0,None,capacity=8);empty['grid_occupancy']=100
        c=CongestionClassifier().classify(snap(empty,lane('descending'),18),1)
        self.assertEqual(c['score'],0)
        self.assertEqual(c['alert_score'],0)

    def test_dense_free_flow_vs_queue(self):
        moving=lane('ascending',50,10,0);stopped=lane('ascending',50,10,1)
        c=CongestionClassifier().classify(snap(moving,lane('descending',50,10,0)),1)
        self.assertEqual(c['score'],30)
        self.assertFalse(c['alert_active'])
        c=CongestionClassifier().classify(snap(stopped,lane('descending',50,10,1)),1)
        self.assertEqual(c['score'],100)
        self.assertEqual(c['state'],'Gridlocked')
        self.assertTrue(c['alert_active'])

    def test_unknown_or_partial_motion_not_assumed_stopped(self):
        row=lane('ascending',50,10,None)
        self.assertLess(pressure(row)['score'],70)
        row['slow_fraction']=1;row['motion_samples']=1
        self.assertLess(pressure(row)['score'],70)
        row['motion_samples']=10
        self.assertEqual(pressure(row)['score'],100)

    def test_one_blocked_lane_never_hides_alert(self):
        lanes={name:lane('ascending' if i==0 else 'descending',50 if i==0 else 0,10 if i==0 else 0) for i,name in enumerate(('a','b','c','d'))}
        s={'hour':12,'lanes':lanes,'role_counts':{}}
        c=CongestionClassifier().classify(s,1)
        self.assertEqual(c['score'],25)
        self.assertEqual(c['state'],'Fluid')
        self.assertEqual(c['alert_score'],100)
        self.assertTrue(c['alert_active'])
        self.assertEqual(KnowledgeEngine().infer(s,c)['inferred_state'],'Gridlocked')

    def test_motion_direction(self):
        tr=VehicleTracker(max_distance=35)
        for n in range(5):
            out=tr.update([{'bbox':(0,100-n*6,20,120-n*6),'class_id':2,'class_name':'car'},
                           {'bbox':(80,60+n*6,100,80+n*6),'class_id':2,'class_name':'car'}],n*.2)
        self.assertEqual([v['direction'] for v in out],['ascending','descending'])
        self.assertGreater(out[0]['speed_blps'],.2)
    def test_lane_mask_and_stationary_color(self):
        left={'polygon':[[0,0],[.55,0],[.55,1],[0,1]],'direction':'ascending','capacity':5,'jam_occupancy':45}
        right={'polygon':[[.45,0],[1,0],[1,1],[.45,1]],'direction':'descending','capacity':5,'jam_occupancy':45}
        lm=LaneManager({'left':left,'right':right})
        v={'bbox':(10,10,45,45),'center':(27,27),'class_name':'car','track_id':1,'direction':'unknown','speed_blps':0}
        v2={**v,'track_id':2}
        row=lm.measure((100,100,3),[v,v2]);self.assertEqual(v['direction'],'ascending')
        self.assertEqual(sum(l['vehicle_count'] for l in row.values()),2)
        unique=lm.measure((100,100,3),[v])
        self.assertEqual(row['left']['occupancy'],unique['left']['occupancy']) # overlapping boxes never double count pixels
        self.assertTrue(row['left']['grid_cells']);self.assertEqual(row['right']['occupancy'],0)
        frame=np.zeros((100,100,3),np.uint8);self.assertTrue(np.array_equal(frame,lm.draw(frame)))
    def test_roles_annotations(self):
        self.assertEqual(class_role('ambulance'),'emergency');self.assertEqual(class_role('bus'),'public')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'roles.json';p.write_text(json.dumps({'0':[{'bbox':[.1,.1,.3,.3],'role':'emergency'}]}))
            obs=[{'bbox':(10,10,30,30),'class_name':'car'}]
            RoleAnnotations(p).apply(obs,0,(100,100,3))
            self.assertEqual(obs[0]['role'],'emergency')
    def test_emergency_inference(self):
        a=lane('ascending',10,1);a['role_counts']={'emergency':1};b=lane('descending',45,9)
        s=snap(a,b);s['role_counts']={'emergency':1,'private':9}
        c=CongestionClassifier().classify(s,1);decision=KnowledgeEngine().infer(s,c)
        self.assertEqual(decision['priority_lane'],'lane_1')
        self.assertEqual(SignalController().recommend(decision,s)['green_seconds'],60)
    def test_virtual_cycle(self):
        vc=VirtualSignalCycle(['lane_1','lane_2']);plan={'priority_lane':'lane_1','green_seconds':55}
        self.assertEqual(vc.update(plan,0)['phase'],'ALL_RED')
        s=vc.update(plan,1);self.assertEqual((s['phase'],s['lane'],s['remaining_seconds']),('GREEN','lane_1',55))
        self.assertEqual(vc.update(plan,56)['phase'],'YELLOW')
        self.assertEqual(vc.update(plan,59)['phase'],'ALL_RED')
        self.assertEqual(vc.update(plan,60)['lane'],'lane_2')
    def test_ledger_reopens(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'ledger.jsonl';EventLedger(p).append('EVENT',{'score':90})
            self.assertEqual(EventLedger(p).recent()[0]['payload']['score'],90)
if __name__=='__main__':unittest.main()
