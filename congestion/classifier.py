"""Independent lane scores, intersection-wide average, and separate peak alert."""
import time
from knowledge.ontology import TrafficOntology,TemporalGrid
from knowledge.rules import TIME_WEIGHTS,pressure


class CongestionClassifier:
    def __init__(self,impeded_at=35,gridlocked_at=70,broadcast_at=80,hold_seconds=.75):
        self.impeded_at=impeded_at;self.gridlocked_at=gridlocked_at;self.broadcast_at=broadcast_at
        self.temporal=TemporalGrid(hold_seconds)
    def reset(self):self.temporal.reset()
    def classify(self,snapshot,now=None):
        now=time.monotonic() if now is None else now
        period=TrafficOntology.time_period(int(snapshot.get('hour',12)));weight=TIME_WEIGHTS[period]
        lanes=snapshot.get('lanes',{});scores={};raw_scores={};details={}
        for key,lane in lanes.items():
            p=pressure(lane);raw_scores[key]=p['score']
            scores[key]=round(self.temporal.observe(key,min(100,p['score']*weight),lane.get('grid_cells',[]),now),2)
            details[key]={**p,'raw_score':round(p['score'],2),'score':scores[key],'state':self.state(scores[key])}
        directions={}
        for name in ('ascending','descending'):
            values=[]
            for key,lane in lanes.items():
                if lane.get('direction')==name:
                    values.append(scores[key])
                elif lane.get('direction','unknown')=='unknown':
                    subset=lane.get('direction_details',{}).get(name,{})
                    score=pressure(subset)['score']
                    values.append(self.temporal.observe(key+':'+name,min(100,score*weight),subset.get('grid_cells',[]),now))
            # Each approach still exposes its most affected lane.
            directions[name]=round(max(values,default=0.),2)
        worst=max(scores.values(),default=0.)
        mean=round(sum(scores.values())/len(scores),2) if scores else 0.
        busiest=max(scores,key=scores.get) if scores and worst>0 else None
        return {'state':self.state(mean),'score':mean,
                'alert_score':worst,'alert_state':self.state(worst),'alert_active':worst>=self.broadcast_at,
                'average_occupancy':snapshot.get('average_occupancy',0),
                'direction_scores':directions,'direction_states':{k:self.state(v) for k,v in directions.items()},
                'thresholds':{'impeded_at':self.impeded_at,'gridlocked_at':self.gridlocked_at,'broadcast_at':self.broadcast_at},
                'context':{'time_period':period,'time_weight':weight,'raw_lane_pressure':round(max(raw_scores.values(),default=0),2),
                           'mean_lane_pressure':mean,'worst_lane_pressure':worst,'lane_scores':scores,'lane_details':details,'busiest_lane':busiest},
                'reasons':[f'Intersection congestion: {mean:.1f}% (all monitored lanes)',
                           f'Busiest lane: {busiest or "none"} ({worst:.1f}%)',
                           f'{period.replace("_"," ").title()} ×{weight:.2f}; vehicle capacity, corroborated occupancy, grid and measured motion',
                           'Lane alerts remain independent of the overall average.']}
    def state(self,score):
        return 'Gridlocked' if score>=self.gridlocked_at else 'Impeded' if score>=self.impeded_at else 'Fluid'


def operational_congestion(congestion):
    """The network and signal controller use the independent peak-lane risk.

    Preserve the existing network schema and include the overall score locally.
    """
    return {**congestion,'score':congestion['alert_score'],'state':congestion['alert_state'],
            'overall_score':congestion['score'],'overall_state':congestion['state']}
