from knowledge.rules import ROLE_WEIGHTS
class KnowledgeEngine:
    def infer(self,snapshot,congestion):
        ctx=congestion['context'];scores=ctx['lane_scores'];roles=snapshot.get('role_counts',{})
        emergency_lanes=[k for k,v in snapshot['lanes'].items() if v.get('role_counts',{}).get('emergency',0)>0]
        priority=max(emergency_lanes,key=lambda k:scores[k]) if emergency_lanes else ctx['busiest_lane']
        return {'time_period':ctx['time_period'],'time_weight':ctx['time_weight'],
                'weighted_vehicle_load':round(sum(n*ROLE_WEIGHTS.get(k,1) for k,n in roles.items()),2),
                'role_counts':roles,'lane_scores':scores,'busiest_lane':ctx['busiest_lane'],
                'priority_lane':priority,'emergency_present':bool(emergency_lanes),'emergency_lanes':emergency_lanes,
                'inferred_state':congestion['alert_state'],'overall_state':congestion['state'],'overall_score':congestion['score'],'alert_score':congestion['alert_score'],'rules_fired':['SPATIAL_GRID_OCCUPANCY','CAPACITY_SATURATION','TEMPORAL_MOTION','CORROBORATED_DENSITY','INTERSECTION_MEAN','LANE_ALERT','ROLE_WEIGHTING','TIME_WEIGHTING','STATE_THRESHOLD'],
                'explanation':'Corroborated lane load and measured motion; average lane pressure determines overall state, while the busiest lane determines signal and network alerts.'}
