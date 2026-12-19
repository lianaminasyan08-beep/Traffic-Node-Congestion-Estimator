"""Local signal plan for a simulated intersection. No real traffic-light I/O.

Plans are applied automatically to the virtual controller when a phase completes.
Never changes physical lights, and no peer message can actuate this controller.
"""
class SignalController:
    def recommend(self,decision,snapshot):
        state=decision['inferred_state'];lane=decision.get('priority_lane')
        emergency=decision.get('emergency_present',False)
        green=60 if emergency else 55 if state=='Gridlocked' else 40 if state=='Impeded' else 30
        return {'phase':'EMERGENCY_PRIORITY' if emergency else 'PRIORITY_'+lane.upper() if lane and state!='Fluid' else 'BASELINE_CYCLE',
                'priority_lane':lane,'green_seconds':green,
                'reason':'Emergency classification prioritizes its lane.' if emergency else 'Extend the most congested approach.' if state!='Fluid' else 'Maintain baseline cycle.',
                'mode':'simulated_plan'}
    def emergency_override(self,lane_id):
        return {'phase':'EMERGENCY_PRIORITY','priority_lane':lane_id,'green_seconds':60,'reason':'Operator-provided simulated emergency priority.','mode':'simulated_plan'}

class VirtualSignalCycle:
    def __init__(self,lane_ids):
        self.lanes=list(lane_ids);self.index=-1;self.phase='ALL_RED';self.until=None
    def update(self,plan,now):
        if self.until is None:self.until=now+1
        # Use next scheduled lane (fair round robin), with adaptive green duration
        # for the busiest approach; yellow and all-red always separate greens.
        if now>=self.until:
            if self.phase=='GREEN':self.phase='YELLOW';self.until=now+3
            elif self.phase=='YELLOW':self.phase='ALL_RED';self.until=now+1
            else:
                self.index=(self.index+1)%len(self.lanes);self.phase='GREEN'
                lane=self.lanes[self.index]
                self.until=now+(plan['green_seconds'] if lane==plan.get('priority_lane') else 30)
        return {'phase':self.phase,'lane':self.lanes[self.index] if self.index>=0 and self.phase!='ALL_RED' else None,
                'remaining_seconds':max(0,round(self.until-now,1)),
                'mode':'simulation_only'}
