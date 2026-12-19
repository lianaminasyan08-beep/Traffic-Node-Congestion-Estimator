"""Programmatic spatial-temporal ontology: Lane -> GridCell -> Observation."""
from collections import deque
class TrafficOntology:
    VEHICLE_ROLES={'emergency','public','private'}
    TRAFFIC_STATES={'Fluid','Impeded','Gridlocked'}
    @staticmethod
    def time_period(hour):
        return 'night' if hour<6 else 'morning_peak' if hour<10 else 'day' if hour<16 else 'evening_peak' if hour<20 else 'late_evening'

class TemporalGrid:
    """Bounded observations by lane with fast onset and short release smoothing."""
    def __init__(self,hold_seconds=1.5):
        self.hold_seconds=hold_seconds;self.history={}
    def reset(self):self.history.clear()
    def observe(self,key,score,cells,now):
        history=self.history.setdefault(key,deque(maxlen=180))
        while history and (now-history[0][0]>self.hold_seconds or now<history[-1][0]):
            history.popleft()
        history.append((now,score,tuple(cells)))
        # Immediate congestion detection; brief persistence across occlusions.
        return max(s for _,s,_ in history)
