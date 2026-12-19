"""Programmatic spatial-temporal ontology: Lane -> GridCell -> Observation."""
from collections import deque
from statistics import median_low


class TrafficOntology:
    VEHICLE_ROLES={'emergency','public','private'}
    TRAFFIC_STATES={'Fluid','Impeded','Gridlocked'}
    @staticmethod
    def time_period(hour):
        return 'night' if hour<6 else 'morning_peak' if hour<10 else 'day' if hour<16 else 'evening_peak' if hour<20 else 'late_evening'


class TemporalGrid:
    """Short, bounded median window: isolated peaks do not become congestion."""
    def __init__(self,hold_seconds=.75):
        self.hold_seconds=hold_seconds;self.history={}
    def reset(self):self.history.clear()
    def observe(self,key,score,cells,now):
        history=self.history.setdefault(key,deque(maxlen=180))
        if history and now<history[-1][0]:history.clear()
        while history and now-history[0][0]>self.hold_seconds:
            history.popleft()
        history.append((now,score,tuple(cells)))
        # Two consecutive empty observations clear an old queue immediately.
        # A single missed detection amid a longer jam need not clear it.
        if len(history)>=2 and history[-1][1]==0 and history[-2][1]==0:
            history.clear();history.append((now,score,tuple(cells)))
        # Lower median avoids turning one anomalous peak among two samples
        # into a half-congested road. Sustained queues still rise promptly.
        return median_low(s for _,s,_ in history)
