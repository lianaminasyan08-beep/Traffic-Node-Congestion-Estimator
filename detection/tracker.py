"""One-to-one local association and timestamp-aware motion, in box lengths/s."""
import math,time
class VehicleTracker:
    def __init__(self,max_distance=75,max_missed=8,deadband=2):
        self.max_distance=max_distance;self.max_missed=max_missed;self.deadband=deadband;self.reset()
    def reset(self):
        self.tracks={};self.next_id=1
    @staticmethod
    def _center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def update(self,detections,timestamp=None):
        timestamp=time.monotonic() if timestamp is None else timestamp
        # Inference may sample fewer frames than playback. Match in media time,
        # not by assuming adjacent decoded frames.
        for tid,t in list(self.tracks.items()):
            gap=timestamp-t['samples'][-1][0]
            if gap<0 or gap>1.2:del self.tracks[tid]
        pairs=[]
        for tid,t in self.tracks.items():
            samples=t['samples'];gap=max(0.,timestamp-samples[-1][0])
            predicted=t['center']
            if len(samples)>=2:
                t0,p0=samples[-2];t1,p1=samples[-1];dt=t1-t0
                if dt>0:
                    advance=min(gap,.65)
                    predicted=tuple(p1[i]+max(-self.max_distance,min(self.max_distance,(p1[i]-p0[i])*advance/dt)) for i in range(2))
            radius=self.max_distance*min(2.,max(1.,gap/.25))
            for idx,d in enumerate(detections):
                if d['class_id']!=t['class_id']:continue
                c=self._center(d['bbox']);dist=math.dist(c,predicted)
                if dist<=radius:pairs.append((dist+.15*math.dist(c,t['center']),tid,idx))
        pairs.sort();used_t=set();used_d=set();assign={}
        for _,tid,idx in pairs:
            if tid not in used_t and idx not in used_d:
                assign[idx]=tid;used_t.add(tid);used_d.add(idx)
        for tid in list(self.tracks):
            if tid not in used_t:
                self.tracks[tid]['missed']+=1
                if self.tracks[tid]['missed']>self.max_missed:del self.tracks[tid]
        output=[]
        for idx,d in enumerate(detections):
            tid=assign.get(idx)
            if tid is None:tid=self.next_id;self.next_id+=1
            c=self._center(d['bbox']);old=self.tracks.get(tid,{})
            samples=[(t,p) for t,p in old.get('samples',[]) if timestamp-t<=1.2]+[(timestamp,c)]
            # Cap length independent of frame rate; retain direction when stopped.
            samples=samples[-60:];hist=[p for _,p in samples]
            direction=old.get('direction','unknown');speed=None
            if len(samples)>=3:
                dt=samples[-1][0]-samples[0][0]
                dy=hist[-1][1]-hist[0][1]
                if abs(dy)>=max(self.deadband, .08*max(1,d['bbox'][3]-d['bbox'][1])):
                    direction='descending' if dy>0 else 'ascending'
                if dt>=.35:
                    speed=math.dist(hist[-1],hist[0])/dt/max(1,d['bbox'][3]-d['bbox'][1])
            track={**d,'track_id':tid,'center':c,'history':hist,'samples':samples,'direction':direction,
                   'speed_blps':speed,'missed':0,'age':old.get('age',0)+1}
            if old.get('role_source')=='simulation_annotation' and d.get('role_source')!='simulation_annotation':
                track.update(role=old['role'],role_source='simulation_annotation')
            self.tracks[tid]=track;output.append(track)
        return output
