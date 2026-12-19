"""Cached spatial grid with exclusive lane assignment and clipped union occupancy."""
import cv2
import numpy as np
from detection.detector import class_role

DIRECTIONS=('ascending','descending','unknown')
ROLES=('emergency','public','private')

class LaneManager:
    def __init__(self,lane_config):
        self.config={k:(v if isinstance(v,dict) else {'polygon':v,'direction':'unknown','capacity':8,'jam_occupancy':45}) for k,v in lane_config.items()}
        self.shape=None
    def _prepare(self,shape):
        h,w=shape[:2];self.shape=(h,w)
        self.gw=min(w,240);self.gh=max(1,round(h*self.gw/w))
        self.polygons={};self.masks={};self.cells={}
        for key,lane in self.config.items():
            poly=np.array([(round(x*(w-1)),round(y*(h-1))) for x,y in lane['polygon']],dtype=np.int32)
            self.polygons[key]=poly
            small=np.rint(poly*np.array([self.gw/w,self.gh/h])).astype(np.int32)
            mask=np.zeros((self.gh,self.gw),np.uint8);cv2.fillPoly(mask,[small],1)
            self.masks[key]=mask.astype(bool)
            # Eight longitudinal slices × four lateral slices, clipped to the lane.
            x,y,bw,bh=cv2.boundingRect(small);cells=[]
            for row in range(8):
                for col in range(4):
                    x1=max(0,x+col*bw//4);x2=min(self.gw,x+(col+1)*bw//4)
                    y1=max(0,y+row*bh//8);y2=min(self.gh,y+(row+1)*bh//8)
                    area=int(mask[y1:y2,x1:x2].sum())
                    if area>=3:cells.append((y1,y2,x1,x2,area))
            self.cells[key]=cells
    def _summary(self,key,items):
        h,w=self.shape;lane=self.config[key];mask=self.masks[key]
        occupied=np.zeros_like(mask);counts={};roles={r:0 for r in ROLES}
        for v in items:
            name=v['class_name'];counts[name]=counts.get(name,0)+1
            role=v.get('role') or class_role(name) or 'private';roles[role]+=1
            x1,y1,x2,y2=v['bbox']
            x1=max(0,min(self.gw,int(x1*self.gw/w)));x2=max(0,min(self.gw,int(np.ceil(x2*self.gw/w))))
            y1=max(0,min(self.gh,int(y1*self.gh/h)));y2=max(0,min(self.gh,int(np.ceil(y2*self.gh/h))))
            occupied[y1:y2,x1:x2]=True
        occupied &= mask
        cells=[]
        for y1,y2,x1,x2,area in self.cells[key]:
            cells.append(round(100*int(occupied[y1:y2,x1:x2].sum())/area,1))
        speeds=[v['speed_blps'] for v in items if v.get('speed_blps') is not None]
        return {'vehicle_count':len(items),'occupancy':round(100*occupied.sum()/max(1,mask.sum()),2),
                'grid_occupancy':round(100*sum(c>=20 for c in cells)/max(1,len(cells)),2),
                'grid_cells':cells,'vehicle_classes':counts,'role_counts':roles,
                'capacity':lane['capacity'],'jam_occupancy':lane['jam_occupancy'],
                'motion_samples':len(speeds),'slow_fraction':sum(s<.20 for s in speeds)/len(speeds) if speeds else None,
                'mean_motion_blps':round(float(np.mean(speeds)),3) if speeds else None,
                'track_ids':[v['track_id'] for v in items]}
    def measure(self,shape,tracked):
        if self.shape!=tuple(shape[:2]):self._prepare(shape)
        buckets={key:[] for key in self.config}
        h,w=self.shape
        for v in tracked:
            # The bottom-center estimates contact with the road, unlike the
            # image-space center (which can overlap a neighboring carriageway).
            # Clip partly visible vehicles to the actual image border.
            x1,y1,x2,y2=map(float,v['bbox'])
            motion_direction=v.get('direction','unknown')
            v.pop('lane_id',None)
            v['direction']='unknown'
            if x2<=x1 or y2<=y1 or x2<=0 or y2<=0 or x1>=w or y1>=h:
                continue
            foot=((max(0.,x1)+min(w-1.,x2))/2,min(h-1.,y2))
            distance,key=max((cv2.pointPolygonTest(poly,foot,True),key)
                             for key,poly in self.polygons.items())
            # Never fall back to a center point across a divider/median.
            # Motion's up/down sign is camera-dependent, so outside calibrated
            # zones show neutral boxes and exclude the observation from counts.
            if distance<0:continue
            v['lane_id']=key
            expected=self.config[key]['direction']
            v['direction']=expected if expected!='unknown' else motion_direction
            buckets[key].append(v)
        data={}
        for key,items in buckets.items():
            expected=self.config[key]['direction'];row=self._summary(key,items)
            row['direction']=expected
            row['direction_counts']={d:sum(v['direction']==d for v in items) for d in DIRECTIONS}
            row['direction_details']={d:self._summary(key,[v for v in items if v['direction']==d]) for d in DIRECTIONS}
            data[key]=row
        return data
    def draw(self,frame):return frame
