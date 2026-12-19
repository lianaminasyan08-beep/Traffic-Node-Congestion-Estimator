"""Optional simulator-provided role annotations; normalized boxes per video frame.

The ordinary COCO model cannot identify emergency vehicles reliably. Explicit
simulator annotations (or trained emergency labels) supply that missing fact,
without claiming visual recognition where no evidence exists.
"""
import json
from pathlib import Path
from detection.detector import class_role
def iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-intersection
    return intersection/union if union else 0

class RoleAnnotations:
    def __init__(self,path=None):
        self.frames=json.loads(Path(path).read_text(encoding='utf8')) if path else {}
        if not isinstance(self.frames,dict):raise ValueError('Annotations must map video frame numbers to lists')
        for items in self.frames.values():
            for item in items:
                b=item['bbox']
                if item['role'] not in ('private','public','emergency') or len(b)!=4 or not all(0<=v<=1 for v in b) or b[0]>=b[2] or b[1]>=b[3]:
                    raise ValueError('Invalid simulated role annotation')
    def apply(self,detections,source_frame,shape):
        h,w=shape[:2]
        for d in detections:
            d.setdefault('role',class_role(d['class_name']) or 'private')
            d.setdefault('role_source','model_label')
        # Match the most overlapping annotation one-to-one, never create a fake detection.
        candidates=[]
        for aidx,a in enumerate(self.frames.get(str(source_frame),[])):
            box=[v*(w if i%2==0 else h) for i,v in enumerate(a['bbox'])]
            for didx,d in enumerate(detections):
                overlap=iou(box,d['bbox'])
                if overlap>=.50:candidates.append((-overlap,aidx,didx,a))
        seen_a=set();seen_d=set()
        for _,aidx,didx,a in sorted(candidates,key=lambda x:x[:3]):
            if aidx in seen_a or didx in seen_d:continue
            detections[didx].update(role=a['role'],role_source='simulation_annotation')
            seen_a.add(aidx);seen_d.add(didx)
        return detections
