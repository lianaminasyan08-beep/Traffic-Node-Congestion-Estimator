"""Offline YOLOv8n detection. Names also support explicitly trained vehicle-role models."""
import os, time
from pathlib import Path
os.environ.setdefault('YOLO_OFFLINE','true')
os.environ.setdefault('YOLO_AUTOINSTALL','false')
VEHICLE_CLASSES={2:'car',3:'motorcycle',5:'bus',7:'truck'}
EMERGENCY={'ambulance','police_car','fire_truck','fire_engine','emergency_vehicle','emergency'}
PUBLIC={'bus','minibus','public_transport','tram'}
PRIVATE={'car','motorcycle','truck','van','taxi','private_vehicle'}
def class_role(name):
    name=name.lower().replace(' ','_').replace('-','_')
    if name in EMERGENCY:return 'emergency'
    if name in PUBLIC:return 'public'
    if name in PRIVATE:return 'private'
    return None

class VehicleDetector:
    def __init__(self, model_path, confidence=.25, imgsz=640, device='cpu', cpu_threads=4):
        self.path=Path(model_path);self.confidence=confidence;self.imgsz=imgsz;self.device=device;self.cpu_threads=cpu_threads;self.model=None
    def load(self):
        if not self.path.is_file():raise FileNotFoundError(f'Local model not found: {self.path}')
        from ultralytics import YOLO, settings
        if str(self.device).lower() == 'cpu':
            import torch
            torch.set_num_threads(self.cpu_threads)
        settings.update({'sync':False})
        self.model=YOLO(str(self.path),task='detect')
        self.classes={int(i):str(name) for i,name in self.model.names.items() if class_role(str(name))}
        if not self.classes:raise ValueError('Model has no supported vehicle labels')
        self.model.fuse()
    def detect(self,frame):
        start=time.perf_counter()
        result=self.model.predict(frame,conf=self.confidence,verbose=False,classes=list(self.classes),imgsz=self.imgsz,device=self.device)[0]
        detections=[]
        for b in result.boxes:
            cls=int(b.cls.item());name=self.classes[cls].lower().replace(' ','_')
            detections.append({'bbox':tuple(int(v) for v in b.xyxy[0].tolist()),'class_id':cls,'class_name':name,'role':class_role(name),'role_source':'model_label','confidence':float(b.conf.item())})
        return detections,(time.perf_counter()-start)*1000
