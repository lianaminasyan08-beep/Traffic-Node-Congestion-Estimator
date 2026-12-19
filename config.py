"""Configuration: local source paths, camera geometry, and node settings."""
import os, json, re
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
APP_HOST = os.getenv('TRAFFIC_HOST', '127.0.0.1')
APP_PORT = int(os.getenv('TRAFFIC_PORT', '5000'))
NODE_ID = os.getenv('TRAFFIC_NODE_ID', 'intersection_001')
VIDEO_PATH = os.getenv('TRAFFIC_VIDEO', str(BASE_DIR/'videos'/'video3.mp4'))
MODEL_PATH = os.getenv('TRAFFIC_MODEL', str(BASE_DIR/'models'/'yolov8n.pt'))
LEDGER_PATH = os.getenv('TRAFFIC_LEDGER', str(BASE_DIR/'data'/f'{re.sub(r"[^a-zA-Z0-9_.-]", "_",NODE_ID)}.jsonl'))
FRAME_WIDTH = int(os.getenv('FRAME_WIDTH','960'))
FRAME_HEIGHT = int(os.getenv('FRAME_HEIGHT','540'))
CONFIDENCE_THRESHOLD = float(os.getenv('YOLO_CONFIDENCE','0.25'))
YOLO_IMGSZ = int(os.getenv('YOLO_IMGSZ','640'))
YOLO_DEVICE = os.getenv('YOLO_DEVICE','cpu')
# Native video rate by default; an explicit cap samples at regular source intervals.
STREAM_FPS = max(0, int(os.getenv('STREAM_FPS','0')))
JPEG_QUALITY = max(45, min(95, int(os.getenv('JPEG_QUALITY','78'))))
OVERLAY_MAX_AGE = max(.1, min(1., float(os.getenv('OVERLAY_MAX_AGE','0.65'))))
YOLO_CPU_THREADS = max(1, int(os.getenv('YOLO_CPU_THREADS',str(min(4,os.cpu_count() or 1)))))

IMPEDED_THRESHOLD = 35
GRIDLOCKED_THRESHOLD = 70
CONGESTION_BROADCAST_THRESHOLD = 80
P2P_HOST = os.getenv('P2P_HOST','0.0.0.0')
P2P_PORT = int(os.getenv('P2P_PORT','5101'))
def parse_peers(raw):
    result=[]
    for item in raw.split(','):
        if item.strip():
            node,endpoint=item.strip().split('@',1);host,port=endpoint.rsplit(':',1)
            result.append({'id':node,'host':host,'port':int(port)})
    return result
P2P_PEERS=parse_peers(os.getenv('P2P_PEERS',''))  # legacy TCP only; libp2p default
DEMO_MODE = os.getenv('TRAFFIC_DEMO_MODE','off').lower()
DEFAULT_LANES_PATH = BASE_DIR/'lanes.json'
DEMO_LANES_PATH = BASE_DIR/'lanes.demo.json'
CUSTOM_LANES_PATH = os.getenv('TRAFFIC_LANES')
def lane_profile_path(demo=False):
    return Path(CUSTOM_LANES_PATH) if CUSTOM_LANES_PATH else (DEMO_LANES_PATH if demo else DEFAULT_LANES_PATH)

def load_lane_settings(path):
    settings = json.loads(Path(path).read_text(encoding='utf8'))
    if not isinstance(settings,dict) or not 1 <= len(settings) <= 32:
        raise ValueError('Configure 1–32 lanes in the lane profile')
    for key, lane in settings.items():
        if not 1 <= len(key) <= 64 or lane.get('direction') not in ('ascending','descending'):
            raise ValueError(f'Invalid lane id/direction: {key}')
        if not (0 < float(lane['capacity']) and 0 < float(lane['jam_occupancy']) <= 100):
            raise ValueError(f'Invalid calibration: {key}')
        if len(lane['polygon']) < 3 or any(len(p)!=2 or not all(0<=v<=1 for v in p) for p in lane['polygon']):
            raise ValueError(f'Invalid lane polygon: {key}')
    return settings

LANES_PATH = lane_profile_path(DEMO_MODE in ('1','true','yes','demo'))
LANE_SETTINGS = load_lane_settings(LANES_PATH)
LANE_CONFIG = {k:v['polygon'] for k,v in LANE_SETTINGS.items()}
