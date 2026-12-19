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
CONFIDENCE_THRESHOLD = float(os.getenv('YOLO_CONFIDENCE','0.35'))
YOLO_IMGSZ = int(os.getenv('YOLO_IMGSZ','416'))
YOLO_DEVICE = os.getenv('YOLO_DEVICE','cpu')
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
LANES_PATH = Path(os.getenv('TRAFFIC_LANES', str(BASE_DIR/'lanes.json')))
LANE_SETTINGS = json.loads(LANES_PATH.read_text(encoding='utf8'))
if not isinstance(LANE_SETTINGS,dict) or not 1 <= len(LANE_SETTINGS) <= 32:
    raise ValueError('Configure 1–32 lanes in lanes.json')
for key, lane in LANE_SETTINGS.items():
    if not 1 <= len(key) <= 64 or lane.get('direction') not in ('ascending','descending'):
        raise ValueError(f'Invalid lane id/direction: {key}')
    if not (0 < float(lane['capacity']) and 0 < float(lane['jam_occupancy']) <= 100):
        raise ValueError(f'Invalid calibration: {key}')
    if len(lane['polygon']) < 3 or any(len(p)!=2 or not all(0<=v<=1 for v in p) for p in lane['polygon']):
        raise ValueError(f'Invalid lane polygon: {key}')
LANE_CONFIG = {k:v['polygon'] for k,v in LANE_SETTINGS.items()}
