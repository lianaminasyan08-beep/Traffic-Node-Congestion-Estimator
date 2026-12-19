from datetime import datetime
import os
from collections import Counter
def build_traffic_snapshot(lane_data,tracked):
    classes=Counter();roles=Counter();directions=Counter()
    for lane in lane_data.values():
        classes.update(lane['vehicle_classes']);roles.update(lane.get('role_counts',{}));directions.update(lane.get('direction_counts',{}))
    now=datetime.now();occ=[v['occupancy'] for v in lane_data.values()]
    return {'timestamp':now.isoformat(timespec='seconds'),'hour':int(os.getenv('TRAFFIC_HOUR',now.hour)),'lanes':lane_data,
            'vehicle_count':sum(v['vehicle_count'] for v in lane_data.values()),
            'average_occupancy':round(sum(occ)/len(occ),2) if occ else 0,'vehicle_classes':dict(classes),
            'role_counts':{r:roles[r] for r in ('emergency','public','private')},
            'direction_counts':{d:directions[d] for d in ('ascending','descending','unknown')},
            'tracked_vehicle_count':len(tracked)}
