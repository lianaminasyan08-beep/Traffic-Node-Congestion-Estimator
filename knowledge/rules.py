"""Explicit deduction table and calibrated occupancy/count/motion load."""
TIME_WEIGHTS={'night':1.,'morning_peak':1.12,'day':1.,'evening_peak':1.15,'late_evening':1.03}
VEHICLE_WEIGHTS={'car':1.,'motorcycle':.5,'bus':1.8,'truck':1.7,'van':1.2,'emergency':1.5}
ROLE_WEIGHTS={'private':1.,'public':1.20,'emergency':1.35}
RULE_TABLE=((70,'Gridlocked'),(35,'Impeded'),(0,'Fluid'))

def pressure(lane):
    # Calibrate "full" road to actual standstill occupancy / passenger-car equivalents;
    # physical vehicle footprints never cover 100% of camera pixels.
    count=float(lane.get('vehicle_count',0))
    physical=sum(n*VEHICLE_WEIGHTS.get(k,1.) for k,n in lane.get('vehicle_classes',{}).items())
    if not physical:physical=count
    roles=lane.get('role_counts',{})
    role_factor=sum(n*ROLE_WEIGHTS.get(k,1.) for k,n in roles.items())/max(1,sum(roles.values())) if roles else 1.
    # A public / emergency role weights urgency without falsely changing pixel measurements.
    pce=physical*role_factor
    occ=min(1.,max(0.,lane.get('occupancy',0)/max(1.,lane.get('jam_occupancy',45))))
    density=min(1.,max(0.,pce/max(1.,lane.get('capacity',8))))
    grid=min(1.,max(0.,lane.get('grid_occupancy',0)/80.))
    load=max(occ,density,.85*grid)
    slow=lane.get('slow_fraction')
    # Unknown motion is not "stopped". Count/pixel saturation can still trigger an alert.
    motion_factor=.85 if slow is None else .65+.35*min(1.,max(0.,slow))
    return {'score':100*load*motion_factor,'load':100*load,'occupancy_load':100*occ,
            'capacity_load':100*density,'grid_load':100*grid,'weighted_count':pce,
            'slow_fraction':slow}

def score_lane(lane):return pressure(lane)['score']
def classify_score(score):
    return next(label for minimum,label in RULE_TABLE if score>=minimum)
