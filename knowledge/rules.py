"""Conditional inference rules: corroborated load, measured motion and role weights."""
TIME_WEIGHTS={'night':1.,'morning_peak':1.12,'day':1.,'evening_peak':1.15,'late_evening':1.03}
VEHICLE_WEIGHTS={'car':1.,'motorcycle':.5,'bus':1.8,'truck':1.7,'van':1.2,'emergency':1.5}
ROLE_WEIGHTS={'private':1.,'public':1.20,'emergency':1.35}
RULE_TABLE=((70,'Gridlocked'),(35,'Impeded'),(0,'Fluid'))


def clamp(value):
    return min(1.,max(0.,float(value)))


def pressure(lane):
    """Estimate a lane's queue pressure, not simply the largest occupancy proxy.

    Close-up boxes occupy disproportionately many image/grid pixels. Capacity,
    occupancy and grid coverage must corroborate one another; only observed slow
    motion can make a densely occupied lane confidently gridlocked.
    """
    count=max(0.,float(lane.get('vehicle_count',0)))
    capacity=max(1.,float(lane.get('capacity',8)))
    physical=sum(n*VEHICLE_WEIGHTS.get(k,1.) for k,n in lane.get('vehicle_classes',{}).items())
    if not physical:physical=count
    roles=lane.get('role_counts',{})
    role_factor=sum(n*ROLE_WEIGHTS.get(k,1.) for k,n in roles.items())/max(1,sum(roles.values())) if roles else 1.
    pce=physical*role_factor if count else 0.
    occ=clamp(lane.get('occupancy',0)/max(1.,lane.get('jam_occupancy',45)))
    density=clamp(pce/capacity)
    grid=clamp(lane.get('grid_occupancy',0)/80.)

    # Calibrated vehicle capacity is the anchor. A single oversized detection
    # cannot drive the result to gridlock solely because of camera perspective.
    # Limit the pixel/grid contribution by corroborating count evidence.
    corroboration=clamp(1.5*density)
    effective_occ=min(occ,corroboration)
    effective_grid=min(grid,corroboration)
    load=.65*density+.25*effective_occ+.10*effective_grid
    # A single bus/truck or high-priority vehicle should not resemble a queue.
    load=min(load,clamp(1.35*count/capacity+.05)) if count else 0.

    slow=lane.get('slow_fraction')
    # Blend unobserved tracks with a conservative neutral slow prior; do not
    # assume that a newly detected or poorly tracked vehicle is stopped.
    observed=clamp(float(lane.get('motion_samples',count if slow is not None else 0))/max(1.,count))
    effective_slow=.35 if slow is None else observed*clamp(slow)+(1-observed)*.35
    motion_factor=.30+.70*effective_slow
    return {'score':100*load*motion_factor,'load':100*load,'occupancy_load':100*occ,
            'capacity_load':100*density,'grid_load':100*grid,'weighted_count':pce,
            'slow_fraction':slow,'motion_coverage':observed,'motion_factor':motion_factor,
            'corroborated_occupancy':100*effective_occ,'corroborated_grid':100*effective_grid}


def score_lane(lane):return pressure(lane)['score']
def classify_score(score):
    return next(label for minimum,label in RULE_TABLE if score>=minimum)
