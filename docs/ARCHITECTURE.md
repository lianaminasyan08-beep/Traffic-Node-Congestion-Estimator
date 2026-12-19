# System architecture

The Traffic Node Congestion Estimator is a local Python research prototype for a simulated city-intersection edge node. Each node owns its video capture, detection pipeline, rule state, event ledger and libp2p identity.

## Processing pipeline

| Stage | Module | Responsibility |
|---|---|---|
| Capture and orchestration | `main.py`, `traffic/playback.py` | Native-timestamp presentation, independent latest-frame analysis mailbox, dashboard and local API |
| Detection | `detection/` | YOLOv8n inference, timestamp-aware tracking and optional vehicle-role metadata; optical flow only for display overlays |
| Spatial grid | `traffic/` | Calibrated lane zones, pixel occupancy, grid coverage, capacity and motion metrics |
| Knowledge engineering | `knowledge/` | Vehicle-role weights, time-of-day rules and temporal inference |
| State classification | `congestion/` | Corroborated per-lane scores, separate directional pressure, intersection average and peak-lane alerts; Fluid/Impeded/Gridlocked states |
| Local decision | `automation/` | Adaptive simulated signal timing, phase transitions and emergency priority |
| P2P networking | `networking/p2p/` | Signed congestion events, topic subscription, message validation, neighbor advice |
| Local persistence | `ledger/`, P2P storage | JSONL traffic events and SQLite network-event records |
| Operator interface | `templates/`, `static/` | Directional video overlay, congestion, P2P status, local event history and latency |

## Playback and analysis

The capture worker owns the video decoder and publishes the latest frame to a one-slot mailbox. A separate analysis worker owns YOLO, tracking, the lane grid, knowledge rules, ledger and network decisions. The renderer uses the recorded media timestamps and shows each frame at the native target rate unless an explicit display cap or device overload limits throughput. It does not skip ahead to compensate for slow inference. The mailbox replaces only pending analysis samples, so analytical latency cannot accumulate in a queue. Optical flow projects recent actual detection boxes for display only; counts, congestion and P2P use actual inference results. New clip generations invalidate old overlays and reset motion history. Streaming clients share the latest MJPEG rather than creating their own YOLO workers.

## Decentralized operation

The local classifier remains authoritative for its own intersection. The dashboard shows the intersection-wide average of balanced lane scores; a separate peak-lane state drives adaptive signals and signed threshold events on the configured GossipSub network. The network envelope and topic rules remain unchanged. A neighboring node validates identity, schema, freshness and duplicate IDs, records received events and generates structural rerouting advice. A neighboring score does not overwrite the local classifier. No central broker is needed for the two-node demonstration.

```mermaid
sequenceDiagram
    participant A as Node 001
    participant L as Local ledger
    participant B as Node 002
    A->>A: Estimate congestion and local signal plan
    A->>L: Record threshold crossing
    A->>B: Signed CONGESTION_THRESHOLD_EXCEEDED
    B->>B: Validate and evaluate neighbor event
    B->>B: Record message and generate rerouting advice
```

Both nodes require unique node IDs and web/P2P ports, but use the same network ID. See [P2P documentation](p2p.md).

## Boundaries and validation

- Congestion is an interpretable operational index, not exact road occupancy or physical speed. Camera calibration is required.
- Emergency recognition with standard COCO weights is insufficient without simulator annotations or custom-trained classes.
- Signal actuation is virtual only, not connected to physical infrastructure.
- Synthetic benchmark results exclude YOLO inference; deployment latency and accuracy are still subject to evaluation on the target hardware and recording.
- No raw video is shared over the P2P network.

See [requirements review](REQUIREMENTS_REVIEW.md) and [test evidence](TEST_RESULTS.txt).
