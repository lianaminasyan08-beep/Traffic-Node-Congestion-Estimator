# Traffic Node Congestion Estimator

**Flowstate · Decentralized edge traffic intelligence**

University project — Liana Minasyan and Georgi Petrosyan French University in Armenia (UFAR), Computer Science and Applied Mathematics.

A Python edge microservice that analyzes **local video frames**, counts vehicles with YOLOv8n, infers congestion in calibrated spatial-temporal lane grids, applies a simulated traffic-signal plan, and exchanges signed congestion and rerouting events between local libp2p nodes.

This standalone academic edition builds on the author’s [original project](https://github.com/lianaminasyan08-beep/TrafficNodeCongestionEstimator), retaining its signed GossipSub implementation. Inference, simulation and P2P communication run locally; no cloud inference API or source-code download is required at startup.

## Highlights

- Balanced per-lane congestion, independent ascending/descending estimates, an intersection-wide average, and separate lane-level alerts for blocked approaches.
- Calibrated polygon zones and a spatial-temporal grid; directional vehicles shown with green/teal and amber bounding boxes.
- Knowledge-based Fluid, Impeded and Gridlocked classifications with peak-time and vehicle-role weighting.
- Automatic 80% threshold notification, virtual adaptive signal cycles and peer rerouting advice.
- Signed libp2p GossipSub messaging, separate node identities, local JSONL/SQLite audit records.
- Recorded-speed local playback, independent YOLO analysis and a responsive Flask dashboard with playback/analysis FPS, video progress, full-screen viewing and lane-by-lane congestion.
- Reproducible synthetic demonstration and latency benchmark.

## Architecture

```mermaid
flowchart LR
    V[Local video] --> B[Native-rate capture]
    B -->|Latest frame only| D[YOLOv8n and tracking]
    B -->|Every display frame| R[Video renderer]
    D -->|Recent tracked boxes| R
    R --> U[Flask dashboard]
    D --> G[Lane grid and role metrics]
    G --> K[Knowledge inference]
    K --> C[Congestion state]
    C --> A[Virtual signal controller]
    C --> N[libp2p GossipSub]
    N <-->|Signed events| P[Neighbor node]
    C --> L[Local ledger]
    N --> L
    C --> U
```

See [system architecture](docs/ARCHITECTURE.md), [requirements review](docs/REQUIREMENTS_REVIEW.md), and [test evidence](docs/TEST_RESULTS.txt). This is a research prototype for simulated intersections, not a physical traffic-light controller.

## 1. Run on Windows (PowerShell)

Clone this repository or download its source ZIP. Open the project directory in VS Code or PowerShell. Python 3.12 is recommended.

```powershell
git clone https://github.com/lianaminasyan08-beep/Traffic-Node-Congestion-Estimator.git
cd Traffic-Node-Congestion-Estimator
```

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copy your existing YOLOv8-nano weights, `yolov8n.pt`, into `models/` (from your previous project). Copy **your own** video into `videos/` and name it `video3.mp4`, or leave the video wherever it is and pass its path. A single video in the videos folder is recognised automatically.

```powershell
.\.venv\Scripts\python.exe main.py --video "C:\Users\user\Desktop\my-video.mp4"
```

If you placed `video3.mp4` in videos/:

```powershell
.\.venv\Scripts\python.exe main.py
```

You may also specify your existing model directly:

```powershell
.\.venv\Scripts\python.exe main.py --video "D:\traffic\my-video.mp4" --model "D:\traffic\yolov8n.pt"
```

Open **http://127.0.0.1:5000**. Stop with Ctrl+C. The program exits with a clear message if the video or model is missing; it never silently switches to demo data. Neither recordings nor model weights are committed to this repository. Initial pip installation requires dependency access, not a runtime cloud service.

To explore without video or weights (clearly labelled artificial traffic, not actual YOLO results):

```powershell
.\.venv\Scripts\python.exe main.py --demo
```

Linux/macOS: create a virtual environment with `python3 -m venv .venv`, then use `.venv/bin/python` instead of the Windows executable.

## 2. Calibrate your camera — important!

The bundled `lanes.json` is a perspective-aware starting calibration for the reported fixed highway camera: left carriageway ascending (green/teal), right carriageway descending (amber). Both polygons follow the receding diagonal concrete divider with an unmonitored median between them, rather than splitting the image vertically. Coordinates are estimated from a screenshot; verify them with the full recording. The explicit synthetic demo uses `lanes.demo.json` (the original straight road layout) unless you set `TRAFFIC_LANES`. **Every camera has different geometry.** For another viewpoint or a moving camera, calibrate anew. Incorrect zone boundaries, directions or capacities yield incorrect estimates.

Run the included calibration utility once:

```powershell
.\.venv\Scripts\python.exe scripts/calibrate_lanes.py --video "C:\Users\user\Desktop\my-video.mp4"
```

1. Enter the number of visible traffic lanes or distinct approaches. Use separate polygons for distinct lanes when possible.
2. For each, click vertices around the visible road lane (not sidewalk or buildings), then press Enter. Backspace undoes a point, Esc cancels.
3. Enter ascending or descending according to the actual flow in that lane. Stopped vehicles are assigned this direction rather than going unclassified.
4. Enter the typical number of passenger-car equivalents that fit at a standstill in the polygon (default 8), and the raw percentage of the lane covered by boxes during such a queue (default 45%).
5. The utility saves `lanes.json`. Restart the app.

The utility's polygon drawing is **only in the calibration window**; no blue lines or boundaries appear on live video. You can also edit normalized polygon coordinates directly. For multiple cameras set `TRAFFIC_LANES` to different JSON files. Estimate the calibration values from a manually inspected jammed video frame; then compare several free, busy and stopped samples and refine. The score is a policy index, not a calibrated physical congestion percentage or an exact traffic speed.

Vehicle boxes: green/teal ascending, amber descending, gray unresolved outside configured lane zones. Direction assignments for one-way calibrated lanes use the bottom-center of each visible vehicle box, clipped at the frame edges. A vehicle is assigned only when this road-contact proxy is inside a configured polygon. The camera-dependent vertical motion sign and bounding-box center cannot override the calibrated direction or assign an out-of-zone vehicle. Tracking continues to measure motion for congestion inference. If a camera shows opposing directions within one polygon, split that polygon. Counts in the dashboard refer to vehicles in monitored lanes; boxes can also appear outside lanes.

## 3. Congestion logic and requirements

For each lane, within its own clipped pixel mask:

- **Density D:** weighted vehicle count divided by calibrated lane capacity. Vehicle types and emergency/public/private roles retain their weights.
- **Occupancy O:** true union of clipped vehicle boxes divided by calibrated jam occupancy. **Grid G:** proportion of sufficiently occupied spatial cells, normalized to 80% cell coverage. D, O and G are clipped to [0,1].
- Corroborated load uses 65% density, 25% occupancy and 10% grid coverage. Occupancy and grid contributions are each capped at 1.5 × D; the final load is also capped at 1.35 × the unweighted count/capacity + 0.05 (maximum 1). Zero detected vehicles yields zero load. This prevents a single large foreground box from dominating a quiet lane.
- Motion factor = 0.30 + 0.70 × estimated slow fraction. For tracks without measured motion, use a neutral slow prior of 0.35; mix known and unknown motion by the fraction of measured tracks. Free-flow vehicles contribute substantially less pressure than a stopped queue.
- Lane pressure = 100 × load × motion factor × time-of-day weight (capped at 100). A 0.75-second lower-median window rejects isolated peaks. Two consecutive empty observations clear old congestion.
- **Overall congestion** is the arithmetic mean of all monitored lane pressures, including empty lanes. Its state is classified using the same 35%/70% boundaries. Each ascending/descending card shows the maximum of its own lanes.
- **Lane-level risk** remains separate: the busiest lane determines adaptive signal priority, the signed P2P operational state and whether the 80% threshold event is emitted. A high lane score is visible as a lane alert even when the intersection-wide average is lower.

Synthetic example (daytime, two lanes calibrated to eight passenger cars):

| Scenario | Busy lane | Other lane | Overall |
|---|---:|---:|---:|
| Empty road | 0.0% | 0.0% | 0.0% Fluid |
| One moving car, large foreground box | 4.4% | 0.0% | 2.2% Fluid |
| Two moving cars, large foreground boxes | 8.8% | 0.0% | 4.4% Fluid |
| Fully occupied and stopped approach | 100% | 0.0% | 50% Impeded, lane alert |
| Both fully occupied and stopped | 100% | 100% | 100% Gridlocked, lane alert |

These are rule-based regression examples, not measured scores for your recording. The app reports the actual detected lane counts and calibrated observations.

| Lane risk score | Lane classification | Local action |
|---|---|---|
| 0–34.99% | Fluid | Normal simulated 30 s green cycle |
| 35–69.99% | Impeded | Busiest lane 40 s green |
| 70–79.99% | Gridlocked | Busiest lane 55 s green |
| 80–100% | Gridlocked, severe threshold breached | Adaptive simulated plan and libp2p threshold event / rerouting data |

The local metrics API exposes `congestion.score` and `congestion.state` as intersection-wide values, plus `alert_score`, `alert_state`, `alert_active` and per-lane/directional values. The network retains its original envelope and uses the alert score/state, so existing peers can respond to a blocked approach. Local ledger entries identify overall state changes and separately record peak-lane alerts with the overall score.

The virtual controller operates one lane at a time with yellow and all-red transitions; it applies updated plans on subsequent phase boundaries. An emergency-classified lane receives a 60-second priority plan. This is a simulation, never an interface for physical signals. Local decisions are never overwritten by remote peer messages.

### Vehicle classes

Stock YOLOv8n COCO labels can recognise cars, motorcycles, buses and trucks. Bus is the public transport proxy; car, motorcycle and truck map to private/commercial. **COCO does not reliably distinguish police cars, ambulances and fire engines from ordinary vehicles.** The role layer supports two truthful ways to implement the emergency requirement in simulated traffic:

- provide simulator ground-truth role annotations linked to detected objects, using `--annotations path.json` (no fake boxes/detections are created); or
- supply locally trained YOLOv8n weights with explicit labels such as `ambulance`, `police_car`, `fire_truck`, `emergency_vehicle` or `public_transport` through `--model`.

See `docs/roles.example.json` for the optional zero-based video-frame format. Coordinates are normalized [x1,y1,x2,y2]. A detection must overlap an annotation by IoU >=0.50. Role persists for the lifetime of the associated track. Public and emergency roles affect the inference weights; emergency also affects local priority and a network event. The dashboard's emergency test is an operator simulation, not a claim of detection.

Time of day defaults to system local time; set `TRAFFIC_HOUR` (0–23) for a reproducible simulated period.

## 4. Run two local nodes

The project integrates py-libp2p 0.8.3 and signed GossipSub events. The project defaults to genuine libp2p, mDNS discovery and LAN peer exchange. Run this deterministic proof; it requires neither your video nor model:

```powershell
.\.venv\Scripts\python.exe scripts/demo_two_nodes.py --keep data/two-node-proof
```

Node 001 receives **one congested lane**, while the second direction and Node 002 remain clear. Verify threshold + actual published/received records, structural rerouting advice, independent local state, encrypted peer identity, and matching SQLite message IDs. The demonstration uses simulated detections injected into the same processing pipeline; it is not a model-accuracy test.

For two simultaneous real dashboards, start separate PowerShell terminals. Node 1:

```powershell
$env:TRAFFIC_NODE_ID="intersection_001"
$env:TRAFFIC_PORT="5000"
$env:P2P_PORT="5101"
$env:P2P_NETWORK_ID="flowstate-local"
.\.venv\Scripts\python.exe main.py --video "videos/video3.mp4"
```

Node 2 (same network ID, different ports and ID):

```powershell
$env:TRAFFIC_NODE_ID="intersection_002"
$env:TRAFFIC_PORT="5001"
$env:P2P_PORT="5102"
$env:P2P_NETWORK_ID="flowstate-local"
.\.venv\Scripts\python.exe main.py --video "videos/video3.mp4"
```

Open [localhost:5000](http://127.0.0.1:5000) and [localhost:5001](http://127.0.0.1:5001). Both nodes can read the same video independently, or use separate videos and calibration files. If discovery is restricted, copy the first node's printed full multiaddress into `$env:P2P_BOOTSTRAP` in node 2 before starting it (see docs/p2p.md). On another machine use its private LAN address; never expose the Flask development dashboard publicly. Configure `P2P_NEIGHBORS`, `P2P_TRUSTED_PEERS` and optional `P2P_APPROACH_MAP` for a known deployment topology. Old TCP mode is retained for backwards compatibility but does not meet the libp2p requirement. Actual publication and receipt counters are separate from event submissions.

Logs: `data/intersection_001.jsonl`, `data/intersection_002.jsonl`, and per-node SQLite/event stores under `data/p2p/`. No raw video is sent to peers.

## 5. Performance validation

The node decouples playback and detection. One capture/presentation worker keeps the local recording at its original media timestamps (1× target; native FPS by default). It never jumps ahead because YOLO is slow. A second worker consumes the newest available frame via a bounded one-slot mailbox; no queue of old frames grows behind the detector. When inference is slower than the recording, only **analysis samples** are skipped, not playback frames. Motion association uses actual media timestamps. Recent boxes may be projected between detections by validated optical flow for smooth visualization; these projected boxes are never counted, scored, or broadcast as new detections. Old or unreliable overlays disappear instead of inventing detections.

The default YOLOv8n input is now **640 pixels**, confidence **0.25**, instead of 416 and 0.35 to improve recall of smaller vehicles. Camera images retain their original aspect ratio and are not unnecessarily upscaled. The setting can admit false positives and needs validation on the actual camera. Local calibration is still required. If the computer is overloaded (especially with two nodes running), use these optional PowerShell settings before starting the node:

```powershell
# Balanced CPU profile (lower inference resolution; playback still native-rate)
$env:YOLO_IMGSZ = "512"
$env:YOLO_CPU_THREADS = "2"
# Optional display cap: regular sampling, original recorded timing
$env:STREAM_FPS = "30"
# Return to higher-recall settings and native display rate
$env:YOLO_IMGSZ = "640"
$env:YOLO_CONFIDENCE = "0.25"
$env:STREAM_FPS = "0"
```

The dashboard separates **source FPS**, **playback FPS**, **analysis FPS**, **analysis age**, and rolling analysis p95. A playback FPS significantly below the target is reported as slower playback; decoding, video encoding, browser/network and device limitations can still prevent perfectly smooth delivery. No browser audio is played. On files with valid presentation timestamps OpenCV uses those; otherwise playback is paced using the reported FPS. Unusual variable-frame-rate recordings may need conversion to constant frame rate for precise timing.

Measure decode + YOLO + rules + overlay + JPEG on real data with the synchronous benchmark; the dashboard analysis latency excludes presentation/encoding, while the synthetic benchmark excludes YOLO.

```powershell
.\.venv\Scripts\python.exe scripts/benchmark.py --video "D:\traffic\video1.mp4" --frames 150
```

It reports mean, p95 and maximum frame processing times after warmup. Under 100 ms p95 means the measured frames meet the target on that device/configuration. If not, try YOLO_IMGSZ=512 or 416, limit per-node CPU threads, consider an accelerator, and measure again. Smaller inference input can trade small-object recall for speed. The code does not invent a latency result for your hardware.

## 6. Tests and audit

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pytest -q tests
```

See [requirements review](docs/REQUIREMENTS_REVIEW.md), `docs/TEST_RESULTS.txt` and the original detailed `docs/p2p.md`. Local API endpoints: /api/health, /api/metrics, /api/peers, /api/events, /video_feed.

## Source organisation

- detection/: YOLO, one-to-one tracking, role metadata
- traffic/: calibrated exclusive lane assignment, clipped occupancy, grid cells/roles
- knowledge/: temporal grid, conditional weighted rules, ontology
- congestion/: lane and direction inference
- automation/: adaptive simulated signal plans and cycle
- networking/: original signed libp2p transport, publisher, consumer and rerouting advisory layer
- ledger/: local JSONL event history
- static/ and templates/: local dashboard; no third-party assets
- scripts/: calibration, benchmark and genuine multi-node demos

## Validation and limitations

See the recorded test evidence for the latest playback, congestion and libp2p regression results, including the two-process demonstration. The synthetic pipeline p95 was 4.64 ms without YOLO; the complete sub-100 ms target and real camera accuracy must be measured on the deployment device. Stock COCO weights cannot reliably identify emergency vehicle roles without annotations or suitable custom weights. See the [test results](docs/TEST_RESULTS.txt) for conditions.

## Academic use and dependencies

This repository is provided for academic review and demonstration. Local videos, pretrained weight files, identities and generated data are excluded. The project uses Ultralytics YOLOv8, OpenCV, Flask, NumPy and py-libp2p; their respective upstream terms apply. No additional project license is declared here.
