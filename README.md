# Automated Video-Based Traffic Conflict & Surrogate Safety Analysis Platform

> Did a dangerous interaction occur? Why was it dangerous? What could have reduced the risk?

Real-world traffic footage, live camera streams, and Eclipse SUMO microsimulations flow through an end-to-end computer vision, kinematics, surrogate safety, and Web Studio platform. The pipeline detects road users with **YOLO26**, tracks continuous trajectories with **BoT-SORT / ByteTrack**, compensates moving cameras with **forward-backward PyrLK visual odometry**, fuses **pinhole ground-plane and apparent-size depth with first-order analytical uncertainty**, computes **uncertainty-gated surrogate safety measures (SSMs)**, explains calibrated **HistGBM + TreeSHAP** risk predictions, evaluates counterfactual interventions, and bridges analyzed real videos directly into an interactive **Web Studio** (`frontend/` + `api_server.py`).

## Team

| Member | Area | Main Modules |
|---|---|---|
| Muhammad Suleman Tariq | Computer vision, tracking, camera geometry & kinematics | `src/traffic_conflict/detection/`, `tracking/`, `trajectory/` |
| Muhammad Usman Ansari | Surrogate safety metrics, risk modeling, EVT & evaluation | `src/traffic_conflict/metrics/`, `risk/`, `classification/`, `evaluation/` |
| Muhammad Jalal Khan | Explainability, counterfactuals, simulation & Web Studio | `src/traffic_conflict/explainability/`, `counterfactual/`, `simulation/`, `analytics/`, `server/`, `frontend/` |

## Pipeline Overview

| Stage | Subsystem | Source Location |
|---|---|---|
| 01 | Vehicle & VRU Detection (`YOLO26`, horizon crop fusion, ego-mount filtering) | `src/traffic_conflict/detection/` |
| 02 | Multi-Object Tracking (`BoT-SORT GMC` / `ByteTrack`, stitching, sequential IDs) | `src/traffic_conflict/tracking/` |
| 03 | Calibration, Visual Odometry, Depth Fusion & Uncertainty Propagation | `src/traffic_conflict/trajectory/` |
| 04 | Pairwise SSMs (`TTC_1D/2D`, `OBB-TTC`, `MTTC`, `DRAC`, `PSD`, `PET`) & Validity Gates | `src/traffic_conflict/metrics/` |
| 05 | Calibrated Risk Scoring, EVT POT Declustering & Dataset Provenance Manifest | `src/traffic_conflict/risk/` |
| 06 | Conflict Type Taxonomy & VRU Subtypes | `src/traffic_conflict/classification/` |
| 07 | Explainability (TreeSHAP + Kinematic Override Reason) & Traffic Telemetry | `src/traffic_conflict/explainability/`, `analytics/` |
| 08 | Counterfactual Interventions & Secondary Rear-End Checks | `src/traffic_conflict/counterfactual/` |
| 09 | Unified REST API, Live MJPEG Stream & Real-Video Studio Bridge | `src/traffic_conflict/server/`, `frontend/` |

## Repository Structure

```text
Traffic-Conflict-Analysis/
├── configs/                YAML configs for detection, tracking profiles, risk, and dataset splits
├── data/
│   ├── manifests/          Dataset provenance and zero-leakage split manifests (`dataset_manifest.json`)
│   ├── raw/                Raw input videos and simulation exports (gitignored)
│   ├── interim/            Cached tracking CSVs (gitignored)
│   └── processed/          Trajectories, parquet feature caches, and SUMO ground truth (gitignored)
├── docs/                   Architecture overview, datasets/provenance guide, and Colab GPU guide
├── evaluation/             Held-out evaluation CSVs, `comprehensive_metrics.json`, and canonical benchmarks
├── frontend/               Unified Web Studio UI (Montserrat design system, 7 analytics tabs + Upload + Live)
├── models/
│   ├── detector/           YOLO26 / YOLO11 weights (`*.pt` gitignored)
│   └── risk/               Calibrated HistGBM model artifacts (`*.joblib` gitignored; `*.json` tracked)
├── notebooks/              Google Colab GPU training & serving runner (`colab_gpu_runner.ipynb`)
├── report/                 Generated figures and summary reports
├── scripts/                CLI entry points for simulation, dataset build, training, evaluation, and video runs
├── simulation/sumo/        Eclipse SUMO networks, routes, and 7 scenario topologies
├── src/traffic_conflict/   Core Python package
└── tests/                  163 automated unit, integration, 20-scenario overhaul, and API contract tests
```

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt
pytest -q -p no:cacheprovider
```

Eclipse SUMO installs directly via `eclipse-sumo` in `requirements.txt` (no separate `SUMO_HOME` installer needed).

## Usage

### 1. Start the Web Studio & API Server
```bash
python src/traffic_conflict/server/api_server.py 8000
# Open http://localhost:8000 (Upload, Live Stream, and 7-tab Studio Dashboard)
```
Uploaded and analyzed videos include **"Load into Studio Dashboard"** in the Upload view, promoting real-video trajectories, events, TreeSHAP causes, and calibration diagnostics directly into the full Studio workspace while preserving one-click return to the synthetic SUMO baseline.

### 2. Run Offline Video or Live Stream Analysis
```bash
# Download YOLO26 weights into models/detector/ (fast=yolo26n.pt, balanced/accurate=yolo26s.pt)
python scripts/download_weights.py --all

# Offline video conflict + telemetry audit (writes outputs/<stem>/report.json & annotated.mp4)
python scripts/run_video.py --video data/raw/videos/<clip>.mp4 --mode balanced

# Optional 4-point manual ground calibration (auto vanishing-point calibration runs when omitted)
python scripts/calibrate.py --video data/raw/videos/<clip>.mp4 --out configs/calib_cam.json

# Live webcam / RTSP / video stream preview
python scripts/stream_conflict.py --source data/raw/videos/<clip>.mp4 --mode balanced --display --out outputs/live.mp4
```

### 3. Rebuild Datasets, Train Risk Models & Evaluate
```bash
# Build SUMO simulation scenarios & run disjoint train / val / test splits
python scripts/build_scenarios.py
python scripts/build_extra_scenarios.py
python scripts/run_all_scenarios.py --split train val test --include-extra

# Build parquet caches & dataset_manifest.json (44 train / 7 val / 7 test synthetic scenes)
python scripts/build_dataset.py --include-extra

# Train calibrated HistGBM risk models (SUMO SSM ground-truth label + future-TTC comparison model)
python scripts/train_risk.py
python scripts/train_risk.py --label label --out models/risk/gbm_ttc.joblib

# Run held-out evaluation -> evaluation/results/*.csv + evaluation/results/comprehensive_metrics.json
python scripts/evaluate.py --include-extra
python scripts/evaluate_benchmark.py
python scripts/compare_models.py
python scripts/export_dashboard_data.py
```

Or run the end-to-end orchestration pipeline via `python run_all.py` (`--quick` skips already-built stages).

## Key Capabilities

- **Perception & Tracking:** Defaults to `yolo26n.pt` (`fast`, ByteTrack) and `yolo26s.pt` (`balanced`/`accurate`, BoT-SORT with camera-motion compensation) with automatic local `yolo11*` fallback when offline. Includes upper-horizon crop fusion for distant vehicles, ego-mount/handlebar/mirror rejection (`is_ego_mount_box`), intra-frame NMS-free duplicate suppression, tracklet stitching across temporary occlusions, rider-to-cycle fusion, and sequential display IDs (`#1..#N`).
- **Camera Geometry & Uncertainty Propagation:** Supports fixed CCTV, elevated highway/intersection cameras, dashcams, and motorcycle/helmet mounts via 4-point homography or automatic vanishing-point pinhole calibration (`calibrate_camera_from_tracks`). Moving cameras use bidirectional PyrLK visual odometry (`fb_err <= 2.2 px`) with persistent banked-horizon roll guards, RTS covariance smoothing, inverse-variance pinhole + apparent-size depth fusion (`src/traffic_conflict/trajectory/uncertainty.py`), and moving-lead world vs. relative velocity disambiguation.
- **Surrogate Safety, Risk Scoring & EVT:** Computes `ttc_2d`, class-specific `ttc_obb_2d`, acceleration-aware `mttc_2d`, `drac_2d`, `psd_2d`, `pet`, and `delta_v_kmh` alongside pairwise uncertainty (`distance_sigma_m`, `ttc_sigma_s`, `pair_confidence`, `pair_validity`). Separated divided carriageways (`carriageway_separated`), `geometrically_inconsistent`, and `out_of_range` tracks are suppressed from false crash alerts. Extreme Value Theory (`evt.py`) applies runs-method POT declustering (`min_gap_s = 1.5 s`) with short-clip extrapolation guards.

## Evaluation Summary (Held-Out Synthetic SUMO Test Split + Benchmarks)

Evaluated via `python scripts/evaluate.py --include-extra` on **7 held-out test scenes** (`937,340` pair rows, `170` SUMO SSM conflicts across `35 min`; ground-truth labels generated independently by Eclipse SUMO's SSM/collision logger, tagged `synthetic_sumo` in `data/manifests/dataset_manifest.json`):

| Method | Event Recall (Caught / 170) | Event Precision | False Alarms / min | Median Lead Time | Moment F1 (SUMO Label) | Moment PR-AUC |
|---|---|---|---|---|---|---|
| Baseline: `TTC < 1.5 s` | 36.5% (62/170) | 13.3% | 9.514 | 1.40 s | 0.193 | 0.077 |
| Baseline: `TTC < 2.5 s` | 54.1% (92/170) | 9.5% | 22.314 | 2.30 s | 0.224 | 0.077 |
| Rule-based score (`thr 52`) | 51.8% (88/170) | 9.2% | 20.800 | 2.15 s | 0.223 | 0.066 |
| **ML risk score (SUMO-trained HistGBM, `thr 33`)** | **79.4% (135/170)** | **57.3%** | **2.829** | **1.90 s** | **0.639** | **0.673** |

Additional held-out test metrics (`evaluation/results/comprehensive_metrics.json`):
- **ROC-AUC:** `0.9898` | **ECE:** `0.0004` | **Brier score:** `0.0016`
- **Probability calibration across bands (`calibration_sumo_labels.csv`):** observed conflict rate rises monotonically (`0.001` in `[0, 10]`, `0.160` in `(10, 30]`, `0.380` in `(30, 60]`, `0.728` in `(60, 80]`, `0.952` in `(80, 100]`).
- **Canonical benchmark suite (`python scripts/evaluate_benchmark.py`):** catches all 3 synthetic trajectories (`benchmark_highway_rear_end` at `78.8%` peak risk with `+0.2 s` lead gain over `TTC < 1.5 s`, plus `benchmark_junction_crossing` and `benchmark_highway_cut_in` at `60.0%`).
- **Automated Regression & Edge-Case Tests (`pytest`):** `163 passed` across unit, integration, API contract, 9 numerical stability edge cases, and 20 camera/traffic regression scenarios (`tests/test_overhaul_regression.py`).

**Honest scope & limitations:** Supervised ML risk weights are trained purely on synthetic Eclipse SUMO trajectories (`is_synthetic_only_training: true` in `data/manifests/dataset_manifest.json`); real-world video footage (`data/raw/videos/`) is evaluated out-of-domain using uncertainty-aware kinematic gating rather than naturalistic labeled crash data, and counterfactual interventions replay modified trajectories rather than re-simulating downstream traffic waves.
