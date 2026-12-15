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
| 07 | Explainability (TreeSHAP + Kinematic Override Reason) & Intersection/Signal/History Analytics | `src/traffic_conflict/explainability/`, `analytics/` |
| 08 | Counterfactual Interventions & IDM Follower-Wave Secondary Checks | `src/traffic_conflict/counterfactual/` |
| 09 | Hardened REST & `/api/v1/*` API, SQLite Persistence, Multi-Camera Warnings & Web Studio | `src/traffic_conflict/server/`, `storage/`, `compute/`, `frontend/` |

## Repository Structure

```text
Traffic-Conflict-Analysis/
├── configs/                YAML configs for detection, tracking profiles, risk, and dataset splits
├── data/
│   ├── manifests/          Dataset provenance and zero-leakage split manifests (`dataset_manifest.json`)
│   ├── raw/                Raw input videos and simulation exports (gitignored)
│   ├── interim/            Cached tracking CSVs (gitignored)
│   ├── processed/          Trajectories, parquet feature caches, and SUMO ground truth (gitignored)
│   └── app_state.sqlite    WAL-mode SQLite persistence (intersections, cameras, warnings, history, registry)
├── docs/                   Architecture overview, operations/security guide, datasets guide, and Colab GPU guide
├── evaluation/             Held-out evaluation CSVs, `comprehensive_metrics.json`, and canonical benchmarks
├── frontend/               Unified Web Studio UI (Overview, Intersections & Signals, Traffic Ops, Live, Upload, Models)
├── models/
│   ├── detector/           YOLO26 weights (`*.pt` gitignored)
│   └── risk/               Calibrated HistGBM model artifacts (`*.joblib` gitignored; `*.json` tracked; model registry persisted in SQLite `data/app_state.sqlite` table `model_registry` and managed by `src/traffic_conflict/models/registry.py`)
├── notebooks/              Google Colab GPU training & serving runner (`colab_gpu_runner.ipynb`)
├── report/                 Generated figures and summary reports
├── scripts/                CLI entry points for simulation, dataset build, training, evaluation, and video runs
├── simulation/sumo/        Eclipse SUMO networks, routes, and 7 scenarios on 4 road networks
├── src/traffic_conflict/   Core Python package (`analytics`, `compute`, `models`, `pipeline`, `server`, `storage`, ...)
└── tests/                  Automated unit, security/persistence, intersection/signal, and regression tests
```

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q -p no:cacheprovider
```

Requirements are split: `requirements.txt` is the runtime (server and pipeline, headless OpenCV), `requirements-dev.txt` adds the tests, notebooks and SUMO (`requirements-sim.txt`, installed through pip, no separate `SUMO_HOME` needed), and `requirements-gui.txt` is for `scripts/calibrate.py` and `scripts/stream_conflict.py`, which open windows and need the non-headless OpenCV. PyTorch is chosen by you: install the CPU or CUDA build first (commands are at the top of `requirements.txt`). Because `ultralytics` also installs `opencv-python`, run `python scripts/use_headless_opencv.py` after installing `requirements.txt`.

The supported runtime is **CPython 3.11** (the version used by CI and Docker). `requirements.txt` declares minimum versions. [`requirements-lock-win-py311.txt`](requirements-lock-win-py311.txt) pins and hashes the resolved Windows x86_64 CPython 3.11 dependency set. On 2026-12-15 it was installed with `--require-hashes` into a fresh Python 3.11.9 environment, `pip check` reported no broken requirements, the full test suite passed there (552 passed, 2 skipped), and `pip-audit` found no known vulnerabilities. A Linux lock has not been generated. On Windows with `uv`, use `uv python install 3.11`, `uv venv .venv-py311 --python 3.11`, then `uv pip sync --python .venv-py311\Scripts\python.exe requirements-lock-win-py311.txt`.

## Usage

### 1. Start the Web Studio & API Server
```bash
python src/traffic_conflict/server/api_server.py 8000
# Open http://localhost:8000 (Upload, Multi-Camera Live, Intersections & Signals, Traffic Ops & History, Models & Compute)
```
By default, `api_server.py` binds to `127.0.0.1`. Any non-loopback bind requires `TCA_API_TOKEN` of at least 32 bytes. Docker Compose binds the host port to `127.0.0.1` by default and requires a token for its container listener; set a strong random token before `docker compose up`. Use a TLS and authentication reverse proxy for remote access, and do not publish the service directly to an untrusted network. On a loopback bind it answers only to loopback, Colab and trycloudflare host names; add other proxy host names to `TCA_ALLOWED_HOSTS` (comma-separated). It refuses state-changing requests from other sites. The server enforces configured CORS, validates remote stream URLs against SSRF on registration and reconnect, confines registered model paths under `models/`, and persists jobs/reports and operations state in SQLite. Uploaded videos load into the real-video workspace; synthetic benchmark evidence is shown separately and is never presented as a loaded video.

Only pages served by this server may use it from a browser. If you reach it under another host name, set `TCA_ALLOWED_HOSTS` (names, comma-separated); to allow a page from another origin, set `TCA_CORS_ORIGINS`.

When a token is set, the web page asks for it once per browser tab.

IP cameras on your own network are refused until you start the server with `TCA_ALLOW_PRIVATE_CAMERAS=1`.

The container image holds no model weights or results. `docker-compose.yml` mounts `./models`, `./data` and `./outputs`; with plain `docker run`, mount `./models` to `/app/models` yourself or analysis will have no local weights.

**Retention.** Nothing is deleted unless you ask. The Delete button (`DELETE /api/v1/analyses/<job_id>`) removes one analysis: its `outputs/` folder, its database rows and its uploaded video, unless another analysis or camera uses that video or the application did not store it. To expire old data automatically, set `TCA_RETENTION_DAYS` (analyses) or `TCA_HISTORY_RETENTION_DAYS` (trend history and resolved warnings); both are off when unset. When a new version changes the database schema it first copies the database to `<name>.v<old>.bak`.

YOLO `.pt` weights and the HistGBM `.joblib` artifact are ignored by Git. A clean clone does not contain them. Download detector weights with `python scripts/download_weights.py --all` and train/provision the risk model with the dataset workflow below. Video analysis fails clearly if the required risk model is absent.

To inspect local ignored media, models, databases, caches and generated outputs before cleanup, run `python scripts/audit_artifacts.py` (use `--summary` for totals by category and Git state, or `--json` for the detailed machine-readable inventory plus totals). This inventory is read-only: ignored files may be user data or licensed assets, and it does not decide whether they are disposable. SUMO scenarios, manifests, and evaluation results are synthetic research/reproducibility assets, not dummy files.

### 2. Run Offline Video or Live Stream Analysis
```bash
# Download YOLO26 weights into models/detector/ (fast=yolo26n.pt, balanced/accurate=yolo26s.pt)
python scripts/download_weights.py --all

# Offline video conflict + telemetry audit (writes CSV/JSON tables and annotated.mp4 to outputs/<stem>/; no report.json)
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
python scripts/build_extra_scenarios.py --with-vru --simulate --end 300
python scripts/run_all_scenarios.py --split train val test --include-extra

# Build parquet caches & dataset_manifest.json (44 train / 7 val / 7 test synthetic scenes)
python scripts/build_dataset.py --include-extra

# Train the primary model against SUMO SSM labels
python scripts/train_risk.py --label label_ssm --include-extra
# Train a separate future-TTC-label comparison model
python scripts/train_risk.py --label label --include-extra --out models/risk/gbm_ttc.joblib

# Run held-out evaluation -> evaluation/results/*.csv + evaluation/results/comprehensive_metrics.json
python scripts/evaluate.py --include-extra
python scripts/evaluate_benchmark.py
python scripts/compare_models.py --include-extra --fresh
python scripts/export_dashboard_data.py
```

Or run the end-to-end orchestration pipeline via `python run_all.py` (`--quick` skips already-built stages). Heavy GPU fine-tuning or ONNX/TensorRT export is optionally supported via `python scripts/colab_train_and_serve.py --job-manifest <path>`.

### 4. Real-World Open Benchmarks & Manual Gated-Dataset Ingestion
- **Open public datasets** (never gated):
  - **USDOT NGSIM & Zenodo `10.5281/zenodo.13828383`:** Prepare canonical 10 Hz trajectories into gitignored `data/real/ngsim/` and `data/real/zenodo/` via `python scripts/prepare_real_data.py --ngsim --zenodo`, then train with location-disjoint splits via `python scripts/train_risk.py --real-benchmark --ngsim-dir data/real/ngsim --zenodo-dir data/real/zenodo`.
  - **KITTI 2D Object Detection:** Stage into gitignored `data/datasets/traffic_kitti/` via `python scripts/train_detector.py --dataset kitti --prepare-only --allow-download`.
- **Gated academic datasets** (`inD`, `highD`, `rounD`, `exiD`, `INTERACTION`):
  - Automated scraping or bypass of gated portals is intentionally **not** implemented. Obtain datasets manually under their respective academic licenses:
    - Place `inD`, `highD`, `rounD`, or `exiD` recordings under `data/real/ind/`
    - Place `ROCO` or `INTERACTION` recordings under `data/real/roco/`
  - Then run `python scripts/train_risk.py --real-benchmark` (or pass `--ind-dir data/real/ind` / `--roco-dir data/real/roco`). See [`docs/datasets.md`](docs/datasets.md) for provenance, privacy, and manifest details.

## Key Capabilities

- **Perception & Tracking:** Defaults to `yolo26n.pt` (`fast`, ByteTrack) and `yolo26s.pt` (`balanced`/`accurate`, BoT-SORT with camera-motion compensation). Includes upper-horizon crop fusion for distant vehicles, ego-mount/handlebar/mirror rejection (`is_ego_mount_box`), intra-frame NMS-free duplicate suppression, tracklet stitching across temporary occlusions, rider-to-cycle fusion, and sequential display IDs (`#1..#N`).
- **Camera Geometry & Uncertainty Propagation:** Supports fixed CCTV, elevated highway/intersection cameras, dashcams, and motorcycle/helmet mounts via RANSAC/LMEDS 4+ point homography (`calibration.py`) or automatic vanishing-point pinhole calibration (`calibrate_camera_from_tracks`), calibration drift screening, bidirectional PyrLK visual odometry (`fb_err <= 2.2 px`), RTS covariance smoothing, and inverse-variance depth fusion.
- **Surrogate Safety, Multi-Horizon Prediction & Warnings:** Computes `ttc_2d`, class-specific `ttc_obb_2d`, acceleration-aware `mttc_2d`, `drac_2d`, `psd_2d`, `pet`, `delta_v_kmh`, pairwise uncertainty (`distance_sigma_m`, `ttc_sigma_s`, `pair_confidence`, `pair_validity`), and short-horizon CTRV/lane-constrained predictions (`predictor.py`). Divided carriageways, `out_of_range`, and low-confidence / high-sigma `geometrically_inconsistent` ego-target detections are gated from false high-risk scoring, while `WarningLifecycleEngine` applies persistence/deduplication hysteresis in isolated multi-camera sessions (`camera_manager.py`).
- **Intersection, Signal & Operations Intelligence:** Provides interactive metric world geometry editing (approaches, stop lines, crosswalks, queue zones), turning & VRU movement classification, movement-to-movement conflict matrices, queue vs. parked-car separation, manual signal-phase timelines and optional visual ROI signal-head extraction behind Advanced Disclosure (non-enforcement advisory only), historical persistence/recurrence aggregation, and IDM follower-wave counterfactual checks.

## Evaluation Summary (Held-Out Hybrid Real + SUMO Test Split & Benchmarks)

Evaluated via `python scripts/evaluate.py --include-extra` on **11 held-out test scenes** (`1,091,191` pair rows across `7` synthetic Eclipse SUMO scenes and `4` location-disjoint real-world NGSIM US-101 & Zenodo Songdo scenes; `172` SUMO SSM conflicts across `35 min` of SUMO testing: `105` TTC, `66` PET, `1` collision; tagged `hybrid_synthetic_and_real_trajectory` in `data/manifests/dataset_manifest.json`):

> **Run provenance:** The hybrid models (`models/risk/gbm.joblib` and `models/risk/mlp_gpu.pt`) and held-out evaluation were regenerated on 2026-12-15 (`data_provenance: hybrid_synthetic_and_real_trajectory`, `is_synthetic_only_training: false`, `leakage_check_passed: true`). The dashboard exporter verifies model, dataset-manifest, and all evaluation CSV hashes (`auxiliary_results_provenance: verified_matched`).

| Method | SUMO Event Recall (Caught / 172) | SUMO Event Precision | False Alarms / min | Median Lead Time | Moment F1 (All 11 Scenes) | Moment PR-AUC (All 11 Scenes) |
|---|---|---|---|---|---|---|
| Baseline: `TTC < 1.5 s` | 37.2% (64/172) | 13.4% | 9.771 | 1.40 s | 0.199 | 0.083 |
| Baseline: `TTC < 2.5 s` | 55.2% (95/172) | 9.8% | 22.829 | 2.30 s | 0.233 | 0.083 |
| Rule-based score (`thr 55`) | 50.0% (86/172) | 9.8% | 19.629 | 2.00 s | 0.233 | 0.070 |
| **Hybrid LightGBM (`gbm.joblib`, `thr 44`)** | **82.6% (142/172)** | **51.1%** | **3.800** | **1.90 s** | **0.502** | **0.569** |
| **Hybrid PyTorch MLP (`mlp_gpu.pt`, `thr 46`)** | **79.7% (137/172)** | **41.5%** | **5.429** | **1.90 s** | **0.473** | **0.505** |
| Legacy synthetic baseline (archived, `thr 22`) | 80.8% (139/172) | 55.2% | 3.200 | 1.90 s | 0.587 | 0.589 |

Additional held-out test metrics (`evaluation/results/comprehensive_metrics.json`):
- **ROC-AUC / Calibration:** `gbm.joblib` (`0.9860` ROC-AUC, `0.0046` ECE, `0.0024` Brier); `mlp_gpu.pt` (`0.9867` ROC-AUC, `0.0051` ECE, `0.0027` Brier).
- **Real-World `ngsim_us-101` (`127,638` rows, `430` positives):** hybrid `mlp_gpu.pt` (`0.1457` PR-AUC, `0.9526` ROC-AUC, `0.1552` F1) and `gbm.joblib` (`0.1251` PR-AUC, `0.9550` ROC-AUC, `0.1395` F1) substantially outperform the archived synthetic-only baseline (`0.0437` PR-AUC, `0.8328` ROC-AUC, `0.000` F1).
- **Mixed-VRU Evaluation (`vru_subset_ssm_eval`):** `mlp_gpu.pt` achieves `0.8791` PR-AUC / `0.9997` ROC-AUC / `0.678` F1; `gbm.joblib` achieves `0.4956` PR-AUC / `0.9991` ROC-AUC / `0.567` F1.
- **Score-band calibration (`calibration_sumo_labels.csv`):** observed conflict rate rises monotonically across predicted bands (`0.001` in `[0, 10]`, `0.032` in `(10, 30]`, `0.165` in `(30, 60]`, `0.563` in `(60, 80]`, `0.867` in `(80, 100]`). This is not probability calibration against real-world crashes.
- **Multi-Model Benchmark (`python scripts/compare_models.py --include-extra --fresh`):** deployed LightGBM (`0.660` PR-AUC, `0.628` F1) and PyTorch MLP (`0.585` PR-AUC, `0.582` F1) on the SUMO comparison split outperform Base 11-feature GBM (`0.520` PR-AUC, `0.515` F1) and Logistic Regression (`0.138` PR-AUC, `0.303` F1).
- **Canonical benchmark suite (`python scripts/evaluate_benchmark.py`):** catches all 3 synthetic trajectories (`benchmark_highway_rear_end` at `76.9%` peak risk with `+0.3 s` lead gain over `TTC < 1.5 s`, `benchmark_junction_crossing` at `60.0%`, `benchmark_highway_cut_in` at `60.0%` with `+0.6 s` lead gain). The critical times and minimum TTC values in this suite are hand-entered scripted labels, not ground truth derived from the trajectories (in the rear-end scene the follower passes through the lead), so the lead-time figures measure behaviour on a script, not accuracy.
- **Real-Video CPU Throughput (`12th Gen Intel i7-1255U`, `7.75 GB RAM`, `yolo26s+botsort` @ `960px`):** `scooter_nearmiss.mp4` (`2.03` fps, `60.0%` HIGH RISK, `0` leaked `geometrically_inconsistent` alerts), `motorcycle_overtake.mp4` (`2.65` fps, `61.3%` HIGH RISK), `traffic_corridor_clip.mp4` (`2.36` fps, `2` conflicts, `60.0%` HIGH RISK).
- **Tests (`pytest`):** verified across both `.venv` (Python `3.14.7`) and `.venv-py311` (Python `3.11.18`) with `678 passed, 0 skipped` (including unskipped Playwright Chromium DOM tests).

**Honest scope & limitations:** Supervised risk models (`gbm.joblib`, `mlp_gpu.pt`) combine `44` synthetic Eclipse SUMO scenes with `8` open real-world trajectory scenes (`NGSIM` + `Zenodo Songdo`), validated on `11` location-disjoint scenes (`leakage_check_passed: true`); road-specialized fine-tuned detector weights (`traffic_sota.pt`) require GPU/Colab execution; the monocular `DepthAnchor` wrapper is present with device selection but video inference relies on calibrated homography/optical flow; and real-world video footage (`data/raw/videos/`) relies on out-of-domain kinematic gating rather than labeled naturalistic crash records.

**Artifact provenance status:** `scripts/train_risk.py` writes a canonical training run ID and model/data/code/runtime hashes. `scripts/evaluate.py` binds its split, validation threshold selection, model, training run, feature scenes, evaluation code/runtime and generated CSV hashes. The dashboard exporter checks the model binary, training metadata, canonical manifest, and result files; the current bundle reports all checks matched. The run IDs are in `evaluation/results/comprehensive_metrics.json` and the exported dashboard. Reported score-band rates are against SUMO conflict labels, not real crash probability. Auxiliary comparison/ablation/SHAP files without run hashes remain historical evidence.

## License

This project is licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0`)**, matching the upstream Ultralytics YOLO dependency. See [`LICENSE`](LICENSE) for the full license text.
