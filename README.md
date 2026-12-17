# Automated Video-Based Traffic Conflict & Surrogate Safety Analysis Platform

> Did a dangerous interaction occur? Why was it dangerous? What could have reduced the risk?

Real-world traffic footage, forward-facing ego/dashcam streams, and Eclipse SUMO microsimulations flow through an end-to-end computer vision, kinematics, surrogate safety, directional driver guidance, and Web Studio platform. Python remains the primary codebase, paired with pre-built native engines (**ONNX Runtime**, **Polars**, **BoT-SORT / ByteTrack** with `lap`, and vectorized NumPy kernels), multi-tier compute (**low-end CPU PC**, **remote GPU inference server**, and **Google Colab Pro + 4 TB Google Drive**), and hardened `AGPL-3.0` packaging.

## Team

| Member | Area | Main Modules |
|---|---|---|
| Muhammad Suleman Tariq | Computer vision, tracking, camera geometry & kinematics | `src/traffic_conflict/detection/`, `tracking/`, `trajectory/` |
| Muhammad Usman Ansari | Surrogate safety metrics, risk modeling, EVT & evaluation | `src/traffic_conflict/metrics/`, `risk/`, `classification/`, `evaluation/` |
| Muhammad Jalal Khan | Explainability, counterfactuals, simulation & Web Studio | `src/traffic_conflict/explainability/`, `counterfactual/`, `simulation/`, `analytics/`, `server/`, `frontend/` |

## Pipeline & Architecture Overview

| Stage | Subsystem | Source Location |
|---|---|---|
| 01 | Vehicle & VRU Detection (`YOLO26` / `traffic_sota`, horizon crop fusion, ego-mount filtering) | `src/traffic_conflict/detection/` |
| 02 | Multi-Object Tracking (`BoT-SORT GMC` / `ByteTrack` via `lap`, stitching, sequential IDs) | `src/traffic_conflict/tracking/` |
| 03 | Calibration, PyrLK Visual Odometry, Depth Fusion, Corpus Adapters & Uncertainty | `src/traffic_conflict/trajectory/` |
| 04 | Pairwise SSMs (`TTC_1D/2D`, `OBB-TTC`, `MTTC`, `DRAC`, `PSD`, `PET`) & `fast_ops` Kernels | `src/traffic_conflict/metrics/` |
| 05 | Calibrated Risk Scoring (`HistGBM`, `TabularRiskMLP`, `TemporalRiskModel` GRU), EVT & Provenance | `src/traffic_conflict/risk/` |
| 06 | Conflict Type Taxonomy, Dashcam Event Evaluation & Multi-Axis Ablations | `src/traffic_conflict/classification/`, `evaluation/` |
| 07 | Explainability (TreeSHAP + Integrated Gradients), Counterfactuals & Intersection/Signal Analytics | `src/traffic_conflict/explainability/`, `counterfactual/`, `analytics/` |
| 08 | Live Dashcam Directional Guidance (`front`/`left-front`/`right-front`), Anti-Annoyance TTS & Backpressure | `src/traffic_conflict/pipeline/` |
| 09 | Multi-Tier Compute (ONNX/INT8 Runtime, Polars Acceleration, Colab GPU, Remote GPU Client) | `src/traffic_conflict/compute/` |
| 10 | Hardened REST / RFC 6455 WebSocket API, Observability (`/livez`, `/readyz`, `/metrics`), SQLite & Web Studio | `src/traffic_conflict/server/`, `storage/`, `frontend/` |

## Repository Structure

```text
Traffic-Conflict-Analysis/
├── configs/                YAML configs (`default.yaml`, `risk.yaml`, `detection.yaml`, `live_guidance.yaml`, `corpus_profiles.yaml`, `splits.yaml`)
├── data/
│   ├── manifests/          Dataset provenance and zero-leakage split manifests (`dataset_manifest.json`)
│   ├── raw/                Raw input videos and simulation exports (gitignored)
│   ├── interim/            Cached tracking CSVs (gitignored)
│   ├── processed/          Trajectories, parquet feature caches, and SUMO ground truth (gitignored)
│   └── app_state.sqlite    WAL-mode SQLite persistence (intersections, cameras, warnings, history, registry, experiment_runs)
├── docs/                   Architecture, operations/security, Colab GPU, `DATASET_ACQUISITION.md`, `NATIVE_ACCELERATION_BENCHMARKS.md`
├── evaluation/             Held-out evaluation CSVs, `comprehensive_metrics.json`, and canonical benchmarks
├── frontend/               Offline-bundled Web Studio SPA (Live Driver HUD, Remote GPU toggle, Calibration, Analytics, Models)
├── models/
│   ├── detector/           YOLO26 / ONNX / TensorRT weights (`*.pt`, `*.onnx`, `*.engine` gitignored)
│   └── risk/               Calibrated HistGBM / MLP / Temporal GRU / ONNX models (`*.json` tracked; binaries gitignored)
├── notebooks/              Colab Pro notebooks (`colab_gpu_runner.ipynb`, `colab_corpus_and_detector.ipynb`, `colab_risk_and_ablation.ipynb`)
├── report/                 Generated figures and summary reports
├── scripts/                Setup scripts (`setup_windows.ps1`, `setup_linux.sh`), corpus ingestion, export, benchmarks, remote server, compliance
├── simulation/sumo/        Eclipse SUMO networks, routes, and 7 scenarios on 4 road networks
├── src/traffic_conflict/   Core Python package
└── tests/                  Automated unit, security/observability, UI DOM, packaging, and cross-milestone tests
```

## Setup (Windows & Linux)

The release-verified runtime is **CPython 3.11**.

### Automated Setup Scripts
- **Windows (PowerShell):**
  ```powershell
  # Profiles: cpu | gpu | dev  (supports -DryRun to preview steps)
  powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1 -Profile dev
  ```
- **Linux / macOS (Bash):**
  ```bash
  # Profiles: cpu | gpu | dev  (supports --dry-run to preview steps)
  bash scripts/setup_linux.sh --profile cpu
  ```

### Manual Setup & Lockfiles
```bash
uv python install 3.11
uv venv .venv-py311 --python 3.11
# Windows: .venv-py311\Scripts\Activate.ps1
# Linux:   source .venv-py311/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python scripts/use_headless_opencv.py
python scripts/check_licenses.py
```

Requirements are split across `requirements.txt` (core CPU runtime with `onnxruntime`, `polars`, `psutil`, headless OpenCV), `requirements-dev.txt` (`onnx`, `pytest`, `playwright`, `jupyter`, `eclipse-sumo` via `requirements-sim.txt`), `requirements-gpu.txt` (`onnxruntime-gpu`, `lightgbm`, `onnxslim`, `transformers`, `timm`), and `requirements-gui.txt`. Hashed lockfiles are provided in [`requirements-lock-win-py311.txt`](requirements-lock-win-py311.txt) and [`requirements-lock-linux-py311-cpu.txt`](requirements-lock-linux-py311-cpu.txt).

## Usage

### 1. Start the Hardened Web Studio & API Server
```bash
python src/traffic_conflict/server/api_server.py 8000
# Open http://127.0.0.1:8000
```
- **Security & Auth:** Binds to `127.0.0.1` by default; non-loopback binds require `TCA_API_TOKEN` (>= 32 bytes, checked via constant-time `hmac.compare_digest`). Protected `/api/*`, `/api/v1/*`, `/outputs/*`, `/data/*`, and `/ws/*` routes enforce bearer auth, sliding-window rate limiting (`429` + `Retry-After`), size caps, SSRF stream validation (`TCA_ALLOW_PRIVATE_CAMERAS=1` / `TCA_ALLOW_PRIVATE_REMOTE=1`), and single-use opaque WebSocket tickets (`POST /api/v1/auth/ws-ticket`).
- **Observability & Compliance:** Exposes `/livez` (liveness), `/readyz` (model readiness), `/health` (`/api/health`, `/api/v1/health`), `/metrics` (Prometheus v0.0.4), `/api/v1/metrics` (JSON FPS/latency/TTS/fallback telemetry), `/api/v1/system/license` (`AGPL-3.0` Section 13 notice), and structured JSON logs (`TCA_LOG_FORMAT=json`) with token redaction.
- **No Baked Weights or Non-Commercial Datasets:** Container images exclude `models/**`, `outputs/**`, and raw datasets via `.dockerignore`. Mount `./models`, `./data`, and `./outputs` at runtime.

### 2. Live Dashcam Directional Guidance & Anti-Annoyance TTS
Forward-facing live streams (`src/traffic_conflict/pipeline/directional_zones.py`, `guidance.py`, `tts_scheduler.py`, `live_dashcam.py`, `configs/live_guidance.yaml`) classify tracked road users (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`) into `front`, `left-front`, `right-front` (filtering `rear` and parked roadside vehicles), estimate metric stopping distance and speed advisories (`BRAKE NOW`, `SLOW DOWN`, `EASE OFF`, `CLEAR`) when calibrated, and enforce bounded-queue backpressure (`maxsize=2` stale-frame eviction) plus an anti-annoyance TTS state machine (persistence gate, per-severity cooldowns, steady-state suppression, global floor, and critical-severity preemption).

### 3. Multi-Tier Compute: ONNX/INT8 CPU & Remote GPU Inference Server
```bash
# Export ONNX FP32 / QDQ INT8 / FP16 / optional TensorRT with parity sidecars
python scripts/export_artifacts.py --risk-model models/risk/mlp_gpu.pt --detector-weights models/detector/yolo26n.pt --quantize-int8

# Measure CPU PyTorch vs ONNX FP32/INT8 latency, FPS, and peak RSS
python scripts/benchmark_runtime.py --frames 20 --imgsz 640

# On a GPU PC or Colab Pro: start the Remote GPU Inference Server (HTTP + RFC 6455 /ws/v1/infer)
TCA_API_TOKEN=<32+_byte_secret> python scripts/remote_gpu_server.py --host 0.0.0.0 --port 8100

# Connect from a thin client (or configure via Web Studio Live -> Remote GPU with write-only token)
TCA_API_TOKEN=<32+_byte_secret> python scripts/remote_infer_client.py --url http://<gpu-host>:8100 --allow-private
```
`CameraSession` automatically routes frames to the remote GPU server when healthy and trips a circuit breaker back to local CPU ONNXRuntime (`fallback_local`) if the remote server is unreachable or slow.

### 4. Multi-Source Corpus Ingestion, Training & Colab Pro (4 TB Drive)
Beyond the staged baseline (`58` SUMO scenes, `8` NGSIM scenes, `8` Zenodo Songdo scenes, `KITTI`), the ingestion and training pipeline scales to 200 GB–1 TB+ corpora (`BDD100K`, `Waymo Open`, `nuScenes`, `Argoverse 2`, `DoTA/DAD/CCD`, `LevelXData highD/inD/rounD/exiD`, `INTERACTION`, full `NGSIM` & `Songdo`, `COCO-Traffic`).
- **Gated academic datasets (`inD`, `highD`, `rounD`, `exiD`, `ROCO`, `INTERACTION`):** Automated scraping or bypass of gated portals is intentionally **not** implemented. Obtain datasets manually under their respective academic licenses (place `inD`/`highD`/`rounD`/`exiD` under `data/real/ind/` and `ROCO`/`INTERACTION` under `data/real/roco/`), then run `python scripts/train_risk.py --real-benchmark` (or ingest via `scripts/ingest_corpus.py`).
- See **[`docs/DATASET_ACQUISITION.md`](docs/DATASET_ACQUISITION.md)** for step-by-step download instructions, checksum verification, 4 TB Google Drive directory layout, and non-commercial research scope policies (`configs/corpus_profiles.yaml`).
- Notebooks: [`notebooks/colab_gpu_runner.ipynb`](notebooks/colab_gpu_runner.ipynb), [`notebooks/colab_corpus_and_detector.ipynb`](notebooks/colab_corpus_and_detector.ipynb), and [`notebooks/colab_risk_and_ablation.ipynb`](notebooks/colab_risk_and_ablation.ipynb).
```bash
python scripts/ingest_corpus.py --dataset all --profile tier_200gb --source-dir /path/to/raw --out-dir /path/to/corpus --verify-checksums
python scripts/train_risk.py --corpus-manifest /path/to/corpus/corpus_manifest.json --model-type temporal_gru --out models/risk/temporal_risk.pt
python scripts/evaluate.py --out-dir artifacts/evaluation --dashcam-events /path/to/corpus/dashcam_events.parquet
python scripts/run_ablations.py --corpus-manifest /path/to/corpus/corpus_manifest.json --out-dir artifacts/evaluation
```

### 5. Profiling-First Native & Polars Acceleration
Python remains the primary implementation language. Hot paths use pre-built native engines (`onnxruntime`, `lap`, and `polars` Arrow streaming in `src/traffic_conflict/compute/polars_accel.py`) plus contiguous vectorized NumPy kernels in `src/traffic_conflict/metrics/fast_ops.py`. An optional Rust (`PyO3`/`maturin`) extension is gated on both toolchain availability and profiling criteria (`>= 15%` stage CPU time and `>= 2x` speedup). See **[`docs/NATIVE_ACCELERATION_BENCHMARKS.md`](docs/NATIVE_ACCELERATION_BENCHMARKS.md)** for measured before-vs-after tables and reproduction commands (`scripts/profile_hotpaths.py`, `scripts/benchmark_native.py`).

### 6. Docker & Docker Compose Deployment
```bash
# CPU Web Studio & local ONNX inference (http://127.0.0.1:8000)
TCA_API_TOKEN=<32+_byte_secret> docker compose up --build traffic-analysis

# Optional NVIDIA CUDA GPU remote inference worker (http://127.0.0.1:8100)
TCA_API_TOKEN=<32+_byte_secret> docker compose --profile gpu-worker up --build
```
Both `Dockerfile` (CPU Python 3.11) and `Dockerfile.gpu` (CUDA 12.4 + Python 3.11 + `onnxruntime-gpu`) run as non-root `USER app`, carry `AGPL-3.0` OCI labels, and mount `./models`, `./configs`, and `./outputs` externally.

## Evaluation Summary (Held-Out Hybrid Real + SUMO Test Split & Benchmarks)

Evaluated via `python scripts/evaluate.py --include-extra` on **11 held-out test scenes** (`1,091,191` pair rows across `7` synthetic Eclipse SUMO scenes and `4` location-disjoint real-world NGSIM US-101 & Zenodo Songdo scenes; `172` SUMO SSM conflicts across `35 min` of SUMO testing: `105` TTC, `66` PET, `1` collision; tagged `hybrid_synthetic_and_real_trajectory` in `data/manifests/dataset_manifest.json`):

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
- **Real-World `ngsim_us-101` (`127,638` rows, `430` positives):** hybrid `mlp_gpu.pt` (`0.1457` PR-AUC, `0.9526` ROC-AUC, `0.1552` F1) and `gbm.joblib` (`0.1251` PR-AUC, `0.9550` ROC-AUC, `0.1395` F1).
- **Mixed-VRU Evaluation (`vru_subset_ssm_eval`):** `mlp_gpu.pt` (`0.8791` PR-AUC, `0.9997` ROC-AUC, `0.678` F1); `gbm.joblib` (`0.4956` PR-AUC, `0.9991` ROC-AUC, `0.567` F1).
- **Canonical benchmark suite (`python scripts/evaluate_benchmark.py`):** catches all 3 synthetic trajectories (`benchmark_highway_rear_end` at `76.9%` peak risk with `+0.3 s` lead gain over `TTC < 1.5 s`, `benchmark_junction_crossing` at `60.0%`, `benchmark_highway_cut_in` at `60.0%` with `+0.6 s` lead gain). The critical times and minimum TTC values in this suite are hand-entered scripted labels, not ground truth derived from the trajectories (in the rear-end scene the follower passes through the lead), so the lead-time figures measure behaviour on a script, not accuracy.

**Honest scope & limitations:** Supervised canonical risk models (`gbm.joblib`, `mlp_gpu.pt`) combine `44` synthetic Eclipse SUMO scenes with `8` open real-world trajectory scenes (`NGSIM` + `Zenodo Songdo`), validated on `11` location-disjoint scenes (`leakage_check_passed: true`); road-specialized `traffic_sota.pt` and full 200 GB–1 TB+ corpus training target Colab Pro / GPU hosts; and score-band calibration is against SUMO conflict labels rather than real-world crash probabilities.

## License

This project is licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0`)**, matching the upstream Ultralytics YOLO dependency. Run `python scripts/check_licenses.py` to audit dependencies, frontend assets, and model/manifest `usage_scope` policies (`--strict-commercial` enforces commercial-clean artifacts only). See [`LICENSE`](LICENSE) for the full license text.
