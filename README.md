# Automated Video-Based Traffic Conflict & Surrogate Safety Analysis

> **Did a dangerous interaction occur? Why was it dangerous? What could have reduced the risk?**

An end-to-end **Artificial Intelligence** system for proactive road-safety analysis across pre-recorded traffic video, live camera/RTSP dashcam streams, and **Eclipse SUMO** microsimulations.

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](requirements.txt)

- **Repository:** <https://github.com/UsmanAnsari243/Traffic-Conflict-Analysis>
- **Course:** Artificial Intelligence (Semester Project) — Instructor: **Dr. Sohail Iqbal**
- **Team:** Muhammad Suleman Tariq, Muhammad Usman Ansari, Muhammad Jalal Khan *(see [Team Contributions](#7-team-contributions))*

---

## Contents

- [1. Problem Statement](#1-problem-statement)
- [2. AI Techniques & Design Justification](#2-ai-techniques--design-justification)
- [3. Data & Simulation Environment](#3-data--simulation-environment)
- [4. Working Implementation & Quickstart](#4-working-implementation--quickstart)
- [5. Quantitative Evaluation & Baseline Comparison](#5-quantitative-evaluation--baseline-comparison)
- [6. Analysis: Successes, Failures, Limitations & Future Work](#6-analysis-successes-failures-limitations--future-work)
- [7. Team Contributions](#7-team-contributions)
- [8. References, Licenses & Acknowledgments](#8-references-licenses--acknowledgments)

---

## 1. Problem Statement

Traditional road-safety audits depend on police crash reports, which are **reactive**, slow to accumulate, and severely under-report near-misses. Surrogate Safety Measures (**SSMs**) address this proactively by detecting severe interactions before crashes happen, yet simple threshold rules such as `TTC < 1.5 s` perform poorly in mixed real-world scenes:

- On held-out multi-topology evaluation (`172` conflict events across `35 min`), `TTC < 1.5 s` catches only **37.2% (`64/172`)** of conflicts while emitting **9.771 false alarms/min** (`13.4%` precision) because 1D headway rules miss lateral cut-ins, crossing angles, braking dynamics, and vulnerable road users (**VRUs**).
- Widening the threshold (`TTC < 2.5 s` or `3.5 s`) catches more events (`55.2%–57.6%`) only by exploding false alarms to **22.8–34.7/min**.

**Who this helps:**
- **Traffic & Municipal Engineers:** Audit intersections, hotspot heatmaps, turning movements, queue conflicts, and "What-If" speed/yield mitigations from roadside video or simulation.
- **Fleet & Driver Safety Systems:** Receive real-time directional warnings (`front`, `left-front`, `right-front`) with anti-annoyance speech scheduling on moving dashcams.
- **Transportation Researchers:** Benchmark tabular, neural, and temporal conflict risk models on reproducible, zero-leakage splits with SHAP attributions.

---

## 2. AI Techniques & Design Justification

Rather than trusting a single end-to-end black box, the platform combines interpretable AI stages where each method solves a specific physical or statistical bottleneck:

| Stage | Method Applied | Why This Method Was Chosen | Core Modules |
|---|---|---|---|
| **Perception** | **YOLO26** (`yolo26n/s` & fine-tuned `traffic_sota` across 6 classes: `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`) + upper-horizon ROI fusion + static ego-mount filtering | Separates VRUs from vehicles at highway/junction distances while rejecting fixed hood/windshield overlays on dashcams. | [`src/traffic_conflict/detection/`](src/traffic_conflict/detection/) |
| **Multi-Object Tracking** | **BoT-SORT** (Global Motion Compensation) & **ByteTrack** (`lap` linear assignment) + tracklet stitching | GMC stabilizes moving dashcam tracks; fast ByteTrack linear assignment maintains real-time throughput on CPU hosts. | [`src/traffic_conflict/tracking/`](src/traffic_conflict/tracking/) |
| **Geometry & Motion** | RANSAC/LMEDS 4-point homography or vanishing-point pinhole calibration, bidirectional **PyrLK** optical odometry, **RTS** smoothing, uncertainty propagation, multi-horizon rollout prediction | Recovers metric ground-plane coordinates, host ego speed, and explicit measurement bounds (`pos_sigma_m`, `ttc_sigma_s`) without requiring LiDAR. | [`src/traffic_conflict/trajectory/`](src/traffic_conflict/trajectory/) |
| **Kinematic SSMs** | 18 engineered features: `TTC_1D/2D`, swept oriented bounding-box `TTC_OBB`, `MTTC`, `DRAC`, `PSD`, `PET`, temporal derivatives (`dTTC/dt`, `closing_trend`), road context & VRU flags | Captures 2D crossing geometry, braking headroom, and closing acceleration that scalar `TTC < 1.5 s` ignores. | [`src/traffic_conflict/metrics/`](src/traffic_conflict/metrics/) |
| **Calibrated Risk Scoring** | **LightGBM** (`gbm.joblib`), PyTorch **TabularRiskMLP** (`mlp_gpu.pt` + ONNX FP32/QDQ INT8), attention-based **TemporalRiskModel** GRU (`temporal_risk.pt`, `seq_len=10`), isotonic calibration + `kinematic_adjust()` guard | Non-linear gradient boosting (`0.692` PR-AUC) and neural models (`0.585`) cleanly beat logistic regression (`0.138`) and 1D rules (`0.083`), while isotonic calibration & kinematic gating stabilize real-video transfer. | [`src/traffic_conflict/risk/`](src/traffic_conflict/risk/) |
| **Explainability & Tail Risk** | **TreeSHAP** / Integrated Gradients (`explainability/`) + Peak-Over-Threshold **EVT** (`evt.py`) | Explains *why* every conflict scored high (`PSD`, `TTC`, distance, speed, zone) instead of emitting an opaque percentage. | [`src/traffic_conflict/explainability/`](src/traffic_conflict/explainability/) |
| **Mitigation & Live Control** | Cubic-delay / speed-reduction **Counterfactual Search** + IDM follower-wave simulation + stateful **Anti-Annoyance TTS Scheduler** | Tests whether slowing down (`-20%`) or delaying (`+1.0 s`) prevents a conflict *without* creating a secondary rear-end wave; prevents spoken alert fatigue on live dashcams. | [`src/traffic_conflict/counterfactual/`](src/traffic_conflict/counterfactual/), [`src/traffic_conflict/pipeline/`](src/traffic_conflict/pipeline/) |

### Pipeline Data Flow

```text
Video / RTSP Stream / SUMO CSV
   │
   ├─► YOLO26 Detector + BoT-SORT/ByteTrack + Tracklet Stitching
   │
   ├─► Homography / Auto-VP Calibration + PyrLK Odometry + RTS Smoother
   │
   ├─► 18 Kinematic Features (TTC_OBB, PSD, DRAC, MTTC, dTTC/dt, VRU/Zone)
   │      │
   │      ├─► Calibrated Risk Model (LightGBM / PyTorch MLP / GRU) + Kinematic Guard
   │      ├─► TreeSHAP Feature Attribution & POT-EVT Tail Screening
   │      └─► Counterfactual Search (-20% Speed / +1 s Delay + IDM Follower Wave)
   │
   └─► Hardened Fast-REST & RFC 6455 WebSocket API + Offline Web Studio UI
```

---

## 3. Data & Simulation Environment

### Canonical Evaluation & Baseline Sources (Zero-Leakage Splits)

Strict split isolation is enforced in [`configs/splits.yaml`](configs/splits.yaml) and [`data/manifests/dataset_manifest.json`](data/manifests/dataset_manifest.json) (by random seed in simulation and by corridor/location in real trajectory benchmarks):

| Dataset / Simulator | Scale & Provenance | Source & License | Role in Project |
|---|---|---|---|
| **Eclipse SUMO Microsimulation** | `58` scenes (`44` train / `7` val / `7` held-out test) across `7` topologies on `4` road networks (`safe_interaction`, `potentially_dangerous`, `near_miss`, `after_intervention`, `highway_cutin`, `rural_opposing`, `arterial_cross` with mixed VRUs); independent SUMO SSM ground-truth logs (`TTC < 1.5 s`, `PET < 1.0 s`, collision) | [Eclipse SUMO](https://eclipse.dev/sumo/) (`EPL-2.0` / `GPL-2.0-or-later`, external CLI simulator under [`simulation/sumo/`](simulation/sumo/)) | Primary labeled benchmark, isotonic calibration, counterfactual verification |
| **USDOT / FHWA NGSIM** | `US-101`, `I-80`, `Lankershim`, `Peachtree` (`10 Hz` unified trajectories; `127,638` held-out rows on `us-101`) | [US DOT Transportation Data](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj) (`Public Domain`) | Real-world train/val (`I-80`, `Lankershim`, `Peachtree`) and location-disjoint test (`US-101`) |
| **Zenodo Songdo Traffic** | Georeferenced aerial drone trajectories (`29.97 Hz -> 10 Hz` canonical schema via `adapt_songdo`) | [Zenodo Record 10.5281/zenodo.13828383](https://zenodo.org/records/13828383) — Fonod et al. (2025) (`CC-BY-4.0`) | Location-disjoint real-world urban intersection validation & testing |

### Extended Multi-Source Training Corpus (Optional GPU / Colab Scale)

Beyond the staged `11`-scene baseline, [`scripts/ingest_corpus.py`](scripts/ingest_corpus.py) supports reproducible multi-terabyte ingestion (`configs/corpus_profiles.yaml` & [`docs/DATASET_ACQUISITION.md`](docs/DATASET_ACQUISITION.md)):

- **Open / Research Corpora:** `BDD100K` (UC Berkeley / BAIR Non-Commercial), `Waymo Open` (Waymo Non-Commercial), `Argoverse 2 Motion` & `nuScenes` (`CC BY-NC-SA 4.0`), `DoTA` / `DAD` / `CCD` dashcam anomaly benchmarks, `KITTI` (`CC BY-NC-SA 3.0`), and `COCO-2017 Traffic` (`CC-BY-4.0`). Non-commercial runs are automatically tagged `usage_scope="non_commercial_research"` in model sidecars and audited by [`scripts/check_licenses.py`](scripts/check_licenses.py).
- **Gated Academic Datasets (`inD`, `highD`, `rounD`, `exiD`, `ROCO`, `INTERACTION`):** Never scraped or bypassed automatically. Obtain manually under their academic licenses, place files under `data/real/ind/` (`inD`/`highD`/`rounD`/`exiD`) or `data/real/roco/` (`ROCO`/`INTERACTION`), and run `python scripts/train_risk.py --real-benchmark`.
- **Tracked vs. Gitignored Artifacts:** Source code, YAML configs, SUMO scenarios, `evaluation/results/*`, `frontend/data/dashboard.json`, and model JSON cards (`models/*/*.json`) live in Git. Large model binaries (`*.pt`, `*.joblib`, `*.onnx`) and raw datasets (`data/raw/`, `data/processed/`, `data/real/`) stay out of Git via [`.gitignore`](.gitignore). See [`docs/datasets.md`](docs/datasets.md).

---

## 4. Working Implementation & Quickstart

The release-verified runtime is **CPython 3.11** (Windows & Linux). All code, unit/UI/security tests, and evaluation pipelines run reproducibly from a fresh clone.

### Fresh Installation (Tested on Windows & Linux)

<details open>
<summary><b>Option A — One-Command Full Setup, Weights, Simulation, Training & Studio (Fresh Clone)</b></summary>

```bash
git clone https://github.com/UsmanAnsari243/Traffic-Conflict-Analysis.git
cd Traffic-Conflict-Analysis
python run_all.py
```

`run_all.py` creates `.venv`, installs [`requirements-dev.txt`](requirements-dev.txt), downloads `YOLO26` detector weights (`scripts/download_weights.py --all`), generates SUMO scenarios and training features if `models/risk/gbm.joblib` is absent, trains `gbm.joblib`, exports Studio data, starts the Web Studio at `http://127.0.0.1:8000`, and verifies tests. Once built, use `python run_all.py --quick` to start directly.

</details>

<details>
<summary><b>Option B — Manual Setup & Automated Scripts (CPU / GPU / Dev)</b></summary>

1. **Automated script:**
   - **Windows (PowerShell):** `powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1 -Profile dev`
   - **Linux / macOS (Bash):** `bash scripts/setup_linux.sh --profile dev`

2. **Or manual virtualenv (`uv` or `venv`):**
   ```bash
   python -m venv .venv-py311
   # Windows: .venv-py311\Scripts\Activate.ps1
   # Linux:   source .venv-py311/bin/activate
   python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   python -m pip install -r requirements-dev.txt
   python scripts/use_headless_opencv.py
   python -m playwright install chromium-headless-shell
   python scripts/check_licenses.py
   ```
   Hashed lockfiles exist in [`requirements-lock-win-py311.txt`](requirements-lock-win-py311.txt) and [`requirements-lock-linux-py311-cpu.txt`](requirements-lock-linux-py311-cpu.txt).

</details>

### Common Commands

```bash
# 1. Start the Web Studio & API server directly (serves dashboard UI immediately; /api/predict has rule fallback)
python src/traffic_conflict/server/api_server.py 8000
# Open http://127.0.0.1:8000  |  Liveness: /livez  |  Readiness: /readyz  |  Metrics: /metrics

# 2. Download YOLO26 detector weights & analyze a traffic video from CLI
python scripts/download_weights.py --all
python scripts/run_video.py path/to/traffic_clip.mp4 --mode balanced --out outputs/clip_audit

# 3. Reproduce risk training, held-out evaluation, ablations & synthetic benchmark suite
python scripts/evaluate.py --include-extra
python scripts/evaluate_benchmark.py
python scripts/export_dashboard_data.py

# 4. Run full automated verification suite (unit, security, observability, Playwright DOM UI, packaging)
ruff check src tests scripts
python scripts/check_licenses.py
pytest -q -rs -p no:cacheprovider
```

<details>
<summary><b>Multi-Tier Compute (ONNX/INT8 CPU, Remote GPU Server, Colab Pro & Docker Compose)</b></summary>

- **ONNX FP32 / QDQ INT8 & CPU Benchmark:**
  ```bash
  python scripts/export_artifacts.py --risk-model models/risk/mlp_gpu.pt --detector-weights models/detector/yolo26n.pt --quantize-int8
  python scripts/benchmark_runtime.py --frames 20 --imgsz 640
  ```
- **Remote GPU Inference Server (thin-client offload with local ONNX fallback):**
  ```bash
  TCA_API_TOKEN=<32+_byte_secret> python scripts/remote_gpu_server.py --host 0.0.0.0 --port 8100
  TCA_API_TOKEN=<32+_byte_secret> python scripts/remote_infer_client.py --url http://<gpu-host>:8100 --allow-private
  ```
- **Google Colab Pro Training Notebooks:** [`notebooks/colab_gpu_runner.ipynb`](notebooks/colab_gpu_runner.ipynb), [`notebooks/colab_corpus_and_detector.ipynb`](notebooks/colab_corpus_and_detector.ipynb), and [`notebooks/colab_risk_and_ablation.ipynb`](notebooks/colab_risk_and_ablation.ipynb).
- **Docker Compose (`AGPL-3.0`, non-root `USER app`, mounts `./models`, `./configs`, `./outputs`):**
  ```bash
  TCA_API_TOKEN=<32+_byte_secret> docker compose up --build traffic-analysis
  # Optional NVIDIA CUDA worker: TCA_API_TOKEN=<32+_byte_secret> docker compose --profile gpu-worker up --build
  ```

For full security, architecture, and acceleration details, see [`docs/architecture.md`](docs/architecture.md), [`docs/operations-and-security.md`](docs/operations-and-security.md), [`docs/NATIVE_ACCELERATION_BENCHMARKS.md`](docs/NATIVE_ACCELERATION_BENCHMARKS.md), and [`TESTING.md`](TESTING.md).

</details>

### Repository Structure

```text
Traffic-Conflict-Analysis/
├── configs/                YAML configs (detection, tracking, risk, live_guidance, splits, corpus_profiles)
├── data/                   Manifests (`dataset_manifest.json`), WAL SQLite state, gitignored raw/processed datasets
├── docs/                   Architecture, security/ops, dataset acquisition, Colab Pro & native benchmarks
├── evaluation/             Metrics runners, TTC/PET baselines & held-out CSV/JSON evaluation outputs
├── frontend/               Offline-bundled SPA Web Studio (Overview, Live HUD, Intersections, Events, Hotspots, What-If, Upload)
├── models/                 Tracked `.json` model cards & provenance sidecars (`.pt`/`.joblib`/`.onnx` gitignored)
├── notebooks/              Google Colab Pro training notebooks
├── report/                 Summary report (`final_report.md`) & generated figures
├── scripts/                Setup (`setup_windows.ps1`, `setup_linux.sh`), ingestion, training, export, remote GPU & compliance tools
├── simulation/sumo/        Eclipse SUMO networks, routes & 7 multi-topology scenarios
├── src/traffic_conflict/   Core Python package (detection, tracking, trajectory, metrics, risk, counterfactual, pipeline, compute, server, storage)
├── tests/                  Automated pytest suite (unit, security/auth, relay, ONNX/parity, Playwright UI DOM, packaging)
├── LICENSE                 GNU AGPL-3.0-or-later full license
├── requirements*.txt       Split runtime/dev/GPU/sim requirements + SHA-256 lockfiles
└── run_all.py              One-command end-to-end bootstrap & server launcher
```

---

## 5. Quantitative Evaluation & Baseline Comparison

All headline comparisons below are verified directly from [`evaluation/results/event_level_vs_sumo.csv`](evaluation/results/event_level_vs_sumo.csv), [`evaluation/results/model_comparison.csv`](evaluation/results/model_comparison.csv), [`evaluation/results/ablation.csv`](evaluation/results/ablation.csv), [`evaluation/results/shap_global.csv`](evaluation/results/shap_global.csv), and [`evaluation/results/comprehensive_metrics.json`](evaluation/results/comprehensive_metrics.json).

### 5.1 Event-Level Conflict Detection vs. Baselines (`11` Held-Out Test Scenes)

Evaluated across `1,091,191` pair moments (`7` synthetic SUMO scenes totaling `35 min` with `172` SUMO SSM conflicts: `105` TTC, `66` PET, `1` collision; plus `4` location-disjoint `NGSIM US-101` & `Songdo` scenes):

| Method | Conflicts Caught (`172`) | Event Recall | Event Precision | False Alarms / min | Median Lead Time | Caught >= 1 s Early | Moment F1 (`11` Scenes) | Moment PR-AUC (`11` Scenes) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline: `TTC < 1.5 s` | 64 / 172 | 37.2% | 13.4% | 9.771 | 1.40 s | 27.9% | 0.199 | 0.083 |
| Baseline: `TTC < 2.5 s` | 95 / 172 | 55.2% | 9.8% | 22.829 | 2.30 s | 43.0% | 0.233 | 0.083 |
| Baseline: `TTC < 3.5 s` | 99 / 172 | 57.6% | 7.2% | 34.686 | 2.40 s | 44.8% | — | — |
| Rule-based score (`thr 55`) | 86 / 172 | 50.0% | 9.8% | 19.629 | 2.00 s | 39.0% | 0.233 | 0.070 |
| **Hybrid LightGBM (`gbm.joblib`, `thr 44`)** | **142 / 172** | **82.6%** | **51.1%** | **3.800** | **1.90 s** | **69.2%** | **0.502** | **0.569** |
| **Hybrid PyTorch MLP (`mlp_gpu.pt`, `thr 46`)** | **137 / 172** | **79.7%** | **41.5%** | **5.429** | **1.90 s** | **65.1%** | **0.473** | **0.505** |
| Legacy synthetic baseline (archived, `thr 22`) | 139 / 172 | 80.8% | 55.2% | 3.200 | 1.90 s | 67.4% | 0.587 | 0.589 |

- **ROC-AUC & Probability Calibration (`11` scenes):** `gbm.joblib` achieves `0.9860` ROC-AUC (`0.0046` ECE, `0.0024` Brier); `mlp_gpu.pt` achieves `0.9867` ROC-AUC (`0.0051` ECE, `0.0027` Brier).
- **Mixed-VRU Subset (`vru_subset_ssm_eval`, `14,230` rows):** `mlp_gpu.pt` reaches **0.8791 PR-AUC**, **0.9997 ROC-AUC**, **0.6780 F1** (`95.2%` recall); `gbm.joblib` reaches **0.4956 PR-AUC**, **0.9991 ROC-AUC**, **0.5672 F1** (`90.5%` recall).

### 5.2 Model Family, Feature Ablation & Global SHAP Drivers

<details>
<summary><b>Model Comparison (`model_comparison.csv`), Feature Ablations (`ablation.csv`) & SHAP Importance (`shap_global.csv`)</b></summary>

- **Model Comparison (7 SUMO test scenes, `SUMO SSM` labels):**
  - `Logistic regression (18 features)`: `0.138` PR-AUC, `0.303` F1, `62.2%` event recall, `11.800` false alarms/min
  - `Gradient boosting (base 11 features)`: `0.520` PR-AUC, `0.515` F1, `77.3%` event recall, `3.800` false alarms/min
  - `Random forest (18 features)`: `0.645` PR-AUC, `0.622` F1, `74.4%` event recall, `2.229` false alarms/min
  - `PyTorch TabularRiskMLP (.pt)`: `0.585` PR-AUC, `0.582` F1, `73.8%` event recall, `2.200` false alarms/min
  - `LightGBM (18 features)`: `0.692` PR-AUC, `0.658` F1, `82.0%` event recall, `2.686` false alarms/min
- **Feature Group Ablations (`PR-AUC` delta from `0.670` reference):**
  - Dropping *direction & sideways motion*: **`-0.099`** (largest impact)
  - Dropping *speeds & braking demand*: **`-0.031`**
  - Dropping *road context (zone, density) & VRU*: **`-0.026`**
  - Dropping *TTC (1D & OBB)*: **`-0.017`** | Dropping *distance* or *temporal derivatives*: **`-0.009`**
- **Top Global TreeSHAP Drivers (`mean_abs_shap`):** `psd` (`1.0305`), `ttc_capped` (`0.7939`), `distance` (`0.7902`), `speed_max` (`0.5725`), `in_zone` (`0.5072`), `abs_lat` (`0.4278`), `heading_diff` (`0.4180`), `ttc_obb_capped` (`0.3983`).

</details>

### 5.3 Multi-Source Colab Pro A100 Corpus Training & Scripted Benchmark Suite

- **Large-Scale Corpus Training Sidecars (`usage_scope="non_commercial_research"`, tracked under `models/`):**
  - **Risk LightGBM (`models/risk/gbm_corpus.json`):** Trained on `35,178,494` rows (`2,944` scenes) and validated on `7,910,549` rows (`628` scenes) -> **0.7653 PR-AUC**, **0.9870 ROC-AUC**, **0.7146 F1**, **0.0003 ECE** (`thr 36.17`).
  - **Risk PyTorch MLP (`models/risk/mlp_gpu.json`):** Same `35.18M` train / `7.91M` val split -> **0.7593 PR-AUC**, **0.9874 ROC-AUC**, **0.7108 F1**, **0.0010 ECE** (`thr 41.12`).
  - **Temporal Attention GRU (`models/risk/temporal_risk.json`):** `10`-step sequence model across `1,309,716` validation windows (`10` epochs) -> **0.7630 PR-AUC**, **0.9881 ROC-AUC**, `0.0450` val loss.
  - **Custom Traffic Detector (`models/detector/traffic_sota.json`):** `YOLO26l` trained `40` epochs at `960px` on unified multi-dataset 6-class labels (`A100-SXM4-80GB`) -> **0.6931 mAP50**, **0.4370 mAP50-95**, **0.7422 precision**, **0.6298 recall**.
- **Canonical Synthetic Benchmark Suite (`python scripts/evaluate_benchmark.py`):** Catches all 3 deterministic trajectories (`benchmark_highway_rear_end` at `76.9%` peak risk with `+0.3 s` lead gain over `TTC < 1.5 s`, `benchmark_junction_crossing` at `60.0%`, `benchmark_highway_cut_in` at `60.0%` with `+0.6 s` lead gain). The critical times and minimum TTC values in this suite are hand-entered scripted labels, not ground truth derived from the trajectories (in the rear-end scene the follower passes through the lead), so the lead-time figures measure behaviour on a script, not accuracy.

---

## 6. Analysis: Successes, Failures, Limitations & Future Work

### Successes
- **2.2x Higher Recall with 61% Fewer False Alarms:** Hybrid LightGBM raises held-out conflict detection from `37.2%` (`TTC < 1.5 s`) to **`82.6%` (`142/172`)** while cutting false alarms from `9.771/min` down to **`3.800/min`** and preserving **`1.90 s`** median warning lead time.
- **Zero-Leakage Discipline & Interpretability:** Strictly disjoint scene/location splits, local TreeSHAP explanations on every conflict event, counterfactual intervention verification, and explicit `NOT EVALUATED` / uncertainty-gating rather than silently reporting bogus scores on uncalibrated video.
- **Production-Hardened Engineering:** Cross-platform `CPython 3.11` packaging, loopback/Bearer/SSRF/rate-limit security guards, ONNX/INT8 fallback, Web Studio SPA, and automated unit + Playwright browser DOM verification.

### Observed Failures & Honest Limitations
1. **Sparse Rural Opposing Conflicts (`rural_opposing`):** On `56,129` held-out `rural_opposing` rows in `comprehensive_metrics.json`, recall drops to **`9.76%` (`0.1307` PR-AUC)** for LightGBM and **`8.13%` (`0.1386` PR-AUC)** for PyTorch MLP because rare, high-closing-speed two-lane opposing trajectories produce few positive training moments and sharp late-onset transitions.
2. **Real-World Threshold Domain Shift (`ngsim_us-101`):** Across `127,638` held-out real highway rows (`430` positives), ROC-AUC remains strong (`0.9550` LightGBM / `0.9526` MLP), yet moment PR-AUC drops to **`0.1251` / `0.1457`** (`0.1395` / `0.1552` F1) because synthetic-calibrated probability thresholds fire extra false positives on real human car-following noise.
3. **Unwired Monocular Depth Module:** `DepthAnchor` exists in [`calibration.py`](src/traffic_conflict/trajectory/calibration.py) but is **not wired** into the video analysis pipeline; metric accuracy on monocular cameras still depends on road homography / vanishing-point geometry (`baseline_uncertainty_m`), degraded by camera pitch or occlusion.
4. **Weight & Binary Provisioning:** Trained checkpoints (`.pt`, `.joblib`, `.onnx`) are excluded from Git by size/license policy; full offline inference on a fresh clone requires downloading detector weights (`download_weights.py`) or training/staging risk checkpoints (`run_all.py`).

### Possible Improvements
- **Rural & Cross-Domain Training:** Weight or oversample sparse opposing-lane geometry interactions (`rural_opposing`) and calibrate thresholds separately for real naturalistic vs. synthetic splits using licensed `inD`/`highD`/`INTERACTION` trajectories.
- **Wire Temporal GRU & Monocular Depth:** Promote `TemporalRiskModel` (`temporal_risk.pt`, `0.7630` PR-AUC) into the real-time ONNX inference path and connect `DepthAnchor` fusion for uncalibrated dashcam feeds.
- **Multi-Camera Spatial Handoff:** Correlate tracks across overlapping intersection cameras to measure queue spillback across corridor links.

---

## 7. Team Contributions

| Team Member | Primary Areas | Key Owned Modules |
|---|---|---|
| **Muhammad Suleman Tariq** | Computer vision, multi-object tracking, camera geometry & kinematics | [`detection/`](src/traffic_conflict/detection/), [`tracking/`](src/traffic_conflict/tracking/), [`trajectory/`](src/traffic_conflict/trajectory/) |
| **Muhammad Usman Ansari** | Surrogate safety measures, ML/DL risk modeling, EVT & quantitative evaluation | [`metrics/`](src/traffic_conflict/metrics/), [`risk/`](src/traffic_conflict/risk/), [`classification/`](src/traffic_conflict/classification/), [`evaluation/`](evaluation/) |
| **Muhammad Jalal Khan** | Explainability (TreeSHAP), counterfactual simulation, Web Studio, backend API, security & Colab/GPU training | [`explainability/`](src/traffic_conflict/explainability/), [`counterfactual/`](src/traffic_conflict/counterfactual/), [`analytics/`](src/traffic_conflict/analytics/), [`compute/`](src/traffic_conflict/compute/), [`pipeline/`](src/traffic_conflict/pipeline/), [`server/`](src/traffic_conflict/server/), [`storage/`](src/traffic_conflict/storage/), [`frontend/`](frontend/), [`notebooks/`](notebooks/) |

---

## 8. References, Licenses & Acknowledgments

### Academic Integrity & Project License
This project is licensed under the **GNU Affero General Public License v3.0 ([`LICENSE`](LICENSE))**, matching upstream `Ultralytics YOLO` licensing. All external libraries, models, datasets, assets, and foundational papers are acknowledged below; all pipeline integration, feature engineering, calibration/gating logic, counterfactual simulation, Web Studio UI, security hardening, and evaluation harnesses are our team's original work. Run `python scripts/check_licenses.py` (`--strict-commercial` for commercial-clean audits) to verify dependency and artifact compliance.

### External Software, Assets & Datasets Credited
- **Detection, Tracking & ML Frameworks:** [Ultralytics YOLO26](https://docs.ultralytics.com/) (`AGPL-3.0`), [PyTorch](https://pytorch.org/) (`BSD-3-Clause`), [LightGBM](https://lightgbm.readthedocs.io/) (`MIT`), [scikit-learn](https://scikit-learn.org/) (`BSD-3-Clause`), [SHAP](https://shap.readthedocs.io/) (`MIT`), [OpenCV](https://opencv.org/) (`Apache-2.0`), [ONNX Runtime](https://onnxruntime.ai/) (`MIT`), [Polars](https://pola.rs/) (`MIT`), [lap](https://github.com/gatagat/lap) (`BSD-2-Clause`).
- **Simulation & Frontend Assets:** [Eclipse SUMO](https://eclipse.dev/sumo/) (`EPL-2.0`), [Apache ECharts](https://echarts.apache.org/) (`Apache-2.0`, bundled locally), Montserrat font (`SIL OFL 1.1`, bundled in [`frontend/assets/fonts/OFL.txt`](frontend/assets/fonts/OFL.txt)).
- **Datasets:** USDOT/FHWA NGSIM (`Public Domain`), Songdo Traffic [`10.5281/zenodo.13828383`](https://zenodo.org/records/13828383) (`CC-BY-4.0`), plus optional Colab/GPU training corpora (`BDD100K`, `Waymo Open`, `Argoverse 2`, `nuScenes`, `DoTA`, `DAD`, `CCD`, `KITTI`, `COCO-2017`) under their respective non-commercial / academic licenses.

### Literature References
1. **Hayward, J. C.** (1972). Near-Miss Determination Through Use of a Scale of Danger. *Highway Research Record*, 384, 24–35.
2. **Allen, B. L., Shin, B. T., & Cooper, P. J.** (1978). Analysis of Traffic Conflicts and Collisions. *Transportation Research Record*, 667, 67–74.
3. **Hyden, C.** (1987). The Development of a Method for Traffic Safety Evaluation: The Swedish Traffic Conflicts Technique. *Bulletin 70*, Lund Institute of Technology.
4. **Gettman, D., Pu, L., Sayed, T., & Shelby, S.** (2008). *Surrogate Safety Assessment Model and Validation: Final Report*. FHWA-HRT-08-051, US Federal Highway Administration.
5. **Ke, G., et al.** (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS*, 30.
6. **Lopez, P. A., et al.** (2018). Microscopic Traffic Simulation using SUMO. *IEEE ITSC*, 2575–2582.
7. **Lundberg, S. M., et al.** (2020). From Local Explanations to Global Understanding with Explainable AI for Trees. *Nature Machine Intelligence*, 2, 56–67.
8. **Aharon, N., Orfaig, R., & Bobrovsky, B.-Z.** (2022). BoT-SORT: Robust Associations Multi-Pedestrian Tracking. *arXiv:2206.14651*.
9. **Fonod, R., Cho, H., Yeo, H., & Geroliminis, N.** (2025). Advanced Computer Vision for Extracting Georeferenced Vehicle Trajectories from Drone Imagery. *Transportation Research Part C: Emerging Technologies*, 178, 105205.
