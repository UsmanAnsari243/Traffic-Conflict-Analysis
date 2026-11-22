# AI-Based Predictive and Explainable Traffic Conflict Analysis

> Did a dangerous interaction occur? Why was it dangerous? What could have reduced the risk?

Pre-recorded traffic videos, live streams, and SUMO simulations flow through a nine-stage pipeline that detects road users with YOLO26 + BoT-SORT, tracks and stitches trajectories with forward-backward visual odometry and analytical uncertainty propagation, computes surrogate safety & traffic engineering metrics, scores and explains risk, and bridges analyzed videos into a unified Web Studio (`frontend/` + `api_server.py`).

## Team

| Member | Area | Main folders |
|---|---|---|
| Muhammad Suleman Tariq | Computer vision and tracking | `src/traffic_conflict/detection`, `tracking`, `trajectory` |
| Muhammad Usman Ansari | AI risk and conflict analysis | `src/traffic_conflict/metrics`, `risk`, `classification`, `evaluation/` |
| Muhammad Jalal Khan | Simulation, explainability, interface | `src/traffic_conflict/explainability`, `counterfactual`, `simulation`, `simulation/sumo`, `dashboard/` |

Shared by all: `data/`, `tests/`, `docs/`, `report/`.

## Pipeline to folder map

| # | Stage | Code |
|---|---|---|
| 01 | Vehicle Detection | `src/traffic_conflict/detection/` |
| 02 | Vehicle Tracking | `src/traffic_conflict/tracking/` |
| 03 | Trajectory and Motion | `src/traffic_conflict/trajectory/` |
| 04 | Context-Aware Risk (features) | `src/traffic_conflict/risk/features.py` |
| 05 | Risk Score | `src/traffic_conflict/risk/scorer.py` |
| 06 | Conflict Classification | `src/traffic_conflict/classification/` |
| 07 | Explainable Analysis | `src/traffic_conflict/explainability/` |
| 08 | Counterfactual Intervention | `src/traffic_conflict/counterfactual/` |
| -- | TTC/PET baseline | `src/traffic_conflict/metrics/`, `evaluation/baselines/` |

## Folder structure

```
traffic-conflict-analysis/
├── configs/              YAML settings per stage (detection, tracking, risk, simulation)
├── data/
│   ├── raw/videos/       original traffic videos (not in git)
│   ├── raw/simulation/   raw SUMO exports (not in git)
│   ├── interim/          detections and tracks per video (not in git)
│   ├── processed/        trajectories and risk features ready for models (not in git)
│   ├── labels/           hand labels: conflict / no conflict, conflict type
│   └── samples/          one or two tiny clips that ARE in git, for unit & regression tests
├── models/
│   ├── detector/         YOLO weights (not in git)
│   └── risk/             trained risk / classification models (not in git)
├── notebooks/            numbered experiments, one per milestone
├── src/traffic_conflict/ the Python package; one sub-package per pipeline stage
│   ├── detection/  tracking/  trajectory/
│   ├── metrics/          TTC, PET
│   ├── risk/  classification/
│   ├── explainability/  counterfactual/
│   ├── simulation/       SUMO / TraCI runner
│   ├── pipeline/         end-to-end orchestration
│   └── utils/            config, I/O, drawing
├── simulation/sumo/      networks, routes and multi-topology SUMO scenarios
├── dashboard/            Streamlit app (app.py + pages/)
├── scripts/              command-line entry points (run video, run simulation, evaluate)
├── evaluation/           TTC/PET baseline and result tables
├── tests/                pytest unit tests
├── outputs/              annotated videos, figures, generated reports (not in git)
├── docs/                 architecture, datasets, weekly progress, diagrams
├── report/               final report and presentation
└── .github/              CI (runs tests on every push) and PR template
```

Rule of thumb: reusable logic goes in `src/`, things you run go in `scripts/` or `dashboard/`, exploration goes in `notebooks/`, and anything big or generated stays out of git.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q -p no:cacheprovider       # verify all unit tests pass
```

Or run everything end-to-end with one command:

```bash
python run_all.py                  # full build, train, evaluate, export, serve
python run_all.py --quick          # build only what is missing, then serve
```


## Usage

Step-by-step explanation of every module: `docs/build-guide.html`.

```bash
# 1. Simulation data. Seeds are fixed in configs/splits.yaml (44 train / 7 val / 7 test across 7 topologies)
python scripts/build_scenarios.py
python scripts/run_all_scenarios.py --split train val test --include-extra  # writes trajectories + SUMO SSM ground truth

# 2. Train & Provenance Manifest. Per-scene features live in data/processed/features/scenes/
python scripts/build_dataset.py --include-extra                 # caches features & writes data/manifests/dataset_manifest.json
python scripts/train_risk.py                                      # primary model trained on SUMO conflict labels
python scripts/train_risk.py --label label --out models/risk/gbm_ttc.joblib   # future-TTC baseline model

# 3. Held-out test evaluation, benchmark suite, and model ablation
python scripts/evaluate.py --include-extra  # moment/event tables + evaluation/results/comprehensive_metrics.json
python scripts/evaluate_benchmark.py        # canonical inD/highD-style benchmark suite (rear-end, crossing, cut-in)
python scripts/compare_models.py            # GBM vs random forest vs logistic regression + feature-group ablation
python scripts/make_figures.py              # report/figures/

# 4. Web Studio & REST API server
python scripts/export_dashboard_data.py                           # -> frontend/data/dashboard.json
python src/traffic_conflict/server/api_server.py 8000             # unified Web Studio, API (/api/predict, /api/analyze, /api/videos/<id>/studio, /api/live-stream, /api/export-report)

# 5. Real video, export & live streaming (see "Recording and calibrating real video" below)
python scripts/download_weights.py --all                          # downloads yolo26n.pt & yolo26s.pt into models/detector/
python scripts/export_detector.py --weights models/detector/yolo26n.pt --format onnx --dynamic  # optional ONNX/OpenVINO export
python scripts/calibrate.py --video data/raw/videos/junction1.mp4 --out configs/calib_junction1.json
python scripts/run_video.py --video data/raw/videos/junction1.mp4 --calib configs/calib_junction1.json
python scripts/stream_conflict.py --source data/raw/videos/junction1.mp4 --tracker botsort.yaml --out outputs/live_junction1.mp4
python -m evaluation.tracking --gt labels/junction1_mot.txt --tracks data/interim/tracks/junction1.csv
```

## Key Capabilities

- **Multi-class VRU & Vehicle Perception:** YOLO26 (`yolo26n.pt` / `yolo26s.pt` primary, `yolo11*` local fallback) + upper-horizon multi-scale crop fusion, ego-mount/handlebar/mirror masking, Camera-Motion-Compensated BoT-SORT (`botsort.yaml`) or ByteTrack, sequential display IDs (`#1..#N`), vanishing-point / 4-point homography calibration (`auto_estimate_homography`), forward-backward PyrLK visual odometry (`fb_err <= 1.5 px`), inverse-variance depth fusion with first-order Jacobian uncertainty (`pos_sigma_m`, `vel_sigma_mps`, `ttc_sigma_s`), and world vs. relative lead-vehicle velocity disambiguation (`_refine_moving_camera_lead_kinematics`).
- **SOTA Surrogate Safety & Traffic Engineering Analytics:** Beyond scalar 1D TTC, pairwise interactions compute 2D circular TTC (`ttc_2d`), oriented bounding-box TTC (`ttc_obb_2d`), acceleration-aware Modified TTC (`mttc_2d`), DRAC, Proportion of Stopping Distance (`psd`), kinetic collision impulse (`delta_v_kmh`), VRU conflict subtypes (`vru_crossing`, `vru_right_hook`, `vru_merge`), Extreme Value Theory (POT-GPD) crash-tail rates, and systemic traffic telemetry (`compute_traffic_analytics`: flow rates, V50/V85 speeds, headways, virtual tripwire TMCs, exposure rates, compliance violations).
- **Calibrated Risk, TreeSHAP & Closed-Loop Counterfactuals:** Gradient Boosting (LightGBM / HistGBM / GBM) calibrated via isotonic regression (`val` split), local TreeSHAP + kinematic override attribution, interactive Model Sandbox (`POST /api/predict`), live browser MJPEG telemetry (`GET /api/live-stream`, `GET /api/live-telemetry`), visual 4-point calibration preview (`POST /api/calibrate-preview`), fast tripwire/zone re-analysis (`POST /api/reanalyze-analytics`), and closed-loop counterfactual interventions (`slow_down`, `delay`, `minimum_slowdown` with secondary rear-end check).
- **GPU / Google Colab Acceleration:** `get_device_spec()` automatically enables CUDA FP16 inference (`device=0, half=True`) when a GPU is available and falls back cleanly to CPU/ONNX/OpenVINO otherwise. In Colab, install optional accelerators from `requirements.txt` (`lightgbm`, `onnxruntime-gpu`, `transformers`), run `python scripts/download_weights.py --all`, and launch `api_server.py`.

## Results (simulation, 4 unseen test scenes, 152 SUMO-flagged conflicts)

Ground truth is SUMO's own surrogate-safety log (88 TTC `< 1.5 s`, 64 PET `< 1.0 s`, plus collisions across 20 min of unseen test simulation on seed 3), independent of the model's features.

| Method | Conflicts caught | Warned >= 1 s early | Alert precision | False alarms / min | Median lead |
|---|---|---|---|---|---|
| TTC < 1.5 s (baseline) | 48.7% (74/152) | 36.8% | 13.0% | 22.50 | 1.6 s |
| TTC < 2.5 s | 66.4% (101/152) | 51.3% | 9.3% | 45.50 | 2.3 s |
| Rule-based score (thr 56) | 59.2% (90/152) | 45.4% | 9.5% | 38.75 | 2.0 s |
| **ML risk score (calibrated GBM, thr 37)** | **83.6% (127/152)** | **73.7%** | **57.8%** | **4.45** | **1.8 s** |

Moment level (SUMO ground-truth label): PR-AUC **0.694** (F1 **0.665**, precision **0.625**, recall **0.712**) vs **0.105** for the TTC baseline. Moment level (future-TTC label within 2 s): PR-AUC **0.753** (F1 **0.718**) vs **0.400** for the TTC baseline. Calibrated risk bands map directly to observed SUMO conflict rates (`0.0%` for `<=10`, `9.6%` for `(10, 30]`, `42.7%` for `(30, 60]`, `69.1%` for `(60, 80]`, and `92.2%` for `>80`).

Canonical benchmark suite (`python scripts/evaluate_benchmark.py`): catches all 3 synthetic inD/highD-style conflict scenarios (`benchmark_highway_rear_end`, `benchmark_junction_crossing`, `benchmark_highway_cut_in`) using `MLScorer` + `kinematic_adjust` (60.0% peak risk; `+0.3 s` early-warning lead over `TTC < 1.5 s` on highway rear-end).

Honest limits: quantitative risk-model validation is on synthetic Eclipse SUMO microsimulation splits (`44 train / 7 val / 7 test` scenes across urban grid, highway cut-in, rural opposing, and arterial crossing, explicitly tagged `synthetic_sumo` in `data/manifests/dataset_manifest.json`), supplemented by out-of-domain real-world dashcam/motorcycle/scooter video regression tests (`kinematic_adjust` uncertainty and carriageway gating prevent false alerts under perspective compression); counterfactual numbers come from trajectory re-scoring rather than full microscopic traffic re-simulation.

## Recording and calibrating real video

1. Film from a fixed, elevated position (bridge, rooftop, drone hovering still) looking down on one junction. 1080p, 25-30 FPS, tripod, no zoom changes, 3-10 minutes per clip, daylight, include at least a few tight interactions.
2. Measure at least 4 ground points that are visible in the frame and not on one line (lane-marking ends, kerb corners, zebra-crossing corners) with a tape or from a map, in metres.
3. `python scripts/calibrate.py` lets you click those points and writes `configs/calib_<name>.json`. Check that the printed reprojection error is under 0.5 m. Optionally add `"zone_world": [[x, y], ...]` (the junction box in the same metres) to the JSON so the junction-context feature works on video.
4. `run_video.py` writes `evaluation/results/video_stats_<name>.json` (FPS, vehicles, track length). For tracking accuracy, label about 300 frames in CVAT, export as MOT 1.1, and run `python -m evaluation.tracking` (MOTA, IDF1, ID switches).
5. The risk model was trained on simulation. Expect a domain gap on video: report the video results as a qualitative check, and compare with the TTC baseline on the same clip.

SUMO now installs through pip (`eclipse-sumo` in requirements.txt), so no separate installer or `SUMO_HOME` is needed.

## Putting it on GitHub with your teammates

```bash
cd traffic-conflict-analysis
git init
git add .
git commit -m "Initial project structure"
git branch -M main
git remote add origin https://github.com/<your-username>/traffic-conflict-analysis.git
git push -u origin main
```

Create the empty repo on GitHub first (no README, so it does not clash), then add teammates under **Settings > Collaborators**. Suggested workflow: each member works on a branch (`feature/tracking`, `feature/risk-score`, ...) and merges through a pull request so the tests run.

## Eight-week plan

| Week | Focus | Where the work lands |
|---|---|---|
| 1 | Design: scope, datasets, architecture | `docs/` |
| 2 | Detection: YOLO, preprocessing | `detection/`, `scripts/` |
| 3 | Tracking: IDs, trajectories, motion | `tracking/`, `trajectory/` |
| 4 | Safety metrics: distance, TTC/PET baseline | `metrics/`, `evaluation/baselines/` |
| 5 | Risk model: multi-factor features and scoring | `risk/`, `classification/` |
| 6 | Explain: explanations, counterfactuals | `explainability/`, `counterfactual/` |
| 7 | Simulation: SUMO, dashboard, integration | `simulation/`, `dashboard/`, `pipeline/` |
| 8 | Evaluation & QA: held-out metrics, 20-scenario regression, studio | `evaluation/`, `tests/` |
