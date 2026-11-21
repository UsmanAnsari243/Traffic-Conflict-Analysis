# AI-Based Predictive and Explainable Traffic Conflict Analysis

> Did a dangerous interaction occur? Why was it dangerous? What could have reduced the risk?

8-week semester project. Pre-recorded traffic videos and SUMO simulations flow through an eight-stage pipeline that detects vehicles, scores conflict risk, explains it, and tests counterfactual interventions, shown in a Streamlit dashboard.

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
│   └── samples/          one or two tiny clips that ARE in git, for demos and tests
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
├── simulation/sumo/      networks, routes and the 4 demo scenarios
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
pytest                              # quick check that the scaffold works
```


## Usage

Step-by-step explanation of every module: `docs/build-guide.html`.

```bash
# 1. Simulation data. Which seeds are train / val / test / demo is fixed in configs/splits.yaml
python scripts/build_scenarios.py
python scripts/run_all_scenarios.py --split train val test      # also writes SUMO's own conflict log (ground truth)

# 2. Train. Features are cached per scene; the model is calibrated on the validation seed
python scripts/build_dataset.py
python scripts/train_risk.py                                      # label = SUMO conflicts (primary model)
python scripts/train_risk.py --label label --out models/risk/gbm_ttc.joblib   # TTC-label model, for comparison

# 3. Evaluate on the held-out test seed, against SUMO's ground truth
python scripts/evaluate.py            # moment-level + event-level tables -> evaluation/results/
python scripts/compare_models.py      # GBM vs random forest vs logistic regression + feature-group ablation
python scripts/make_figures.py        # report/figures/

# 4. Demo scenes (never used for training), then the dashboards
python scripts/run_all_scenarios.py --split demo --analyse
python scripts/export_dashboard_data.py                           # -> frontend/data/dashboard.json
python scripts/export_simulation_data.py                          # -> frontend/data/sim/ (the animated Simulation view)
python -m http.server 8000 -d frontend                            # static dashboard, or:
streamlit run dashboard/app.py

# 5. Real video (see "Recording and calibrating real video" below)
python scripts/download_weights.py
python scripts/calibrate.py --video data/raw/videos/junction1.mp4 --out configs/calib_junction1.json
python scripts/run_video.py --video data/raw/videos/junction1.mp4 --calib configs/calib_junction1.json
python -m evaluation.tracking --gt labels/junction1_mot.txt --tracks data/interim/tracks/junction1.csv
```

## Results (simulation, 4 unseen test scenes, 156 SUMO-flagged conflicts)

Ground truth is SUMO's own surrogate-safety log (TTC < 1.5 s, PET < 1.0 s, collisions), independent of the model's features.

| Method | Conflicts caught | Warned >= 1 s early | Alert precision | False alarms / min |
|---|---|---|---|---|
| TTC < 1.5 s (baseline) | 38% | 28% | 12.5% | 16.8 |
| TTC < 2.5 s | 55% | 40% | 9% | 38.2 |
| **ML risk score (calibrated GBM)** | **81%** | **72%** | **63%** | **3.8** |

Moment level: PR-AUC 0.68 vs 0.08 for the best TTC threshold. Risk bands are calibrated (0.1%, 24%, 47%, 69%, 93% real conflict rate per band). Median lead time (1.9 s vs 1.7 s) is about the same as the baseline: the gain is fewer misses and fewer false alarms, not earlier warnings.

Honest limits: simulation only (no real video evaluated yet); one test seed; the `unsafe_lane_merge` class almost never occurs in SUMO and is unvalidated; counterfactual results are the model's estimate on replayed trajectories, not a re-simulation.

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
| 8 | Evaluation: testing, report, demo | `evaluation/`, `report/` |
