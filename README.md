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
# 1. Simulation data: build the 4 scenarios once, then run several seeds of each
python scripts/build_scenarios.py
for sc in safe_interaction potentially_dangerous near_miss after_intervention; do
  for s in 1 2 3; do python scripts/run_simulation.py --scenario $sc --seed $s --no-analyse; done
done

# 2. Video data (optional until the videos are ready): calibrate each camera once, then run
python scripts/download_weights.py
python scripts/calibrate.py --video data/raw/videos/junction1.mp4 --out configs/calib_junction1.json

# 3. Train the risk model (split by scene) and evaluate against the TTC baseline
python scripts/build_dataset.py
python scripts/train_risk.py \
  --val-scenes safe_interaction_s2 potentially_dangerous_s2 near_miss_s2 after_intervention_s2 \
  --test-scenes safe_interaction_s3 potentially_dangerous_s3 near_miss_s3 after_intervention_s3
python scripts/evaluate.py

# 4. Full analysis of demo scenes (events, explanations, counterfactuals), then the dashboard
for sc in safe_interaction potentially_dangerous near_miss after_intervention; do
  python scripts/run_simulation.py --scenario $sc --seed 7
done
python scripts/run_video.py --video data/raw/videos/junction1.mp4 --calib configs/calib_junction1.json
streamlit run dashboard/app.py
```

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
