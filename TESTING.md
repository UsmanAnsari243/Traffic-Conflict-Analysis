# How to test this project

This guide takes you from a fresh clone to a working Web Studio application, REST API server, and automated regression suite. Follow the steps in order and run every command from the repository root (the folder that contains `README.md`).

> **Important:** large data, trained models, and outputs are **not in git** (see `.gitignore`), so a fresh clone regenerates them locally. You can run `python run_all.py` to automate all steps below, or run each stage manually as documented here.

## 1. Set up (once)

You need **Python 3.11 to 3.14** and git. SUMO installs directly via pip (`eclipse-sumo` in `requirements.txt`), so no separate SUMO installation is required.

```bash
git clone https://github.com/UsmanAnsari243/Traffic-Conflict-Analysis.git
cd Traffic-Conflict-Analysis
python -m venv .venv
```

Activate the environment in **every new terminal**:

| OS / shell | Command |
|---|---|
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows cmd | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

```bash
pip install -r requirements.txt
```

The install includes PyTorch, Eclipse SUMO, Ultralytics YOLO26/YOLO11, scikit-learn, SHAP, and PyAV, so it can take a few minutes. Note on Windows PowerShell: if launching scripts directly without activating the environment, ensure `.venv\Scripts` is on `PATH` so `sumo` / `netgenerate` binaries resolve cleanly.

**VS Code users:** press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, then pick the `.venv` interpreter.

## 2. Unit tests

```bash
pytest -q -p no:cacheprovider
```

**Expected:** `76 passed`. GitHub Actions also runs the test suite on pushes and pull requests.

## 3. Generate simulation data

Build the multi-topology SUMO scenarios and simulate the disjoint `train`, `val`, and `test` splits defined in `configs/splits.yaml`:

```bash
python scripts/build_scenarios.py
python scripts/run_all_scenarios.py --split train val test
```

**Check:**
- `data/processed/trajectories/` holds **28 CSV files** (7 seeds × 4 scenarios), such as `near_miss_s1.csv`.
- `data/processed/ground_truth/` holds **28 SUMO SSM CSV files**, such as `near_miss_s3.csv`.

## 4. Train and evaluate the risk models

Feature extraction caches one parquet file per scene inside `data/processed/features/scenes/`. `scripts/train_risk.py` reads split assignments directly from `configs/splits.yaml` and fits calibrated `GradientBoostingClassifier` + `IsotonicRegression` models:

```bash
python scripts/build_dataset.py
python scripts/train_risk.py
python scripts/train_risk.py --label label --out models/risk/gbm_ttc.joblib
python scripts/evaluate.py
python scripts/evaluate_benchmark.py
```

Optional full model & feature-group ablation benchmark (~6–8 minutes):

```bash
python scripts/compare_models.py --fresh
python scripts/make_figures.py
```

**Check:**
- `data/processed/features/scenes/` contains 28 `.parquet` scene feature tables.
- `models/risk/gbm.joblib`, `models/risk/gbm.json`, `models/risk/gbm_ttc.joblib`, and `models/risk/gbm_ttc.json` exist.
- `evaluation/results/event_level_vs_sumo.csv`, `risk_vs_baseline_sumo_labels.csv`, `risk_vs_baseline.csv`, `calibration_sumo_labels.csv`, and `benchmark_comparison.csv` were updated.

**Reference results (held-out test seed 3, 152 SUMO conflicts across 20 min):**

Event-level performance (`evaluation/results/event_level_vs_sumo.csv`):

| Method | Caught / 170 | Event Recall | Event Precision | False Alarms / min | Median Lead |
|---|---|---|---|---|---|
| Baseline: TTC < 1.5 s | 62 | 0.365 | 0.133 | 9.514 | 1.40 s |
| Baseline: TTC < 2.5 s | 92 | 0.541 | 0.095 | 22.314 | 2.30 s |
| Rule-based score (thr 52) | 88 | 0.518 | 0.092 | 20.800 | 2.15 s |
| **ML risk score (SUMO-trained, thr 33)** | **135** | **0.794** | **0.573** | **2.829** | **1.90 s** |

Moment-level PR-AUC, ROC-AUC, Calibration & F1 (`evaluation/results/comprehensive_metrics.json`):
- **SUMO labels** (`risk_vs_baseline_sumo_labels.csv`): ML risk score reaches PR-AUC **0.673**, ROC-AUC **0.990**, F1 **0.639** (Precision `0.606`, Recall `0.675`, ECE `0.0004`, Brier `0.0016`) vs Baseline `TTC < 1.5 s` PR-AUC **0.077**, F1 **0.193**.
- **Future-TTC labels** (`risk_vs_baseline.csv`): Future-TTC ML model reaches PR-AUC **0.683**, ROC-AUC **0.993**, F1 **0.678** (Precision `0.635`, Recall `0.727`, ECE `0.0055`) vs Baseline `TTC < 1.5 s` PR-AUC **0.372**, F1 **0.419**.
- **Calibration** (`calibration_sumo_labels.csv`): observed SUMO conflict rate rises monotonically across score bands: `0.001` (`[0, 10]`), `0.160` (`(10, 30]`), `0.380` (`(30, 60]`), `0.728` (`(60, 80]`), `0.952` (`(80, 100]`).
- **Canonical benchmark suite** (`benchmark_comparison.csv`): `benchmark_highway_rear_end`, `benchmark_junction_crossing`, and `benchmark_highway_cut_in` all return `ml_caught = True`.

## 5. Exports and Unified Web Studio API Server

Export the multi-topology synthetic SUMO baseline assets (`data/manifests/dataset_manifest.json` + `frontend/data/dashboard.json`) and start the Web Studio server:

```bash
python scripts/build_dataset.py --include-extra
python scripts/export_dashboard_data.py
python src/traffic_conflict/server/api_server.py 8000
```

**Check:** `evaluation/results/comprehensive_metrics.json` and `data/manifests/dataset_manifest.json` are generated cleanly with `leakage_check_passed = true` and `demo_scene_count = 0`.

**UI & behavioral checks:**
- [ ] All unified web views (**Overview**, **Event Explorer**, **Spatial Hotspots**, **What-If Mitigations**, **Scenario Compare**, **Model Evidence**, **Upload & Real Video Studio Bridge**) and Live Stream telemetry load cleanly at `http://localhost:8000`.
- [ ] Analyzed real videos in **Upload** display calibration/uncertainty diagnostics and promote directly into the full 7-tab Studio Dashboard via **Load into Studio Dashboard** (`data_source.source_type = "real_video"`).
- [ ] Interactive **Playground** calls `POST /api/predict` for live ML risk probabilities and TreeSHAP feature contributions.

## 6. Video pipeline & live stream (optional, requires footage)

Place raw footage in `data/raw/videos/`, download detector weights once, calibrate ground points if camera geometry is fixed, and run either offline analysis or live streaming:

```bash
python scripts/download_weights.py
python scripts/calibrate.py --video data/raw/videos/junction1.mp4 --out configs/calib_junction1.json
python scripts/run_video.py --video data/raw/videos/junction1.mp4 --calib configs/calib_junction1.json
python scripts/stream_conflict.py --source data/raw/videos/junction1.mp4 --calib configs/calib_junction1.json --out outputs/live_junction1.mp4
```

You can also upload video files (with an optional calibration JSON) directly through the **Upload** page of `api_server.py` at `http://localhost:8000`. Reports persist to `outputs/<job_id>/report.json` and export to Markdown (`GET /api/export-report?job_id=<id>&format=md`) or JSON.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'cv2'` (or another package) | Ensure `.venv` is active, or invoke `.venv\Scripts\python.exe` directly. |
| `sumo` / `netgenerate` not found on Windows | Activate `.venv` or add `.venv\Scripts` to `PATH`. |
| `Could not read a frame from ...mp4` | Verify the video path exists and is readable by OpenCV / PyAV. |
| `FileNotFoundError` for scene features or `gbm.joblib` | Run steps 3, 4, and 5 in order (or `python run_all.py`). |
| Dashboard shows missing data or stale counts | Re-run step 5 (`export_dashboard_data.py` + `export_simulation_data.py`). |
| PowerShell blocks `Activate.ps1` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. |
