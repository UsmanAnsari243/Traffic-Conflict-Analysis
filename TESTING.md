# How to test this project

This guide takes you from a fresh clone to a working Web Studio application, REST API server, and automated regression suite. Follow the steps in order and run every command from the repository root (the folder that contains `README.md`).

> **Important:** large data, trained models, and outputs are **not in git** (see `.gitignore`), so a fresh clone regenerates them locally. You can run `python run_all.py` to automate all steps below, or run each stage manually as documented here.

## 1. Set up (once)

You need **CPython 3.11** (what CI and Docker use; other versions are not release-verified) and git. SUMO installs directly via pip (`eclipse-sumo` in `requirements.txt`), so no separate SUMO installation is required.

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
pip install -r requirements-dev.txt
```

The install includes Eclipse SUMO, Ultralytics YOLO26 (which brings PyTorch), scikit-learn, SHAP, and PyAV, so it can take a few minutes. Note on Windows PowerShell: if launching scripts directly without activating the environment, ensure `.venv\Scripts` is on `PATH` so `sumo` / `netgenerate` binaries resolve cleanly.

**VS Code users:** press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, then pick the `.venv` interpreter.

## 2. Unit tests & Windows verification

```bash
pytest -q -p no:cacheprovider
```

On Windows, run with `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider`. `tests/conftest.py` isolates `TCA_DB_PATH` to a temporary SQLite database during `pytest` runs. Frontend modules can also be syntax-checked with `node --check` and verified via Node DOM tests in `tests/test_frontend_js.py` (`tests/test_ui_dom.py` skips cleanly when Python `playwright` is not installed). Linux-only Docker/CI checks (`DEP-1` Linux full suite, `N-F-2` / `DEP-2` Linux/CUDA Docker builds, and `N-F-6` `ubuntu-latest` CI leg) remain deferred for Windows-primary development.

## 3. Generate simulation data

Build the multi-topology + mixed-VRU SUMO scenarios and simulate the disjoint `train`, `val`, and `test` splits defined in `configs/splits.yaml`:

```bash
python scripts/build_scenarios.py
python scripts/build_extra_scenarios.py --with-vru --simulate --end 300
python scripts/run_all_scenarios.py --split train val test --include-extra
```

**Check:**
- `scripts/run_all_scenarios.py` writes `data/processed/trajectories/*.csv` and `data/processed/ground_truth/*.csv` (such as `near_miss_s3.csv`) for the 4 base `urban_grid` scenarios (`28` scenes).
- `scripts/build_extra_scenarios.py --with-vru --simulate --end 300` writes raw SUMO XMLs (`data/raw/simulation/`) and `.parquet` feature tables (`data/processed/features/scenes/`) directly for the extra topologies (`highway_cutin`, `rural_opposing`, `arterial_cross`), bringing the cache to all `58` scenes across the 7 topologies.

## 4. Train and evaluate the risk models

Feature extraction caches one parquet file per scene inside `data/processed/features/scenes/`. `scripts/train_risk.py` reads split assignments directly from `configs/splits.yaml` and fits calibrated `HistGradientBoostingClassifier` + `IsotonicRegression` models.

> **Score calibration note (`D1`):** The 0–100 ML risk score is calibrated against synthetic SUMO surrogate safety measure (SSM) conflict labels (`label_ssm` / `label`), **not** real-world crash probabilities. Protected `configs/risk.yaml` retains its original baseline comment untouched to preserve SHA-256 provenance.

```bash
python scripts/build_dataset.py --include-extra
python scripts/train_risk.py --label label_ssm --include-extra
python scripts/train_risk.py --label label --include-extra --out models/risk/gbm_ttc.joblib
python scripts/evaluate.py --include-extra
python scripts/evaluate_benchmark.py
```

For isolated experiments that must not modify the protected baseline artifacts (`evaluation/results/**` or `data/manifests/dataset_manifest.json`), pass explicit output directories/flags:

```bash
python scripts/build_dataset.py --zone-mode polygon --feature-dir artifacts/features --manifest-out artifacts/dataset_manifest.json
python scripts/evaluate.py --include-extra --out-dir artifacts/evaluation
python scripts/compare_models.py --include-extra --fresh --out-dir artifacts/evaluation
python scripts/export_dashboard_data.py --eval-dir artifacts/evaluation --out artifacts/dashboard.json
```

Optional full model & feature-group ablation benchmark (~3–6 minutes):

```bash
python scripts/compare_models.py --include-extra --fresh
python scripts/make_figures.py
```

**Check:**
- `data/processed/features/scenes/` contains the 58 `.parquet` scene feature tables (`44` train / `7` val / `7` test) and `data/manifests/dataset_manifest.json` (`is_synthetic_only_training = true`, `real_trajectory_scenes = 0`).
- `models/risk/gbm.joblib`, `models/risk/gbm.json`, `models/risk/gbm_ttc.joblib`, and `models/risk/gbm_ttc.json` exist.
- `evaluation/results/event_level_vs_sumo.csv`, `risk_vs_baseline_sumo_labels.csv`, `risk_vs_baseline.csv`, `calibration_sumo_labels.csv`, and `benchmark_comparison.csv` were updated.

**Reference results (held-out test seed 3 + 105, 172 SUMO conflicts across 35 min):**

Event-level performance (`evaluation/results/event_level_vs_sumo.csv`):

| Method | Caught / 172 | Event Recall | Event Precision | False Alarms / min | Median Lead |
|---|---|---|---|---|---|
| Baseline: TTC < 1.5 s | 64 | 0.372 | 0.134 | 9.771 | 1.40 s |
| Baseline: TTC < 2.5 s | 95 | 0.552 | 0.098 | 22.829 | 2.30 s |
| Rule-based score (thr 55) | 87 | 0.506 | 0.098 | 19.771 | 2.00 s |
| **ML risk score (SUMO-trained, thr 29)** | **133** | **0.773** | **0.679** | **1.686** | **1.80 s** |

Moment-level PR-AUC, ROC-AUC, Calibration & F1 (`evaluation/results/comprehensive_metrics.json`):
- **SUMO labels** (`risk_vs_baseline_sumo_labels.csv`): ML risk score reaches PR-AUC **0.6675**, ROC-AUC **0.9891**, F1 **0.6449** (Precision `0.6923`, Recall `0.6036`, ECE `0.0005`, Brier `0.0016`) vs Baseline `TTC < 1.5 s` PR-AUC **0.083**, F1 **0.200**.
- **VRU subset (`vru_subset_ssm_eval`, 14,230 rows):** Precision **0.5769**, Recall **0.7143**, F1 **0.6383**, PR-AUC **0.6107**, ROC-AUC **0.9993** (`vru_involved` global TreeSHAP `0.037`).
- **Calibration** (`calibration_sumo_labels.csv`): observed SUMO conflict rate rises monotonically across score bands: `0.001` (`[0, 10]`), `0.178` (`(10, 30]`), `0.539` (`(30, 60]`), `0.767` (`(60, 80]`), `0.953` (`(80, 100]`).
- **Canonical benchmark suite** (`benchmark_comparison.csv`): `benchmark_highway_rear_end`, `benchmark_junction_crossing`, and `benchmark_highway_cut_in` all return `ml_caught = True`.

## 5. Exports and Unified Web Studio API Server

Export clean evidence JSON + real-video workspace shell (`frontend/data/dashboard.json`) and start the hardened Web Studio server (`127.0.0.1:8000` default bind, SQLite persistence at `data/app_state.sqlite`):

```bash
python scripts/export_dashboard_data.py
python src/traffic_conflict/server/api_server.py 8000
```

**Check:** `evaluation/results/comprehensive_metrics.json` and `data/manifests/dataset_manifest.json` are generated cleanly with `leakage_check = true`, `synthetic_scenes = 58`, and `real_trajectory_scenes = 0`.

**UI & behavioral checks:**
- [ ] All Web Studio views (**Overview**, **Live Stream**, **Intersections & Signals**, **Traffic Ops & History**, **Event Explorer**, **Models & Compute**, **Spatial Hotspots**, **Video Compare**, **What-If Mitigations**, **Risk Calculator**, and **Video Analysis**) load cleanly at `http://localhost:8000` with progressive-disclosure `<details>` panels collapsed by default and core controls immediately accessible.
- [ ] Analyzed real videos in **Upload** display calibration/uncertainty diagnostics and promote directly into the Studio Dashboard via **Load into Studio Dashboard** (`data_source.source_type = "real_video"`), while persisting rollups into SQLite (`data/app_state.sqlite`), and show both `risk_peak` and raw ML `risk_model_peak` when kinematic safety overrides apply.
- [ ] On **Live Stream**, stream errors replace `"Stream ready"` with `"Stream unavailable"`, and stream end resets `"Tracked Users"` to `0` and clears all rows from `"Tracked Objects"`.
- [ ] Interactive **Playground** (`What-If` sandbox) hydrates from the loaded event and calls `POST /api/predict` for live ML risk probabilities and TreeSHAP feature contributions.

## 6. Colab GPU training & evaluation workflow

GPU-aware training and checkpointing live in `src/traffic_conflict/compute/colab_gpu.py` and `src/traffic_conflict/risk/gpu_trainer.py`, orchestrated by `scripts/colab_train_and_serve.py`, `scripts/train_detector.py`, and the thin resumable notebook `notebooks/colab_gpu_runner.ipynb`.

- **Auto precision & VRAM scaling:** `detect_gpu_profile()` selects `bfloat16` + TF32 on `L4`/`A100` (SM >= 8), `float16` + `GradScaler` on `T4`, or `float32` on CPU, and scales batch size and gradient accumulation to available VRAM.
- **Persistent storage (`ARTIFACT_DIR`):** Set `ARTIFACT_DIR` (for example `/content/drive/MyDrive/traffic_conflict_ai/artifacts` on Colab, or `./artifacts` locally) so checkpoints, trained weights, logs, and evaluation outputs never rely solely on ephemeral `/content/` storage.
- **Resumable checkpoints & offline safety:** `save_checkpoint()` / `load_checkpoint()` persist model, optimizer, scheduler, `GradScaler`, epoch, step, `best_metric`, and Python/NumPy/Torch/CUDA RNG states. Weights and datasets are never downloaded automatically unless explicitly requested (`--download-weights` on `colab_train_and_serve.py`, or omitting `--offline` on `train_detector.py`).

```bash
python scripts/colab_train_and_serve.py --check
python scripts/colab_train_and_serve.py --train-gpu-risk --zone-mode polygon --holdout-topology highway_cutin
python scripts/train_detector.py --dataset custom --custom-yaml path/to/data.yaml --offline --resume
```

## 6. Video pipeline & live stream (optional, requires footage)

Place raw footage in `data/raw/videos/`, download detector weights once, calibrate ground points if camera geometry is fixed, and run either offline analysis or live streaming:

```bash
python scripts/download_weights.py --all
python scripts/calibrate.py --video data/raw/videos/junction1.mp4 --out configs/calib_junction1.json
python scripts/run_video.py --video data/raw/videos/junction1.mp4 --calib configs/calib_junction1.json
python scripts/stream_conflict.py --source data/raw/videos/junction1.mp4 --calib configs/calib_junction1.json --out outputs/live_junction1.mp4
```

You can also upload video files (with an optional calibration JSON) directly through the **Upload** page or configure registered cameras and intersections via `/api/v1/cameras` and `/api/v1/intersections`. Reports persist to `outputs/<job_id>/report.json` and SQLite (`data/app_state.sqlite`), and export to Markdown (`GET /api/export-report?job_id=<id>&format=md`) or JSON.

## Troubleshooting

- **Windows: `pip install` fails with a missing-file or path error.** `eclipse-sumo` installs very long file names. Clone into a short folder (for example `C:\src\tca`) or enable Windows long path support.

| Problem | Fix |
|---|---|
| `No module named 'cv2'` (or another package) | Ensure `.venv` is active, or invoke `.venv\Scripts\python.exe` directly. |
| `sumo` / `netgenerate` not found on Windows | Activate `.venv` or add `.venv\Scripts` to `PATH`. |
| `Could not read a frame from ...mp4` | Verify the video path exists and is readable by OpenCV / PyAV. |
| `FileNotFoundError` for scene features or `gbm.joblib` | Run steps 3, 4, and 5 in order (or `python run_all.py`). |
| Dashboard shows empty real workspace or stale counts | Analyze a clip under **Upload** (or select an analyzed clip), and re-run `python scripts/export_dashboard_data.py` if evaluation metrics changed. |
| PowerShell blocks `Activate.ps1` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. |
