# Testing & Verification Guide

This guide covers environment setup, automated verification (`pytest`, `ruff`, `node --check`, `check_licenses.py`, Playwright UI DOM tests), Docker/Compose packaging validation, multi-tier compute benchmarks, and reproducible training/evaluation workflows. Run every command from the repository root.

> **Important:** Large datasets, trained model weights (`*.pt`, `*.joblib`, `*.onnx`), and generated outputs are excluded from Git (`.gitignore` / `.dockerignore`).

---

## 1. Environment Setup (CPython 3.11)

The CI and Docker target is **CPython 3.11**.

### Quick Setup (Windows & Linux)
```powershell
# Windows (PowerShell): profiles = cpu | gpu | dev
powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1 -Profile dev -InstallPlaywright
```
```bash
# Linux / macOS (Bash): profiles = cpu | gpu | dev
bash scripts/setup_linux.sh --profile dev --install-playwright
```

### Manual / Lockfile Setup
```bash
uv python install 3.11
uv venv .venv-py311 --python 3.11
# Windows PowerShell: .venv-py311\Scripts\Activate.ps1
# Linux / macOS:      source .venv-py311/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python scripts/use_headless_opencv.py
python -m playwright install chromium-headless-shell
```
Or sync deterministically with hashes:
- Windows: `uv pip sync --python .venv-py311\Scripts\python.exe requirements-lock-win-py311.txt`
- Linux CPU: `pip install --require-hashes --no-deps --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock-linux-py311-cpu.txt`

---

## 2. Automated Test Suite, Linting & Compliance Checks

```bash
# 1. Full pytest suite (unit, security/observability, TTS/guidance, ONNX/remote, native parity, Playwright DOM, packaging)
pytest -q -p no:cacheprovider

# 2. Static lint
ruff check src tests scripts

# 3. Frontend JavaScript syntax check (bash / Git Bash)
for f in frontend/assets/js/**/*.js; do node --check "$f"; done

# 4. AGPL-3.0 license & usage_scope compliance audit
python scripts/check_licenses.py
# Strict commercial-clean check (fails if non_commercial_research artifacts exist in manifests/models):
# python scripts/check_licenses.py --strict-commercial
```

On Windows without activating the venv, prefix Python commands with `.venv-py311\Scripts\python.exe` (for example `.venv-py311\Scripts\python.exe -m pytest -q -p no:cacheprovider`). `tests/conftest.py` isolates `TCA_DB_PATH` to a temporary SQLite database during test runs.

---

## 3. Packaging, Setup Script & Docker/Compose Checks

```bash
# Setup script dry-run checks (no environment mutation)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_windows.ps1 -Profile cpu -DryRun
bash -n scripts/setup_linux.sh && bash scripts/setup_linux.sh --profile cpu --dry-run

# Docker Compose schema & profile validation
TCA_API_TOKEN=ci-validation-token-0123456789abcdef docker compose -f docker-compose.yml config --quiet
TCA_API_TOKEN=ci-validation-token-0123456789abcdef docker compose -f docker-compose.yml --profile gpu-worker config --quiet

# Build & run CPU Web Studio container
TCA_API_TOKEN=<32+_byte_secret> docker compose up --build traffic-analysis

# Build & run CUDA GPU remote inference worker container
TCA_API_TOKEN=<32+_byte_secret> docker compose --profile gpu-worker up --build
```

Targeted packaging & CI invariant tests:
```bash
pytest -q -p no:cacheprovider tests/test_packaging_and_scripts.py tests/test_ci_workflow.py tests/test_container_context.py
```

---

## 4. Multi-Tier Compute, ONNX/INT8 & Remote GPU Verification

```bash
# Export ONNX FP32 / QDQ INT8 risk & detector artifacts with parity sidecars
python scripts/export_artifacts.py --risk-model models/risk/mlp_gpu.pt --detector-weights models/detector/yolo26n.pt --quantize-int8

# CPU runtime benchmark (latency p50/p95/p99, FPS, peak RSS -> outputs/benchmarks/runtime_cpu_vs_onnx.json)
python scripts/benchmark_runtime.py --frames 20 --imgsz 640

# Native / Polars / fast_ops profiling & before-vs-after benchmark (see docs/NATIVE_ACCELERATION_BENCHMARKS.md)
python scripts/profile_hotpaths.py --real-csv data/processed/trajectories/after_intervention_s1.csv
python scripts/benchmark_native.py --n-vec 50000 --repeats 3

# Remote GPU server & thin-client probe
TCA_API_TOKEN=<32+_byte_secret> python scripts/remote_gpu_server.py --host 127.0.0.1 --port 8100
TCA_API_TOKEN=<32+_byte_secret> python scripts/remote_infer_client.py --url http://127.0.0.1:8100 --capabilities-only
```

---

## 5. Dataset Ingestion, Training, Evaluation & Ablations

### Canonical SUMO + Hybrid Real Pipeline
```bash
python scripts/build_scenarios.py
python scripts/build_extra_scenarios.py --with-vru --simulate --end 300
python scripts/run_all_scenarios.py --split train val test --include-extra
python scripts/build_dataset.py --include-extra
python scripts/train_risk.py --label label_ssm --include-extra
python scripts/evaluate.py --include-extra
python scripts/evaluate_benchmark.py
python scripts/export_dashboard_data.py
```

For isolated experiments that must leave protected canonical hashes (`evaluation/results/comprehensive_metrics.json`, `data/manifests/dataset_manifest.json`) untouched, pass explicit `--out-dir` / `--manifest-out` paths:
```bash
python scripts/evaluate.py --include-extra --out-dir artifacts/evaluation
python scripts/compare_models.py --include-extra --fresh --out-dir artifacts/evaluation
python scripts/export_dashboard_data.py --eval-dir artifacts/evaluation --out artifacts/dashboard.json
```

### Multi-Source Corpus (200 GB – 1 TB+ / Colab Pro + 4 TB Drive)
See [`docs/DATASET_ACQUISITION.md`](docs/DATASET_ACQUISITION.md) for dataset download steps (`BDD100K`, `Waymo`, `nuScenes`, `AV2`, `DoTA/DAD/CCD`, `LevelXData`, `INTERACTION`, `NGSIM`, `Songdo`, `KITTI`, `COCO-Traffic`).
```bash
python scripts/ingest_corpus.py --dataset all --profile tier_200gb --source-dir /path/to/raw --out-dir /path/to/corpus --verify-checksums
python scripts/train_detector.py --corpus-manifest /path/to/corpus/corpus_manifest.json --arch auto --epochs 40 --imgsz 960
python scripts/train_risk.py --corpus-manifest /path/to/corpus/corpus_manifest.json --model-type temporal_gru --out artifacts/models/temporal_risk.pt
python scripts/evaluate.py --out-dir artifacts/evaluation --dashcam-events /path/to/corpus/dashcam_events.parquet
python scripts/run_ablations.py --corpus-manifest /path/to/corpus/corpus_manifest.json --out-dir artifacts/evaluation
```

---

## 6. Web Studio API & Live Dashcam Verification

Start the hardened server (`127.0.0.1:8000` default):
```bash
python src/traffic_conflict/server/api_server.py 8000
```
- **Endpoints:** `/livez`, `/readyz`, `/health`, `/metrics`, `/api/v1/metrics`, `/api/v1/auth/ws-ticket`, `/ws/v1/live-dashcam`, `/api/v1/remote/config`, `/api/v1/remote/test`, `/api/v1/live/tts`, `/api/v1/cameras/{id}/calibrate-dashcam`, `/api/v1/system/license`.
- **UI Checks (covered by `tests/test_ui_dom.py` & `tests/test_live_hud_and_tts_ui.py`):**
  - All views load with zero console errors, zero third-party HTTP requests (`test_no_third_party_assets.py`), and zero horizontal overflow at `1440px` and `375px`.
  - Live Driver HUD displays the 3-sector directional radar (`Left-Front` | `Front` | `Right-Front`), speed action banner, TTS & sensitivity controls (`Conservative` / `Balanced` / `Alert-Only`), Remote GPU toggle (write-only token), and 3-click dashcam calibration inside a collapsed `<details>` panel.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'cv2'` or GUI Qt plugin errors on headless host | Run `python scripts/use_headless_opencv.py` inside the active venv. |
| `sumo` / `netgenerate` not found on Windows | Activate `.venv-py311` or add `.venv-py311\Scripts` to `PATH`. |
| Non-loopback bind rejected (`TCA_API_TOKEN` error) | Set `TCA_API_TOKEN` to at least 32 random bytes. |
| Remote LAN GPU URL rejected with `403` | Start the local server with `TCA_ALLOW_PRIVATE_REMOTE=1` (or pass `--allow-private` to `remote_infer_client.py`). |
| PowerShell blocks `setup_windows.ps1` or `Activate.ps1` | Use `-ExecutionPolicy Bypass` or `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |
