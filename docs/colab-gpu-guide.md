# Google Colab Pro GPU Guide (Training, Export & Remote Video Studio)

This guide explains how to offload heavy SUMO simulation, LightGBM retraining, YOLO26 FP16 export, and HD/4K video analysis to **Google Colab Pro (T4 / L4 / A100 GPU)** using [`notebooks/colab_gpu_runner.ipynb`](../notebooks/colab_gpu_runner.ipynb) and [`scripts/colab_train_and_serve.py`](../scripts/colab_train_and_serve.py).

---

## 1. What Google One / Colab Pro Provides vs. Local Boundaries

| Capability | Provided by Colab Pro | Local Windows Laptop |
| :--- | :--- | :--- |
| **Cloud NVIDIA GPU** | T4 (16 GB), L4 (24 GB), or A100 (40/80 GB) VRAM for FP16 YOLO26 + BoT-SORT / ByteTrack at high throughput | CPU-only unless local CUDA GPU is installed |
| **Cloud Extras (`lightgbm`, `onnxruntime-gpu`, `transformers`)** | Installed inside the Linux Colab VM (`--install-extras`) without touching your local Windows `.venv` | Stays clean; local `.venv` only keeps core dependencies |
| **Google Drive Persistence** | `/content/drive/MyDrive/traffic_conflict_ai` preserves `models/risk/`, `models/detector/`, `outputs/`, and `evaluation/results/` across VM disconnects | Sync back only the portable artifacts you need (`gbm.joblib`, `.onnx`, audit zips) |
| **Silent Remote Control** | **Not possible from local IDE.** Google Colab requires interactive browser OAuth and runtime allocation in your Google account. | You open `notebooks/colab_gpu_runner.ipynb` in Colab once with a GPU runtime selected and run the cells. |

> [!NOTE]
> A local IDE cannot silently log into your Google account or start Colab runtimes in the background. Open [`notebooks/colab_gpu_runner.ipynb`](../notebooks/colab_gpu_runner.ipynb) in [Google Colab](https://colab.research.google.com/), choose **Runtime → Change runtime type → T4 / L4 / A100 GPU**, and run the cells interactively.

---

## 2. Workflow A: Retrain on Colab & Bring Weights Back to Windows

Use this path when you want faster multi-topology + mixed-VRU simulation, LightGBM training, optional `inD`/`highD` dataset blending, and portable ONNX detector exports for your local Windows repository.

### Step 1 — Open Notebook & Mount Google Drive (Cells 1–2)
1. Upload [`notebooks/colab_gpu_runner.ipynb`](../notebooks/colab_gpu_runner.ipynb) to Google Colab (or open it from GitHub in Colab).
2. Select **Runtime → Change runtime type → Hardware accelerator: GPU** (T4, L4, or A100).
3. Run **Cell 1** to verify `nvidia-smi` + `torch.cuda.is_available()` and mount `/content/drive`.
4. Run **Cell 2** to clone/unzip the repo, install `requirements.txt`, link Drive persistence (`--drive-dir /content/drive/MyDrive/traffic_conflict_ai`), and install Colab GPU extras (`lightgbm`, `onnxruntime-gpu`, `transformers`, `timm`, `onnx`, `onnxslim`, `eclipse-sumo`).

### Step 2 — Optional Real Trajectory Ingestion (Cell 3)
- To blend real-world trajectories into training and validation, place `inD` or `highD` track CSVs (`*tracks*.csv`) in `/content/drive/MyDrive/traffic_conflict_ai/ind_data/` (or `/content/ind_data/`).
- **Cell 3** detects those CSVs and sets `IND_DIR` automatically so **Cell 4** passes `--ind-dir` to `scripts/build_dataset.py` and `scripts/train_risk.py`.

### Step 3 — Multi-Topology + Mixed-VRU SUMO Simulation & LightGBM Training (Cell 4)
**Cell 4** executes the full retraining pipeline (also available as a single CLI command via `python scripts/colab_train_and_serve.py --retrain --backend auto`):
1. Ensures base 3×3 grid scenarios exist (`scripts/build_scenarios.py` + `scripts/run_all_scenarios.py --split train val test`).
2. Builds and simulates `highway_cutin`, `rural_opposing`, and mixed-VRU `arterial_cross` (`scripts/build_extra_scenarios.py --simulate --with-vru`).
3. Extracts extended pairwise features (`scripts/build_dataset.py --include-extra`).
4. Trains calibrated risk models (`scripts/train_risk.py --label label_ssm --backend auto --include-extra --out models/risk/gbm.joblib`, plus the TTC comparison model `gbm_ttc.joblib`). Because `lightgbm` is installed in Colab, `--backend auto` selects `LightGBM`.
5. Analyses held-out test scenes (`--split test --include-extra --analyse`), runs `scripts/evaluate.py --include-extra`, `scripts/evaluate_benchmark.py`, and exports `frontend/data/dashboard.json`.
6. Saves `gbm.joblib`, `gbm.json`, `gbm_ttc.joblib`, `gbm_ttc.json` to Google Drive and creates `outputs/colab_trained_risk_models.zip`.

### Step 4 — Export YOLO26 ONNX / TensorRT FP16 Weights (Cell 5)
**Cell 5** downloads `yolo26n.pt` and `yolo26s.pt` into `models/detector/` (if absent) and exports:
- **ONNX FP16** (`yolo26n.onnx`, `yolo26s.onnx`) via `scripts/export_detector.py --all --format onnx --imgsz 640 --dynamic --simplify --half` — portable back to Windows CPU/DirectML or Colab `onnxruntime-gpu`.
- **TensorRT Engine FP16** (optional `EXPORT_TENSORRT = True`) via `scripts/export_detector.py --all --format engine --imgsz 640 --half` — maximum throughput on that exact Colab GPU SKU.

> [!IMPORTANT]
> **TensorRT `.engine` files are hardware-specific.** Do not copy `.engine` files compiled on a Colab T4/L4/A100 back to a Windows laptop; bring back `gbm.joblib`, `gbm.json`, and portable `.onnx` files (`outputs/colab_trained_risk_models.zip` + `outputs/colab_exported_detectors.zip`).

### Step 5 — Copy Trained Artifacts to Your Windows Repo
1. Download `colab_trained_risk_models.zip` and `colab_exported_detectors.zip` from Colab (or copy from `MyDrive/traffic_conflict_ai/`).
2. Extract into your local repository:
   - `models/risk/gbm.joblib` & `models/risk/gbm.json`
   - `models/detector/yolo26n.onnx` & `models/detector/yolo26s.onnx`
3. **Important Windows compatibility note:** If `gbm.joblib` was trained with `lightgbm` in Colab, install `lightgbm` inside your local Windows venv once so `MLScorer.load()` can deserialize it:
   ```powershell
   .\.venv\Scripts\pip.exe install lightgbm
   ```
   (Or train with `--backend hist_gbm` in Cell 4 if you want zero extra local dependencies.)
   To use `.onnx` locally on Windows CPU, install `onnxruntime` in `.venv` (`.\.venv\Scripts\pip.exe install onnxruntime`) and enable `prefer_exported: true` in `configs/detection.yaml` or pass `prefer_exported=True` to `track_video()`.

---

## 3. Workflow B: Run Live Web Studio Directly on Colab GPU (HD/4K Video Analysis)

Instead of downloading models to run slowly on a laptop CPU, you can run the interactive **Web Studio** (`src/traffic_conflict/server/api_server.py`) directly on Colab's T4 / L4 / A100 GPU and open it in your browser.

1. Run **Cells 1–2** to mount Drive and wire `--drive-dir /content/drive/MyDrive/traffic_conflict_ai`.
   - If you already trained `gbm.joblib` in an earlier session and saved it on Drive, **Cell 6** restores/symlinks it automatically — you do not need to re-run Cell 4.
2. Run **Cell 6**:
   - Starts `api_server.py` on port `8000` in the background (`yolo26n.pt` / `yolo26s.pt` automatically execute in FP16 on CUDA via `get_device_spec()`).
   - Opens the Web Studio through **Colab's built-in proxy** (`google.colab.output.serve_kernel_port_as_window(8000)` / `proxyPort(8000)`), or optionally an embedded iframe (`EMBED_IFRAME = True`).
   - For **large 1080p/4K MP4 uploads**, set `USE_CLOUDFLARED = True` inside Cell 6 (or pass `--tunnel cloudflared` in CLI) to get a direct `https://*.trycloudflare.com` URL that bypasses Colab iframe upload limits.
3. Upload videos in the browser UI, choose `fast` (`yolo26n+bytetrack`), `balanced` (`yolo26s+botsort`), or `accurate` (`yolo26s+botsort`), and download annotated H.264 MP4s plus Markdown/JSON Safety Audit reports.
4. *(Optional Headless Batch)* Run **Cell 7** to process all clips inside `/content/drive/MyDrive/traffic_conflict_ai/input_videos/` (or `data/raw/videos/`) and download `outputs/colab_audit_bundle.zip`.

---

## 4. `scripts/colab_train_and_serve.py` CLI Reference

| Flag | Purpose |
| :--- | :--- |
| `--check` | Read-only check of CUDA/GPU (`nvidia-smi` + PyTorch), packages, Drive links, and model artifacts |
| `--install-extras` | Installs `lightgbm`, `onnxruntime-gpu`, `transformers`, `timm`, `onnx`, `onnxslim`, `eclipse-sumo` (blocked on Windows unless `--allow-windows`) |
| `--drive-dir <path>` | Symlinks `models/risk`, `models/detector`, `outputs`, `evaluation/results` to Google Drive |
| `--retrain` | Simulates base grid + multi-topology mixed-VRU scenarios, builds dataset, trains LightGBM/auto, evaluates, and exports dashboard JSON |
| `--backend {auto,lightgbm,hist_gbm,gbm}` | Estimator backend passed to `scripts/train_risk.py` (default: `auto`) |
| `--ind-dir <path>` | Optional directory of `inD`/`highD` CSVs to include during `--retrain` |
| `--export-detector` | Downloads `yolo26n.pt` / `yolo26s.pt` if missing and exports FP16 ONNX / TensorRT via `scripts/export_detector.py` |
| `--export-format {onnx,engine,both,openvino}` | Target detector format for `--export-detector` (default: `both`) |
| `--batch-dir <dir>` | Headless batch analysis over a folder of videos (`--mode {fast,balanced,accurate}`, `--calib`, `--zip-out`) |
| `--serve` | Launches `src/traffic_conflict/server/api_server.py` on `--port` (default: `8000`) |
| `--tunnel {colab,cloudflared,none}` | Exposes `--serve` via Colab proxy hint, `cloudflared` quick tunnel, or local port only |

Local read-only check on Windows:
```powershell
.\.venv\Scripts\python.exe scripts/colab_train_and_serve.py --check
```

---

## Command-line flags not covered above

`python scripts/colab_train_and_serve.py --help` is the authoritative list.

| Flag | Purpose |
| :--- | :--- |
| `--with-tensorrt` | Also install TensorRT with `--install-extras` |
| `--force-sim`, `--real-benchmark` | Regenerate base SUMO runs; include the benchmark suite features in `--retrain` |
| `--train-detector` | Fine-tune a traffic detector into `models/detector/traffic_sota.pt` |
| `--detector-dataset`, `--detector-arch`, `--detector-epochs`, `--detector-imgsz`, `--detector-fraction` | Settings for `--train-detector` |
| `--imgsz` | Input size for `--export-detector` |
| `--mode sota` | Additional profile accepted by `--batch-dir` |
| `--job-manifest` | JSON job file produced by `/api/v1/compute/colab-bundle` |
