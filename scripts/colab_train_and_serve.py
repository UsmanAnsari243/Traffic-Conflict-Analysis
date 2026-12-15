"""Google Colab / Cloud GPU orchestration CLI for Traffic Conflict Analysis.

Supports read-only hardware/path diagnostics (--check), optional GPU/cloud
dependency installation (--install-extras), Google Drive persistence symlinks
(--drive-dir), multi-topology + mixed-VRU SUMO simulation and LightGBM
retraining (--retrain), YOLO26 ONNX/TensorRT FP16 export (--export-detector),
headless batch video analysis (--batch-dir), and launching the interactive Web
Studio on Colab GPU (--serve --tunnel {colab,cloudflared,none}).

Examples:
  python scripts/colab_train_and_serve.py --check
  python scripts/colab_train_and_serve.py --install-extras --drive-dir /content/drive/MyDrive/traffic_conflict_ai
  python scripts/colab_train_and_serve.py --retrain --backend auto --export-detector
  python scripts/colab_train_and_serve.py --serve --port 8000 --tunnel cloudflared
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_conflict.compute.colab_gpu import (
    configure_torch_precision,
    detect_runtime_accelerator,
    resolve_artifact_dir,
)
from traffic_conflict.utils.config import ROOT as CONFIG_ROOT
from traffic_conflict.utils.config import default_path


def _cfg_dir(key: str, fallback: str) -> Path:
    if ROOT == CONFIG_ROOT:
        resolved = default_path(key, fallback)
        if resolved is not None:
            return resolved
    return ROOT / fallback

PERSISTENT_SUBDIRS = (
    "models/risk",
    "models/detector",
    "outputs",
    "evaluation/results",
)

EXTRA_PACKAGES_COMMON = [
    "lightgbm>=4.3",
    "transformers>=4.44",
    "timm>=1.0",
    "onnx>=1.16",
    "onnxslim>=0.1.34",
    "eclipse-sumo>=1.20",
]

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def is_colab() -> bool:
    """Return True when executing inside a Google Colab runtime."""
    if importlib.util.find_spec("google.colab") is not None:
        return True
    return any(k in os.environ for k in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION"))


def _nvidia_smi_summary() -> list[dict[str, str]]:
    """Query nvidia-smi without failing on CPU-only machines."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        res = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0:
            return []
        gpus: list[dict[str, str]] = []
        for line in res.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if parts and parts[0]:
                gpus.append({
                    "name": parts[0],
                    "memory_total": parts[1] if len(parts) > 1 else "unknown",
                    "driver_version": parts[2] if len(parts) > 2 else "unknown",
                })
        return gpus
    except (OSError, subprocess.SubprocessError):
        return []


def gpu_info() -> dict[str, Any]:
    """Inspect PyTorch CUDA availability and nvidia-smi device details."""
    info: dict[str, Any] = {
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "device_count": 0,
        "devices": [],
        "nvidia_smi": _nvidia_smi_summary(),
    }
    if info["torch_installed"]:
        import torch

        info["torch_version"] = str(torch.__version__)
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            cnt = int(torch.cuda.device_count())
            info["device_count"] = cnt
            for idx in range(cnt):
                props = torch.cuda.get_device_properties(idx)
                info["devices"].append({
                    "index": idx,
                    "name": str(torch.cuda.get_device_name(idx)),
                    "vram_gb": round(props.total_memory / 1e9, 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                })
    return info


def package_status() -> dict[str, Any]:
    """Check core and optional GPU/cloud acceleration modules (read-only)."""
    modules = (
        "numpy",
        "pandas",
        "ultralytics",
        "lap",
        "av",
        "shap",
        "sklearn",
        "sumo",
        "lightgbm",
        "onnxruntime",
        "onnx",
        "onnxslim",
        "tensorrt",
        "transformers",
        "timm",
    )
    found = {m: importlib.util.find_spec(m) is not None for m in modules}
    ort_providers: list[str] = []
    if found["onnxruntime"]:
        try:
            import onnxruntime as ort

            ort_providers = list(ort.get_available_providers())
        except (ImportError, RuntimeError, AttributeError, OSError):
            ort_providers = []
    depth_ready = False
    if found["transformers"]:
        try:
            from traffic_conflict.trajectory.calibration import (
                monocular_depth_available,
            )

            depth_ready = bool(monocular_depth_available())
        except (ImportError, RuntimeError, AttributeError, OSError):
            depth_ready = False

    sumo_home = None
    if found["sumo"]:
        try:
            import sumo

            sumo_home = str(getattr(sumo, "SUMO_HOME", ""))
        except (ImportError, RuntimeError, AttributeError, OSError):
            sumo_home = None

    return {
        "modules": found,
        "onnxruntime_providers": ort_providers,
        "onnxruntime_cuda": "CUDAExecutionProvider" in ort_providers,
        "depth_anything_ready": depth_ready,
        "sumo_home": sumo_home,
    }


def artifact_status(drive_dir: str | None = None) -> dict[str, Any]:
    """Inspect trained models, detector weights/exports, and dashboard data."""
    det_dir = _cfg_dir("models_detector", "models/detector")
    risk_dir = _cfg_dir("models_risk", "models/risk")
    gbm_path = risk_dir / "gbm.joblib"
    mlp_path = risk_dir / "mlp_gpu.pt"
    alt_mlp_path = risk_dir / "risk_mlp.pt"
    pt_path = mlp_path if mlp_path.is_file() else (alt_mlp_path if alt_mlp_path.is_file() else mlp_path)
    meta_path = risk_dir / "gbm.json"
    meta: dict[str, Any] | None = None
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = None

    det_files = sorted(
        p.name for p in det_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".pt", ".onnx", ".engine"}
    ) if det_dir.is_dir() else []

    drive_info: dict[str, Any] | None = None
    if drive_dir:
        dp = Path(drive_dir)
        drive_info = {
            "path": str(dp),
            "exists": dp.exists(),
            "parent_mounted": dp.parent.exists(),
            "symlinks": {
                rel: ((ROOT / rel).is_symlink(), str((ROOT / rel).resolve()) if (ROOT / rel).exists() else None)
                for rel in PERSISTENT_SUBDIRS
            },
        }

    art_env = os.environ.get("ARTIFACT_DIR", "./artifacts")
    acc = detect_runtime_accelerator()
    return {
        "artifact_dir": art_env,
        "artifact_dir_resolved": str(Path(art_env).expanduser()),
        "runtime_accelerator": acc,
        "gpu_profile": acc["gpu_profile"],
        "risk_model_exists": gbm_path.is_file(),
        "pt_risk_model_exists": pt_path.is_file(),
        "pt_risk_model_path": str(pt_path),
        "risk_model_meta": {
            "backend": meta.get("backend"),
            "label": meta.get("label"),
            "train_rows": meta.get("train_rows"),
            "val_f1": round(float(meta["val_f1"]), 3) if isinstance(meta.get("val_f1"), (int, float)) else None,
        } if meta else None,
        "detector_files": det_files,
        "dashboard_json_exists": _cfg_dir("dashboard_json", "frontend/data/dashboard.json").is_file(),
        "drive": drive_info,
    }


def run_check(drive_dir: str | None = None) -> int:
    """Print read-only hardware, package, and artifact status and return 0."""
    g = gpu_info()
    p = package_status()
    a = artifact_status(drive_dir)
    prof = a["gpu_profile"]
    acc = a["runtime_accelerator"]

    print("=== Traffic Conflict Analysis — Colab / GPU Environment Check ===")
    print(f"Repo Root     : {ROOT}")
    print(f"ARTIFACT_DIR  : {a['artifact_dir']} ({a['artifact_dir_resolved']})")
    print(f"OS / Python   : {platform.system()} {platform.release()} | Python {sys.version.split()[0]}")
    print(f"Google Colab  : {'yes' if is_colab() else 'no'}")
    print(f"PyTorch       : {g['torch_version'] or 'not installed'} (CUDA build: {g['cuda_version'] or 'none'})")
    print(f"CUDA Active   : {g['cuda_available']} ({g['device_count']} device(s))")
    print(
        f"Accelerator   : {acc['accelerator']} | ORT={acc['onnxruntime'].get('preferred_provider')} | "
        f"MPS={acc['mps_available']}"
    )
    print(
        f"GPU Profile   : tier={prof['tier']}  device={prof['device']}  precision={prof['precision']}  "
        f"tf32={prof['tf32_enabled']}  grad_scaler={prof['use_grad_scaler']}  "
        f"batch={prof['recommended_batch_size']}  grad_accum={prof['grad_accum_steps']}"
    )
    for dev in g["devices"]:
        print(f"  - GPU[{dev['index']}]: {dev['name']} ({dev['vram_gb']} GB VRAM, SM {dev['compute_capability']})")
    if not g["devices"] and g["nvidia_smi"]:
        for idx, smi in enumerate(g["nvidia_smi"]):
            print(f"  - nvidia-smi[{idx}]: {smi['name']} ({smi['memory_total']}, driver {smi['driver_version']})")
    if not g["devices"] and not g["nvidia_smi"]:
        print("  - No NVIDIA GPU detected (local CPU / non-GPU runtime).")

    mods = p["modules"]
    print("\n--- Runtime & Optional GPU Accelerators ---")
    print(f"Core CV/Sim   : ultralytics={mods['ultralytics']}  lap={mods['lap']}  av={mods['av']}  shap={mods['shap']}  sumo={mods['sumo']}")
    if p["sumo_home"]:
        print(f"SUMO_HOME     : {p['sumo_home']}")
    print(
        f"Cloud Extras  : lightgbm={mods['lightgbm']}  onnxruntime={mods['onnxruntime']} "
        f"(CUDA EP={p['onnxruntime_cuda']})  tensorrt={mods['tensorrt']}"
    )
    print(
        f"Depth / ONNX  : transformers={mods['transformers']} (DepthAnythingV2={p['depth_anything_ready']})  "
        f"timm={mods['timm']}  onnx={mods['onnx']}  onnxslim={mods['onnxslim']}"
    )

    print("\n--- Local Project Artifacts ---")
    print(f"Risk Model    : {'present' if a['risk_model_exists'] else 'missing'} (models/risk/gbm.joblib)")
    print(f"PyTorch Risk  : {'present' if a['pt_risk_model_exists'] else 'missing'} ({a['pt_risk_model_path']})")
    if a["risk_model_meta"]:
        m = a["risk_model_meta"]
        print(f"  - Metadata  : backend={m['backend']}, label={m['label']}, rows={m['train_rows']}, val_f1={m['val_f1']}")
    print(f"Detectors     : {', '.join(a['detector_files']) if a['detector_files'] else 'none cached in models/detector/'}")
    print(f"Dashboard JSON: {'present' if a['dashboard_json_exists'] else 'missing'} (frontend/data/dashboard.json)")

    if a["drive"]:
        d = a["drive"]
        print(f"\n--- Drive Persistence ({d['path']}) ---")
        print(f"Exists/Mounted: exists={d['exists']}  parent_mounted={d['parent_mounted']}")
        for rel, (is_link, target) in d["symlinks"].items():
            print(f"  - {rel:<20}: symlink={is_link} -> {target}")

    return 0


def _run_cmd(cmd: list[str | Path], what: str, check: bool = True) -> int:
    cmd_s = [str(c) for c in cmd]
    print(f"$ {' '.join(cmd_s)}", flush=True)
    res = subprocess.run(cmd_s, check=False, cwd=ROOT)
    if res.returncode != 0 and check:
        raise SystemExit(f"[FAILED] {what} exited with code {res.returncode}")
    return res.returncode


def _seed_missing_files(src_dir: Path, dst_dir: Path) -> None:
    """Copy non-existent files from src_dir to dst_dir without overwriting Drive state."""
    if not src_dir.is_dir():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        target = dst_dir / item.name
        if item.is_dir():
            _seed_missing_files(item, target)
        elif item.is_file() and not target.exists():
            shutil.copy2(item, target)


def setup_drive_persistence(drive_dir: str | Path) -> Path:
    """Link models/, outputs/, and evaluation/results/ into Google Drive for disconnect safety."""
    drive_root = Path(drive_dir)
    if str(drive_root).startswith("/content/drive") and not Path("/content/drive/MyDrive").exists():
        raise SystemExit(
            "Google Drive does not appear mounted at /content/drive/MyDrive. "
            "Mount it in Colab first via:\n"
            "  from google.colab import drive; drive.mount('/content/drive')"
        )
    drive_root.mkdir(parents=True, exist_ok=True)

    for rel in PERSISTENT_SUBDIRS:
        local_dir = ROOT / rel
        target_dir = drive_root / rel
        target_dir.mkdir(parents=True, exist_ok=True)

        if local_dir.is_symlink():
            if local_dir.resolve() == target_dir.resolve():
                continue
            local_dir.unlink()
        elif local_dir.exists():
            _seed_missing_files(local_dir, target_dir)
            shutil.rmtree(local_dir)

        local_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            local_dir.symlink_to(target_dir, target_is_directory=True)
            print(f"[Drive] Linked {rel} -> {target_dir}")
        except OSError as exc:
            # Windows without Developer Mode can disallow symlinks; recreate directory from Drive seed.
            local_dir.mkdir(parents=True, exist_ok=True)
            _seed_missing_files(target_dir, local_dir)
            print(f"[Drive] Symlink unavailable ({exc}); seeded {rel} from {target_dir} instead.")

    return drive_root


def sync_to_drive(drive_dir: str | Path) -> None:
    """Fallback copy of outputs/models/results into Drive when symlinks are not active."""
    drive_root = Path(drive_dir)
    drive_root.mkdir(parents=True, exist_ok=True)
    for rel in PERSISTENT_SUBDIRS:
        local_dir = ROOT / rel
        target_dir = drive_root / rel
        if local_dir.is_symlink() or not local_dir.exists():
            continue
        shutil.copytree(local_dir, target_dir, dirs_exist_ok=True)
        print(f"[Drive] Synced {rel} -> {target_dir}")


def install_extras(allow_windows: bool = False, with_tensorrt: bool = False) -> None:
    """Install optional GPU/cloud accelerators cleanly without modifying local Windows by default."""
    if sys.platform == "win32" and not allow_windows:
        raise SystemExit(
            "Refusing --install-extras on local Windows to avoid polluting your local .venv "
            "(onnxruntime-gpu/TensorRT target Colab Linux GPUs). Pass --allow-windows to override."
        )

    py = sys.executable
    reqs = ROOT / "requirements.txt"
    core_missing = [
        m for m in ("ultralytics", "lap", "av", "shap", "sumo", "yaml", "cv2")
        if importlib.util.find_spec(m) is None
    ]
    if reqs.is_file() and core_missing:
        print(f"[Setup] Installing core requirements (missing: {', '.join(core_missing)})...")
        _run_cmd([py, "-m", "pip", "install", "-q", "-r", str(reqs)], "pip install requirements.txt")

    has_gpu = bool(_nvidia_smi_summary()) or (
        importlib.util.find_spec("torch") is not None and gpu_info()["cuda_available"]
    )
    ort_pkg = "onnxruntime-gpu>=1.19" if (has_gpu and sys.platform.startswith("linux")) else "onnxruntime>=1.19"

    # Avoid CPU/GPU onnxruntime package conflicts on Linux GPU instances.
    if ort_pkg.startswith("onnxruntime-gpu") and importlib.util.find_spec("onnxruntime") is not None:
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" not in ort.get_available_providers():
                _run_cmd([py, "-m", "pip", "uninstall", "-y", "onnxruntime"], "remove CPU onnxruntime", check=False)
        except (ImportError, RuntimeError, OSError):
            print("[Setup] Could not inspect existing onnxruntime providers; proceeding with install.")

    pkgs = [*EXTRA_PACKAGES_COMMON, ort_pkg]
    if with_tensorrt:
        pkgs.append("tensorrt>=10.0")

    print(f"[Setup] Installing Colab GPU / cloud extras: {', '.join(pkgs)}")
    _run_cmd([py, "-m", "pip", "install", "-q", "--upgrade", *pkgs], "pip install extras")
    importlib.invalidate_caches()


def ensure_detector_weights(
    names: tuple[str, ...] = ("yolo26n.pt", "yolo26s.pt"),
    *,
    allow_download: bool = False,
) -> list[Path]:
    """Return local YOLO26 detector weight paths, downloading only when allow_download=True."""
    det_dir = ROOT / "models" / "detector"
    paths: list[Path] = []
    missing: list[Path] = []
    for name in names:
        dest = det_dir / name
        if dest.is_file():
            paths.append(dest)
        else:
            missing.append(dest)

    if missing and not allow_download:
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing detector weight(s): {missing_str}. "
            "Automatic downloads are disabled; pass --download-weights to explicitly approve downloading."
        )

    if missing:
        from ultralytics import YOLO

        det_dir.mkdir(parents=True, exist_ok=True)
        for dest in missing:
            print(f"[Weights] Downloading {dest.name} into {dest}...")
            cwd_before = Path.cwd()
            try:
                os.chdir(det_dir)
                YOLO(dest.name)
            finally:
                os.chdir(cwd_before)
            if dest.is_file():
                paths.append(dest)
            else:
                raise FileNotFoundError(f"Failed to download {dest.name} into {det_dir}")
    return paths


def deploy_pt_risk_model(
    source_pt: str | Path | None = None,
    *,
    activate: bool = True,
    target_pt: str | Path | None = None,
) -> Path:
    """Copy a trained .pt risk model + .json sidecar to models/risk/mlp_gpu.pt and register/activate it."""
    from traffic_conflict.models import registry

    risk_dir = _cfg_dir("models_risk", "models/risk")
    dst_pt = Path(target_pt) if target_pt is not None else (risk_dir / "mlp_gpu.pt")
    dst_pt.parent.mkdir(parents=True, exist_ok=True)

    candidates: list[Path] = []
    if source_pt is not None:
        candidates.append(Path(source_pt))
    art_env = os.environ.get("ARTIFACT_DIR", "").strip()
    if art_env:
        art_models = Path(art_env).expanduser() / "models"
        candidates.extend([art_models / "mlp_gpu.pt", art_models / "risk_mlp.pt"])
    candidates.extend([risk_dir / "mlp_gpu.pt", risk_dir / "risk_mlp.pt"])

    src_pt = next((p for p in candidates if p.is_file()), None)
    if src_pt is None:
        searched = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(f"No trained PyTorch .pt risk model found to deploy (checked: {searched})")

    if src_pt.resolve() != dst_pt.resolve():
        shutil.copy2(src_pt, dst_pt)

    if art_env:
        art_mlp = Path(art_env).expanduser() / "models" / "mlp_gpu.pt"
        art_mlp.parent.mkdir(parents=True, exist_ok=True)
        if dst_pt.resolve() != art_mlp.resolve():
            shutil.copy2(dst_pt, art_mlp)

    sha = hashlib.sha256(dst_pt.read_bytes()).hexdigest()
    src_meta = src_pt.with_suffix(".json")
    meta: dict[str, Any] = {}
    if src_meta.is_file():
        try:
            meta = json.loads(src_meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
    meta["artifact_sha256"] = sha
    meta.setdefault("backend", "pytorch_mlp")
    meta.setdefault("license", "AGPL-3.0")
    dst_meta = dst_pt.with_suffix(".json")
    dst_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if art_env:
        art_meta = Path(art_env).expanduser() / "models" / "mlp_gpu.json"
        if dst_meta.resolve() != art_meta.resolve():
            art_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if dst_pt.resolve().is_relative_to(registry.MODELS_ROOT):
        reg = registry.register_model(
            dst_pt,
            model_type="risk",
            provenance=str(meta.get("data_provenance") or "local"),
            metrics=meta.get("metrics") if isinstance(meta.get("metrics"), dict) else None,
            activate=activate,
            run_smoke=True,
            expected_sha256=sha,
        )
        print(f"[Deploy .pt] Registered {dst_pt} (model_id={reg['model_id']}, active={reg['is_active']})")
    else:
        print(f"[Deploy .pt] Deployed {dst_pt} (outside registry MODELS_ROOT; skipped SQLite registration)")
    return dst_pt


def retrain_pipeline(
    backend: str = "auto",
    ind_dir: str | None = None,
    ngsim_dir: str | None = None,
    zenodo_dir: str | None = None,
    real_benchmark: bool = False,
    force_sim: bool = False,
    with_vru: bool = True,
    holdout_topology: str | None = None,
    zone_mode: str = "polygon",
    deploy_pt: bool = False,
) -> None:
    """Run base grid + multi-topology mixed-VRU SUMO simulation, dataset build, risk training, and eval."""
    py = sys.executable
    art_env = os.environ.get("ARTIFACT_DIR", "").strip()
    art_dir = resolve_artifact_dir() if (art_env or holdout_topology) else None
    is_pt_backend = str(backend).strip().lower() in ("pytorch_mlp", "pytorch", "torch", "torch_mlp", "mlp")
    risk_dir = _cfg_dir("models_risk", "models/risk")

    grid_net = ROOT / "simulation" / "sumo" / "networks" / "grid.net.xml"
    if force_sim or not grid_net.is_file():
        _run_cmd([py, "scripts/build_scenarios.py"], "build base SUMO scenarios")

    sim_cmd: list[str | Path] = [py, "scripts/run_all_scenarios.py", "--split", "train", "val", "test"]
    if force_sim:
        sim_cmd.append("--force")
    _run_cmd(sim_cmd, "simulate base grid scenarios")

    extra_cmd: list[str | Path] = [
        py,
        "scripts/build_extra_scenarios.py",
        "--simulate",
        "--with-vru" if with_vru else "--no-with-vru",
    ]
    _run_cmd(extra_cmd, "build and simulate multi-topology mixed-VRU scenarios")

    ds_cmd: list[str | Path] = [py, "scripts/build_dataset.py", "--include-extra", "--zone-mode", str(zone_mode)]
    if force_sim:
        ds_cmd.append("--force")
    if ind_dir:
        ds_cmd.extend(["--ind-dir", ind_dir])
    if real_benchmark:
        ds_cmd.append("--real-benchmark")
    _run_cmd(ds_cmd, "build feature dataset")

    if is_pt_backend:
        if holdout_topology:
            assert art_dir is not None
            out_primary = str(art_dir / "models" / f"mlp_holdout_{holdout_topology}.pt")
            out_ttc = str(art_dir / "models" / f"mlp_ttc_holdout_{holdout_topology}.pt")
        elif art_dir is not None:
            out_primary = str(art_dir / "models" / "mlp_gpu.pt")
            out_ttc = str(art_dir / "models" / "mlp_ttc_gpu.pt")
        else:
            out_primary = str(risk_dir / "mlp_gpu.pt")
            out_ttc = str(risk_dir / "mlp_ttc_gpu.pt")
    elif holdout_topology:
        assert art_dir is not None
        out_primary = str(art_dir / "models" / f"gbm_holdout_{holdout_topology}.joblib")
        out_ttc = str(art_dir / "models" / f"gbm_ttc_holdout_{holdout_topology}.joblib")
    elif art_dir is not None:
        out_primary = str(art_dir / "models" / "gbm.joblib")
        out_ttc = str(art_dir / "models" / "gbm_ttc.joblib")
    else:
        out_primary = "models/risk/gbm.joblib"
        out_ttc = "models/risk/gbm_ttc.joblib"

    train_primary: list[str | Path] = [
        py,
        "scripts/train_risk.py",
        "--label",
        "label_ssm",
        "--backend",
        backend,
        "--include-extra",
        "--out",
        out_primary,
    ]
    if holdout_topology:
        train_primary.extend(["--holdout-topology", str(holdout_topology)])
    if ind_dir:
        train_primary.extend(["--ind-dir", ind_dir])
    if ngsim_dir:
        train_primary.extend(["--ngsim-dir", ngsim_dir])
    if zenodo_dir:
        train_primary.extend(["--zenodo-dir", zenodo_dir])
    if real_benchmark:
        train_primary.append("--real-benchmark")
    _run_cmd(train_primary, "train primary risk model (SUMO label)")

    train_ttc: list[str | Path] = [
        py,
        "scripts/train_risk.py",
        "--label",
        "label",
        "--backend",
        backend,
        "--include-extra",
        "--out",
        out_ttc,
    ]
    if holdout_topology:
        train_ttc.extend(["--holdout-topology", str(holdout_topology)])
    if ind_dir:
        train_ttc.extend(["--ind-dir", ind_dir])
    if ngsim_dir:
        train_ttc.extend(["--ngsim-dir", ngsim_dir])
    if zenodo_dir:
        train_ttc.extend(["--zenodo-dir", zenodo_dir])
    if real_benchmark:
        train_ttc.append("--real-benchmark")
    _run_cmd(train_ttc, "train comparison TTC risk model", check=False)

    if deploy_pt and is_pt_backend and not holdout_topology and Path(out_primary).is_file():
        deploy_pt_risk_model(out_primary, activate=True)

    eval_cmd: list[str | Path] = [py, "scripts/evaluate.py", "--include-extra"]
    if art_dir is not None:
        eval_cmd.extend(["--out-dir", str(art_dir / "evaluation")])
        primary_path = Path(out_primary)
        if primary_path.is_file():
            primary_sha = hashlib.sha256(primary_path.read_bytes()).hexdigest()
            eval_cmd.extend(["--model", str(primary_path), "--model-sha256", primary_sha])
            ttc_path = Path(out_ttc)
            if ttc_path.is_file():
                ttc_sha = hashlib.sha256(ttc_path.read_bytes()).hexdigest()
                eval_cmd.extend(["--ttc-model", str(ttc_path), "--ttc-model-sha256", ttc_sha])
    _run_cmd(eval_cmd, "evaluate risk models", check=False)
    _run_cmd([py, "scripts/evaluate_benchmark.py"], "evaluate synthetic verification suite", check=False)
    _run_cmd([py, "scripts/export_dashboard_data.py"], "export frontend dashboard JSON")


def train_gpu_risk_pipeline(
    *,
    label_col: str = "label_ssm",
    epochs: int = 10,
    resume: bool = True,
    holdout_topology: str | None = None,
    include_extra: bool = True,
    seed: int = 42,
    deploy_pt: bool = False,
) -> dict[str, Any]:
    """Train the PyTorch TabularRiskMLP model with GPU precision adaptation and resumable checkpoints."""
    from traffic_conflict.risk.dataset import FEATURE_DIR, load_features
    from traffic_conflict.risk.gpu_trainer import train_gpu_risk_model
    from traffic_conflict.risk.manifest import topology_holdout_split
    from traffic_conflict.utils.config import cfg, extra_train_scenes, scenes_for

    acc = detect_runtime_accelerator()
    torch_cfg = configure_torch_precision(acc["gpu_profile"])
    print(
        f"[GPU Risk] Accelerator={acc['accelerator']} device={torch_cfg['device']} "
        f"precision={torch_cfg['precision']} ort={acc['onnxruntime'].get('preferred_provider')}"
    )

    art_dir = resolve_artifact_dir()
    train_scenes = list(scenes_for("train"))
    val_scenes = list(scenes_for("val"))
    test_scenes = list(scenes_for("test"))

    if include_extra:
        s_cfg = cfg("splits")
        extra_sc = s_cfg.get("extra_train_scenarios") or []
        extra_va_seeds = s_cfg.get("extra_val_seeds") or []
        extra_te_seeds = s_cfg.get("extra_test_seeds") or []
        extra_tr = [s for s in extra_train_scenes() if (FEATURE_DIR / f"{s}.parquet").exists()]
        extra_va = [f"{sc}_s{sd}" for sc in extra_sc for sd in extra_va_seeds if (FEATURE_DIR / f"{sc}_s{sd}.parquet").exists()]
        extra_te = [f"{sc}_s{sd}" for sc in extra_sc for sd in extra_te_seeds if (FEATURE_DIR / f"{sc}_s{sd}.parquet").exists()]
    else:
        extra_tr, extra_va, extra_te = [], [], []

    if holdout_topology:
        train_scenes, val_scenes, _ = topology_holdout_split(
            train_scenes + extra_tr,
            val_scenes + extra_va,
            test_scenes + extra_te,
            holdout_topology,
        )
    else:
        train_scenes = train_scenes + extra_tr
        val_scenes = val_scenes + extra_va

    train_df = load_features(train_scenes)
    val_df = load_features(val_scenes)
    result = train_gpu_risk_model(
        train_df,
        val_df,
        label_col=label_col,
        artifact_dir=art_dir,
        epochs=epochs,
        resume=resume,
        seed=seed,
    )
    print(f"[GPU Risk] Metrics: {result['metrics']} -> {result['metrics_path']}")
    if deploy_pt and not holdout_topology:
        deployed = deploy_pt_risk_model(result["model_path"], activate=True)
        result["deployed_path"] = deployed
    return result


def train_traffic_detector(
    dataset: str = "all",
    arch: str = "auto",
    epochs: int = 35,
    imgsz: int = 960,
    fraction: float = 1.0,
    *,
    offline: bool = False,
    resume: bool = False,
) -> Path:
    """Fine-tune YOLO26 on real road datasets (KITTI + VisDrone + COCO-traffic) -> models/detector/traffic_sota.pt."""
    py = sys.executable
    out_pt = ROOT / "models" / "detector" / "traffic_sota.pt"
    cmd: list[str | Path] = [
        py,
        "scripts/train_detector.py",
        "--dataset",
        str(dataset),
        "--arch",
        str(arch),
        "--epochs",
        str(epochs),
        "--imgsz",
        str(imgsz),
        "--fraction",
        str(fraction),
        "--out",
        str(out_pt),
    ]
    if offline:
        cmd.append("--offline")
    else:
        cmd.append("--allow-download")
    if resume:
        cmd.append("--resume")
    _run_cmd(cmd, f"fine-tune traffic YOLO detector ({dataset}, {arch}, {epochs} epochs)")
    return out_pt


def export_detectors(
    fmt: str = "both",
    imgsz: int = 640,
    half: bool = True,
    *,
    download_weights: bool = False,
) -> list[Path]:
    """Export traffic_sota.pt and yolo26n/s/m/l weights to ONNX and/or TensorRT FP16 via scripts/export_detector.py."""
    ensure_detector_weights(("yolo26n.pt", "yolo26s.pt"), allow_download=download_weights)
    py = sys.executable
    cuda_ok = gpu_info()["cuda_available"]
    use_half = bool(half and cuda_ok)
    exported: list[Path] = []
    det_dir = ROOT / "models" / "detector"

    if fmt in ("onnx", "both"):
        cmd: list[str | Path] = [
            py,
            "scripts/export_detector.py",
            "--all",
            "--format",
            "onnx",
            "--imgsz",
            str(imgsz),
            "--dynamic",
            "--simplify",
        ]
        if use_half:
            cmd.append("--half")
        _run_cmd(cmd, "export YOLO26 ONNX weights")
        exported.extend(sorted(list(det_dir.glob("traffic_sota*.onnx")) + list(det_dir.glob("yolo26*.onnx"))))

    if fmt in ("engine", "both"):
        if not cuda_ok:
            msg = "[Export] Skipping TensorRT .engine export because no CUDA GPU is active."
            if fmt == "engine":
                raise SystemExit(msg)
            print(msg)
        elif importlib.util.find_spec("tensorrt") is None and fmt == "both":
            print("[Export] 'tensorrt' package not installed; skipping .engine (ONNX FP16 already exported).")
        else:
            cmd_eng: list[str | Path] = [
                py,
                "scripts/export_detector.py",
                "--all",
                "--format",
                "engine",
                "--imgsz",
                str(imgsz),
            ]
            if use_half:
                cmd_eng.append("--half")
            rc = _run_cmd(cmd_eng, "export YOLO26 TensorRT engine", check=(fmt == "engine"))
            if rc == 0:
                exported.extend(sorted(list(det_dir.glob("traffic_sota*.engine")) + list(det_dir.glob("yolo26*.engine"))))

    if fmt == "openvino":
        cmd_ov: list[str | Path] = [
            py,
            "scripts/export_detector.py",
            "--all",
            "--format",
            "openvino",
            "--imgsz",
            str(imgsz),
        ]
        if half:
            cmd_ov.append("--half")
        _run_cmd(cmd_ov, "export YOLO26 OpenVINO weights")

    return exported


def _wait_port_ready(port: int, timeout_s: float = 30.0) -> bool:
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except (OSError, urllib.error.URLError, ValueError):
            time.sleep(0.5)
    return False


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_api_server_background(port: int = 8000, wait_timeout_s: float = 30.0) -> subprocess.Popen[str]:
    """Start src/traffic_conflict/server/api_server.py in the background and wait for /health."""
    if _port_in_use(port):
        raise SystemExit(f"Port {port} is already in use. Stop the existing server or pass --port <other>.")
    risk_dir = _cfg_dir("models_risk", "models/risk")
    if not any((risk_dir / name).is_file() for name in ("gbm.joblib", "mlp_gpu.pt", "risk_mlp.pt")):
        print("[Warning] No risk model (gbm.joblib / mlp_gpu.pt) found. Video analysis will fail until training completes.")

    server_script = ROOT / "src" / "traffic_conflict" / "server" / "api_server.py"
    proc = subprocess.Popen([sys.executable, str(server_script), str(port)], cwd=ROOT, text=True)
    if not _wait_port_ready(port, timeout_s=wait_timeout_s):
        proc.terminate()
        raise SystemExit(f"API server failed to respond on http://127.0.0.1:{port}/health within {wait_timeout_s}s.")
    return proc


def ensure_cloudflared() -> str:
    """Locate cloudflared binary or download official Linux binary to /tmp/cloudflared."""
    found = shutil.which("cloudflared")
    if found:
        return found
    tmp_bin = Path("/tmp/cloudflared")
    if tmp_bin.is_file():
        return str(tmp_bin)
    if not sys.platform.startswith("linux"):
        raise SystemExit("cloudflared not found on PATH; install cloudflared or use --tunnel none/colab.")

    arch = platform.machine().lower()
    suffix = "arm64" if arch in ("aarch64", "arm64") else "amd64"
    url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{suffix}"
    print(f"[Tunnel] Downloading cloudflared ({suffix}) to {tmp_bin}...")
    urllib.request.urlretrieve(url, tmp_bin)
    tmp_bin.chmod(0o755)
    return str(tmp_bin)


def start_cloudflared_tunnel(port: int, timeout_s: float = 30.0) -> tuple[subprocess.Popen[str], str | None]:
    """Launch cloudflared quick tunnel targeting http://127.0.0.1:<port> and return (proc, https_url)."""
    cf_bin = ensure_cloudflared()
    proc = subprocess.Popen(
        [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    url_q: queue.Queue[str] = queue.Queue()
    pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            m = pattern.search(line)
            if m:
                url_q.put(m.group(0))

    threading.Thread(target=_reader, daemon=True).start()
    public_url: str | None = None
    try:
        public_url = url_q.get(timeout=timeout_s)
    except queue.Empty:
        public_url = None
    return proc, public_url


def _try_colab_proxy_url(port: int) -> str | None:
    """Query Colab kernel proxyPort URL when running inside a Colab IPython kernel."""
    try:
        from google.colab import output  # type: ignore

        url = output.eval_js(f"google.colab.kernel.proxyPort({int(port)})")
        return str(url) if url else None
    except (ImportError, RuntimeError, AttributeError):
        return None


def serve_with_tunnel(
    port: int = 8000,
    tunnel: str = "colab",
    *,
    download_weights: bool = False,
) -> int:
    """Launch api_server.py on Colab/local GPU with optional Colab proxy or cloudflared HTTPS tunnel."""
    weights_needed = ("yolo26n.pt", "yolo26s.pt", "yolo26m.pt") if gpu_info()["cuda_available"] else ("yolo26n.pt", "yolo26s.pt")
    ensure_detector_weights(weights_needed, allow_download=download_weights)
    server_proc = start_api_server_background(port=port)
    tunnel_proc: subprocess.Popen[str] | None = None

    try:
        print(f"\n>>> Traffic Conflict Web Studio listening on http://127.0.0.1:{port}", flush=True)
        if tunnel == "cloudflared":
            tunnel_proc, public_url = start_cloudflared_tunnel(port=port)
            if public_url:
                print(f">>> Public HTTPS URL (cloudflared): {public_url}", flush=True)
            else:
                print("[Tunnel] cloudflared started, but trycloudflare.com URL was not captured in 30s.", flush=True)
        elif tunnel == "colab":
            proxy_url = _try_colab_proxy_url(port)
            if proxy_url:
                print(f">>> Colab GPU Web Studio HTTPS URL: {proxy_url}", flush=True)
            else:
                print(
                    f"[Colab Proxy] Running as a child CLI process: invoke\n"
                    f"  from google.colab import output\n"
                    f"  output.serve_kernel_port_as_window({port})\n"
                    f"inside a notebook cell (see Cell 6 of notebooks/colab_gpu_runner.ipynb),\n"
                    f"or pass --tunnel cloudflared for a direct external HTTPS link.",
                    flush=True,
                )

        print("Press Ctrl+C to stop the server.", flush=True)
        while server_proc.poll() is None:
            time.sleep(1.0)
        return int(server_proc.returncode or 0)
    except KeyboardInterrupt:
        print("\nStopping Web Studio server...")
        return 0
    finally:
        if tunnel_proc is not None and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
        if server_proc.poll() is None:
            server_proc.terminate()


def batch_analyze_videos(
    video_dir: str | Path,
    calib: str | None = None,
    mode: str = "balanced",
    zip_out: str | Path | None = None,
    *,
    download_weights: bool = False,
) -> Path | None:
    """Batch-analyze all videos in a folder through the full GPU pipeline and optionally zip outputs."""
    from traffic_conflict.server import api_server

    weights_needed = ("yolo26n.pt", "yolo26s.pt", "yolo26m.pt") if gpu_info()["cuda_available"] else ("yolo26n.pt", "yolo26s.pt")
    ensure_detector_weights(weights_needed, allow_download=download_weights)

    src_dir = Path(video_dir)
    if not src_dir.is_dir():
        raise SystemExit(f"--batch-dir directory does not exist: {src_dir}")

    videos = sorted(p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if not videos:
        raise SystemExit(f"No video files ({', '.join(sorted(VIDEO_EXTENSIONS))}) found in {src_dir}")

    job_ids: list[str] = []
    for idx, vp in enumerate(videos, 1):
        stem_clean = "".join(c if c.isalnum() or c in "_-" else "_" for c in vp.stem)[:32] or "clip"
        job_id = f"batch_{stem_clean}_{int(time.time())}_{idx:02d}"
        print(f"\n[{idx}/{len(videos)}] Analyzing {vp.name} (mode={mode}, job_id={job_id})...", flush=True)
        api_server.run_pipeline_worker(job_id, str(vp), calib_path=calib, mode=mode)
        st = api_server.JOBS.get(job_id, {})
        if st.get("status") != "completed":
            print(f"  [FAILED] {vp.name}: {st.get('error', st.get('step', 'unknown error'))}", flush=True)
            continue

        rep = api_server.REPORTS.get(job_id) or {}
        out_dir = ROOT / "outputs" / job_id
        md_path = out_dir / f"Safety_Audit_{job_id}.md"
        md_path.write_text(api_server.generate_markdown_report(rep), encoding="utf-8")
        print(
            f"  [OK] {vp.name}: rating={rep.get('overall_rating')} "
            f"({rep.get('accident_probability')}%), conflicts={rep.get('total_conflicts')}, "
            f"time={rep.get('analysis_seconds')}s",
            flush=True,
        )
        job_ids.append(job_id)

    if zip_out and job_ids:
        zp = Path(zip_out)
        if not zp.is_absolute():
            zp = ROOT / zp
        zp.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for jid in job_ids:
                jdir = ROOT / "outputs" / jid
                for fp in sorted(jdir.rglob("*")):
                    if fp.is_file():
                        zf.write(fp, arcname=f"{jid}/{fp.relative_to(jdir).as_posix()}")
        print(f"\n[Bundle] Wrote {zp} ({len(job_ids)} video audit(s))", flush=True)
        return zp
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="Read-only hardware, package, and artifact check")
    ap.add_argument("--install-extras", action="store_true", help="Install Colab GPU/cloud extras (lightgbm, onnxruntime-gpu, transformers, timm)")
    ap.add_argument("--allow-windows", action="store_true", help="Allow --install-extras on Windows (disabled by default to protect local .venv)")
    ap.add_argument("--with-tensorrt", action="store_true", help="Also install tensorrt during --install-extras")
    ap.add_argument("--drive-dir", default=None, help="Google Drive folder for persistent models/outputs (e.g. /content/drive/MyDrive/traffic_conflict_ai)")
    ap.add_argument("--retrain", action="store_true", help="Run SUMO multi-topology + mixed-VRU build, risk training, evaluation, and dashboard export")
    ap.add_argument("--backend", default="auto", choices=["auto", "lightgbm", "hist_gbm", "gbm", "pytorch_mlp"], help="Risk model backend for --retrain (default: auto)")
    ap.add_argument("--ind-dir", default=None, help="Optional directory of inD/highD CSV files to ingest during --retrain")
    ap.add_argument("--ngsim-dir", default=None, help="Optional directory of NGSIM trajectory CSV/parquet files to ingest during --retrain")
    ap.add_argument("--zenodo-dir", default=None, help="Optional directory of Zenodo Songdo traffic files to ingest during --retrain")
    ap.add_argument("--real-benchmark", action="store_true", help="Also include canonical benchmark suite features during --retrain")
    ap.add_argument("--force-sim", action="store_true", help="Force regeneration of base SUMO simulations during --retrain")
    ap.add_argument("--holdout-topology", default=None, help="Hold out one road topology during --retrain / --train-gpu-risk (e.g. highway_cutin)")
    ap.add_argument("--zone-mode", default="polygon", choices=["polygon", "kinematic_proxy"], help="Zone feature mode forwarded to build_dataset.py (default: polygon)")
    ap.add_argument("--train-gpu-risk", action="store_true", help="Train PyTorch TabularRiskMLP risk model with GPU precision + resumable checkpoints")
    ap.add_argument("--deploy-pt", action="store_true", help="Deploy trained PyTorch .pt risk model to models/risk/mlp_gpu.pt and activate it in the registry")
    ap.add_argument("--gpu-epochs", type=int, default=10, help="Epochs for --train-gpu-risk (default: 10)")
    ap.add_argument("--gpu-resume", action=argparse.BooleanOptionalAction, default=True, help="Resume --train-gpu-risk from ARTIFACT_DIR/checkpoints/latest.pt")
    ap.add_argument("--gpu-label", default="label_ssm", choices=["label", "label_ssm"], help="Label column for --train-gpu-risk (default: label_ssm)")
    ap.add_argument("--download-weights", action="store_true", default=False, help="Explicitly permit downloading missing YOLO detector weights")
    ap.add_argument("--train-detector", action="store_true", help="Fine-tune traffic YOLO detector on KITTI/VisDrone/COCO-traffic -> models/detector/traffic_sota.pt")
    ap.add_argument("--detector-dataset", default="all", choices=["kitti", "visdrone", "coco_traffic", "hybrid", "all"], help="Dataset for --train-detector")
    ap.add_argument("--detector-arch", default="auto", help="Backbone for --train-detector (auto, yolo26m.pt, yolo26l.pt, yolo26x.pt)")
    ap.add_argument("--detector-epochs", type=int, default=35, help="Epochs for --train-detector")
    ap.add_argument("--detector-imgsz", type=int, default=960, help="Training image size for --train-detector")
    ap.add_argument("--detector-fraction", type=float, default=1.0, help="Dataset fraction for --train-detector")
    ap.add_argument("--export-detector", action="store_true", help="Export traffic_sota/yolo26 weights to FP16 ONNX/TensorRT via scripts/export_detector.py")
    ap.add_argument("--export-format", default="both", choices=["onnx", "engine", "both", "openvino"], help="Detector export target (default: both)")
    ap.add_argument("--imgsz", type=int, default=640, help="Input size for --export-detector (default: 640)")
    ap.add_argument("--batch-dir", default=None, help="Batch-analyze all videos in a folder and save reports + annotated MP4s")
    ap.add_argument("--calib", default=None, help="Optional calibration JSON path for --batch-dir")
    ap.add_argument("--mode", default="balanced", choices=["fast", "balanced", "accurate", "sota"], help="Detection/tracking profile for --batch-dir")
    ap.add_argument("--zip-out", default=None, help="Optional zip output path for --batch-dir audit bundle")
    ap.add_argument("--serve", action="store_true", help="Start interactive Web Studio api_server.py on GPU/local host")
    ap.add_argument("--port", type=int, default=8000, help="Web server port for --serve (default: 8000)")
    ap.add_argument("--tunnel", default="colab", choices=["colab", "cloudflared", "none"], help="Public/Colab tunnel mode for --serve (default: colab)")
    ap.add_argument("--job-manifest", default=None, help="Optional JSON job manifest generated by /api/v1/compute/colab-bundle")
    return ap.parse_args(argv)


def _apply_job_manifest(args: argparse.Namespace) -> None:
    if not getattr(args, "job_manifest", None):
        return
    mpath = Path(args.job_manifest)
    if not mpath.is_file():
        raise SystemExit(f"--job-manifest file not found: {mpath}")
    spec = json.loads(mpath.read_text(encoding="utf-8"))
    jtype = str(spec.get("job_type") or "retrain_and_export").lower()
    if "retrain" in jtype or jtype == "all":
        args.retrain = True
    if "train_detector" in jtype or jtype == "all":
        args.train_detector = True
    if "export" in jtype or bool(spec.get("export_detector", False)):
        args.export_detector = True
    if spec.get("backend") in ("auto", "lightgbm", "hist_gbm", "gbm", "pytorch_mlp"):
        args.backend = str(spec["backend"])
    if spec.get("dataset") in ("kitti", "visdrone", "coco_traffic", "hybrid", "all"):
        args.detector_dataset = str(spec["dataset"])
    print(f"[Manifest] Applied {mpath.name}: job_id={spec.get('job_id')}, job_type={jtype}, backend={args.backend}, dataset={args.detector_dataset}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(ROOT)
    _apply_job_manifest(args)

    did_action = any([
        args.install_extras,
        args.retrain,
        args.train_gpu_risk,
        args.deploy_pt,
        args.train_detector,
        args.export_detector,
        bool(args.batch_dir),
        args.serve,
    ])

    if args.check or not did_action:
        rc = run_check(drive_dir=args.drive_dir)
        if not did_action:
            return rc

    if args.drive_dir and did_action:
        setup_drive_persistence(args.drive_dir)

    if args.install_extras:
        install_extras(allow_windows=args.allow_windows, with_tensorrt=args.with_tensorrt)

    deployed_pt_done = False
    if args.retrain:
        retrain_pipeline(
            backend=args.backend,
            ind_dir=args.ind_dir,
            ngsim_dir=args.ngsim_dir,
            zenodo_dir=args.zenodo_dir,
            real_benchmark=args.real_benchmark,
            force_sim=args.force_sim,
            holdout_topology=args.holdout_topology,
            zone_mode=args.zone_mode,
            deploy_pt=args.deploy_pt,
        )
        if args.deploy_pt and str(args.backend).lower() in ("pytorch_mlp", "pytorch", "torch", "torch_mlp", "mlp"):
            deployed_pt_done = True

    if args.train_gpu_risk:
        train_gpu_risk_pipeline(
            label_col=args.gpu_label,
            epochs=args.gpu_epochs,
            resume=args.gpu_resume,
            holdout_topology=args.holdout_topology,
            deploy_pt=args.deploy_pt,
        )
        if args.deploy_pt:
            deployed_pt_done = True

    if args.deploy_pt and not deployed_pt_done:
        deploy_pt_risk_model(activate=True)

    if args.train_detector:
        train_traffic_detector(
            dataset=args.detector_dataset,
            arch=args.detector_arch,
            epochs=args.detector_epochs,
            imgsz=args.detector_imgsz,
            fraction=args.detector_fraction,
            offline=not args.download_weights,
        )

    if args.export_detector:
        exported = export_detectors(
            fmt=args.export_format,
            imgsz=args.imgsz,
            half=True,
            download_weights=args.download_weights,
        )
        print(f"[Export] Ready: {[p.name for p in exported]}" if exported else "[Export] Completed.")

    if args.batch_dir:
        batch_analyze_videos(
            args.batch_dir,
            calib=args.calib,
            mode=args.mode,
            zip_out=args.zip_out,
            download_weights=args.download_weights,
        )

    if args.drive_dir and did_action and not args.serve:
        sync_to_drive(args.drive_dir)

    if args.serve:
        return serve_with_tunnel(
            port=args.port,
            tunnel=args.tunnel,
            download_weights=args.download_weights,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
