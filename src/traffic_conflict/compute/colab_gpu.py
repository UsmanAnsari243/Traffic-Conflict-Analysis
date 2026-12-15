"""Colab / Cloud GPU auto-detection, precision adaptation, VRAM scaling, and resumable checkpointing."""
from __future__ import annotations

import importlib.util
import math
import os
import random
import re
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

ARTIFACT_SUBDIRS: tuple[str, ...] = ("checkpoints", "models", "logs", "evaluation")


@dataclass(frozen=True)
class GpuProfile:
    """Detected hardware & mixed-precision profile for training and inference."""

    cuda_available: bool
    device: str
    gpu_name: str | None
    total_memory_gb: float
    compute_capability: tuple[int, int] | None
    tier: str
    precision: str
    tf32_enabled: bool
    use_grad_scaler: bool
    recommended_batch_size: int
    grad_accum_steps: int

    def to_dict(self) -> dict[str, Any]:
        """Convert profile to a JSON-serializable dictionary."""
        return asdict(self)


def _mps_is_available() -> bool:
    """Return True when Apple Silicon MPS backend is available in PyTorch."""
    try:
        mps_backend = getattr(torch.backends, "mps", None)
        return bool(mps_backend is not None and mps_backend.is_available())
    except (RuntimeError, AttributeError):
        return False


def cuda_device_index(device: str | int | None) -> int | None:
    """Extract numeric CUDA device index from strings like 'cuda:1' or integer indices."""
    if isinstance(device, bool):
        return None
    if isinstance(device, int):
        return device if device >= 0 else None
    raw = str(device or "").strip().lower()
    if raw == "cuda":
        return 0
    if raw.startswith("cuda:"):
        tail = raw.split(":", 1)[1].strip()
        if tail.isdigit():
            return int(tail)
    if raw.isdigit():
        return int(raw)
    return None


def _cuda_device_memory_bytes(idx: int) -> tuple[float, float]:
    """Return (free_bytes, total_bytes) for CUDA device idx, falling back to total_memory."""
    total_bytes = 0.0
    try:
        props = torch.cuda.get_device_properties(idx)
        total_bytes = float(getattr(props, "total_memory", 0) or 0)
    except (RuntimeError, AssertionError, AttributeError, TypeError, ValueError):
        total_bytes = 0.0

    try:
        free_b, mem_total_b = torch.cuda.mem_get_info(idx)
        free_bytes = float(free_b or 0)
        if float(mem_total_b or 0) > 0.0:
            total_bytes = float(mem_total_b)
        return free_bytes, total_bytes
    except (RuntimeError, AssertionError, AttributeError, TypeError, ValueError):
        return total_bytes, total_bytes


def select_best_cuda_device() -> str:
    """Select the CUDA device with the most free VRAM ('cuda:<best_idx>'), or 'cpu' if CUDA is unavailable."""
    if not torch.cuda.is_available():
        return "cpu"

    try:
        count = int(torch.cuda.device_count())
    except (RuntimeError, AssertionError, TypeError, ValueError):
        count = 0

    if count <= 0:
        return "cuda:0"
    if count == 1:
        return "cuda:0"

    best_idx = 0
    best_score: tuple[float, float, int] = (-1.0, -1.0, 0)
    for idx in range(count):
        free_bytes, total_bytes = _cuda_device_memory_bytes(idx)
        score = (free_bytes, total_bytes, -idx)
        if score > best_score:
            best_score = score
            best_idx = idx
    return f"cuda:{best_idx}"


def _classify_gpu_tier(
    gpu_name: str,
    compute_capability: tuple[int, int] | None = None,
) -> str:
    upper = str(gpu_name or "").upper()
    if not upper.strip():
        return "cpu"
    if upper.strip() == "CPU":
        return "cpu"
    if upper.strip() == "MPS" or "APPLE" in upper:
        return "mps"
    if "RTX PRO" in upper or "RTX_PRO" in upper:
        return "rtx_pro"
    if re.search(r"\b(?:H100|H200|GH200)\b", upper) or "H100" in upper or "H200" in upper:
        return "h100"
    if "BLACKWELL" in upper or re.search(r"\b(?:B100|B200|GB200)\b", upper):
        return "blackwell"
    if re.search(r"\bL40S?\b", upper) or "L40" in upper:
        return "l40"
    if re.search(r"\bA100\b", upper) or "A100" in upper:
        return "a100"
    if re.search(r"\bL4\b", upper):
        return "l4"
    if re.search(r"\bT4\b", upper):
        return "t4"
    if re.search(r"\bV100\b", upper) or "V100" in upper:
        return "v100"
    if re.search(r"\bP100\b", upper) or "P100" in upper:
        return "p100"
    if re.search(r"\bRTX\b", upper) or "RTX" in upper:
        return "rtx"
    if compute_capability is not None:
        major, _ = compute_capability
        if major >= 10:
            return "blackwell"
        if major >= 9:
            return "h100"
    return "cuda_other"


def _resolve_cuda_precision(
    tier: str,
    compute_capability: tuple[int, int] | None,
) -> tuple[str, bool, bool]:
    """Determine (precision, tf32_enabled, use_grad_scaler) for a CUDA GPU."""
    if compute_capability is not None and compute_capability[0] > 0:
        major, _ = compute_capability
        if major >= 8 and tier not in ("t4", "v100", "p100"):
            return "bfloat16", True, False
        if major >= 7 and tier != "p100":
            return "float16", False, True
        return "float32", False, False

    if tier in ("h100", "blackwell", "rtx_pro", "l40", "a100", "l4"):
        return "bfloat16", True, False
    if tier in ("t4", "v100", "rtx"):
        return "float16", False, True
    if tier == "p100":
        return "float32", False, False
    return "float16", False, True


def resolve_torch_dtype(dtype_name: str | torch.dtype | None) -> torch.dtype:
    """Map a precision string ('bfloat16', 'float16', 'float32') or torch.dtype to a torch.dtype."""
    if isinstance(dtype_name, torch.dtype):
        return dtype_name
    key = str(dtype_name or "float32").strip().lower()
    return {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(key, torch.float32)


def _scale_batch_and_accum(
    total_memory_gb: float,
    cuda_available: bool,
    *,
    target_effective_batch: int = 32,
    base_batch_16gb: int = 16,
) -> tuple[int, int]:
    target = max(1, int(target_effective_batch))
    base = max(1, int(base_batch_16gb))

    if not cuda_available or total_memory_gb <= 0.0:
        batch = min(target, max(1, min(base, 8)))
        accum = max(1, math.ceil(target / batch))
        return batch, accum

    scaled = base * (total_memory_gb / 16.0)
    if scaled >= 4.0:
        batch = round(scaled / 4.0) * 4
    else:
        batch = round(scaled)
    batch = max(2, min(batch, max(128, target * 2)))
    accum = max(1, math.ceil(target / batch))
    return batch, accum


def detect_gpu_profile(
    *,
    target_effective_batch: int = 32,
    base_batch_16gb: int = 16,
) -> dict[str, Any]:
    """Inspect CUDA/MPS availability and return precision, TF32, GradScaler, and VRAM-scaled batch settings."""
    if not torch.cuda.is_available():
        mps_ok = _mps_is_available()
        mps_mem_gb = 0.0
        if mps_ok:
            mps_mod = getattr(torch, "mps", None)
            if mps_mod is not None and hasattr(mps_mod, "recommended_max_memory"):
                try:
                    mps_mem_gb = round(float(mps_mod.recommended_max_memory()) / (1024**3), 2)
                except (RuntimeError, AttributeError, TypeError, ValueError):
                    mps_mem_gb = 0.0
        batch, accum = _scale_batch_and_accum(
            0.0,
            False,
            target_effective_batch=target_effective_batch,
            base_batch_16gb=base_batch_16gb,
        )
        profile = GpuProfile(
            cuda_available=False,
            device="mps" if mps_ok else "cpu",
            gpu_name="Apple Silicon MPS" if mps_ok else None,
            total_memory_gb=mps_mem_gb if mps_ok else 0.0,
            compute_capability=None,
            tier="mps" if mps_ok else "cpu",
            precision="float32",
            tf32_enabled=False,
            use_grad_scaler=False,
            recommended_batch_size=batch,
            grad_accum_steps=accum,
        )
        return profile.to_dict()

    device_str = select_best_cuda_device()
    dev_idx = cuda_device_index(device_str)
    if dev_idx is None:
        dev_idx = 0
        device_str = "cuda:0"

    try:
        gpu_name = str(torch.cuda.get_device_name(dev_idx))
    except (RuntimeError, AssertionError, TypeError, ValueError):
        gpu_name = "NVIDIA CUDA GPU"

    compute_capability: tuple[int, int] | None = None
    total_bytes = 0.0
    try:
        props = torch.cuda.get_device_properties(dev_idx)
        total_bytes = float(getattr(props, "total_memory", 0) or 0)
        major = int(getattr(props, "major", 0) or 0)
        minor = int(getattr(props, "minor", 0) or 0)
        if major > 0:
            compute_capability = (major, minor)
    except (RuntimeError, AssertionError, AttributeError, TypeError, ValueError):
        compute_capability = None

    if total_bytes <= 0.0:
        _, mem_total_bytes = _cuda_device_memory_bytes(dev_idx)
        total_bytes = mem_total_bytes

    total_memory_gb = round(total_bytes / (1024**3), 2)
    tier = _classify_gpu_tier(gpu_name, compute_capability=compute_capability)
    precision, tf32_enabled, use_grad_scaler = _resolve_cuda_precision(tier, compute_capability)

    batch, accum = _scale_batch_and_accum(
        total_memory_gb,
        True,
        target_effective_batch=target_effective_batch,
        base_batch_16gb=base_batch_16gb,
    )

    profile = GpuProfile(
        cuda_available=True,
        device=device_str,
        gpu_name=gpu_name,
        total_memory_gb=total_memory_gb,
        compute_capability=compute_capability,
        tier=tier,
        precision=precision,
        tf32_enabled=tf32_enabled,
        use_grad_scaler=use_grad_scaler,
        recommended_batch_size=batch,
        grad_accum_steps=accum,
    )
    return profile.to_dict()


def _probe_onnxruntime_providers(cuda_available: bool, mps_available: bool) -> dict[str, Any]:
    """Probe installed onnxruntime execution providers safely without failing when ORT is absent."""
    installed = False
    available_providers: list[str] = []
    try:
        import onnxruntime as ort

        installed = True
        available_providers = [str(p) for p in (ort.get_available_providers() or [])]
    except (ImportError, RuntimeError, AttributeError, OSError):
        installed = importlib.util.find_spec("onnxruntime") is not None
        available_providers = []

    cuda_ep = "CUDAExecutionProvider" in available_providers and cuda_available
    dml_ep = "DmlExecutionProvider" in available_providers
    coreml_ep = "CoreMLExecutionProvider" in available_providers and mps_available

    ordered: list[str] = []
    if cuda_ep:
        ordered.append("CUDAExecutionProvider")
    if dml_ep:
        ordered.append("DmlExecutionProvider")
    if coreml_ep:
        ordered.append("CoreMLExecutionProvider")
    if "CPUExecutionProvider" in available_providers or installed:
        ordered.append("CPUExecutionProvider")

    preferred = ordered[0] if ordered else (available_providers[0] if available_providers else None)
    return {
        "installed": installed,
        "available_providers": available_providers,
        "providers": ordered,
        "preferred_provider": preferred,
        "cuda_provider": cuda_ep,
        "dml_provider": dml_ep,
        "coreml_provider": coreml_ep,
    }


def detect_runtime_accelerator(
    *,
    target_effective_batch: int = 32,
    base_batch_16gb: int = 16,
) -> dict[str, Any]:
    """Return unified runtime accelerator specs for PyTorch, Ultralytics, ONNX Runtime, and Hugging Face."""
    gpu_profile = detect_gpu_profile(
        target_effective_batch=target_effective_batch,
        base_batch_16gb=base_batch_16gb,
    )
    cuda_available = bool(gpu_profile["cuda_available"])
    tier = str(gpu_profile["tier"])
    mps_available = bool((not cuda_available) and tier == "mps")
    device_str = str(gpu_profile["device"])
    dev_idx = cuda_device_index(device_str) if cuda_available else None
    cc = gpu_profile["compute_capability"]
    precision = str(gpu_profile["precision"])

    free_memory_gb = float(gpu_profile["total_memory_gb"])
    if cuda_available and dev_idx is not None:
        free_bytes, _ = _cuda_device_memory_bytes(dev_idx)
        if free_bytes > 0.0:
            free_memory_gb = round(free_bytes / (1024**3), 2)

    if cuda_available:
        accelerator = "cuda"
        ultra_device: int | str = dev_idx if dev_idx is not None else 0
        ultra_half = True if cc is None else (tuple(cc) >= (7, 0))
        hf_device: int | str = dev_idx if dev_idx is not None else 0
        hf_dtype = precision if precision in ("bfloat16", "float16", "float32") else "float32"
    elif mps_available:
        accelerator = "mps"
        ultra_device = "mps"
        ultra_half = False
        hf_device = "mps"
        hf_dtype = "float32"
    else:
        accelerator = "cpu"
        ultra_device = "cpu"
        ultra_half = False
        hf_device = -1
        hf_dtype = "float32"

    ort_info = _probe_onnxruntime_providers(cuda_available=cuda_available, mps_available=mps_available)
    if cuda_available and dev_idx is not None and ort_info["cuda_provider"]:
        ort_info["device_id"] = dev_idx
    else:
        ort_info["device_id"] = 0

    return {
        "accelerator": accelerator,
        "cuda_available": cuda_available,
        "mps_available": mps_available,
        "device": device_str,
        "device_index": dev_idx,
        "gpu_name": gpu_profile["gpu_name"],
        "vram_gb": float(gpu_profile["total_memory_gb"]),
        "total_memory_gb": float(gpu_profile["total_memory_gb"]),
        "free_memory_gb": free_memory_gb,
        "compute_capability": cc,
        "tier": tier,
        "precision": precision,
        "tf32_enabled": bool(gpu_profile["tf32_enabled"]),
        "use_grad_scaler": bool(gpu_profile["use_grad_scaler"]),
        "gpu_profile": gpu_profile,
        "pytorch": {
            "device": device_str,
            "device_type": accelerator,
            "device_index": dev_idx,
            "precision": precision,
            "amp_dtype": precision,
            "autocast_enabled": bool(cuda_available and precision in ("bfloat16", "float16")),
            "tf32_enabled": bool(gpu_profile["tf32_enabled"]),
            "use_grad_scaler": bool(gpu_profile["use_grad_scaler"]),
        },
        "ultralytics": {
            "device": ultra_device,
            "half": ultra_half,
            "amp_dtype": precision if ultra_half else "float32",
        },
        "onnxruntime": ort_info,
        "huggingface": {
            "pipeline_device": hf_device,
            "torch_dtype": hf_dtype,
        },
    }


def _profile_get(profile: GpuProfile | dict[str, Any], key: str, default: Any = None) -> Any:
    if isinstance(profile, dict):
        return profile.get(key, default)
    return getattr(profile, key, default)


def configure_torch_precision(
    profile: GpuProfile | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Configure TF32 backends and return autocast dtype + GradScaler matching the GPU profile."""
    prof = detect_gpu_profile() if profile is None else profile
    cuda_available = bool(_profile_get(prof, "cuda_available", False))
    precision = str(_profile_get(prof, "precision", "float32"))
    tf32_enabled = bool(_profile_get(prof, "tf32_enabled", False))
    use_grad_scaler = bool(_profile_get(prof, "use_grad_scaler", False))
    device = str(_profile_get(prof, "device", "cuda:0" if cuda_available else "cpu"))

    autocast_dtype = resolve_torch_dtype(precision)

    if cuda_available:
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = tf32_enabled
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = tf32_enabled

    scaler_enabled = bool(cuda_available and use_grad_scaler)
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    device_type = "cuda" if cuda_available else ("mps" if device == "mps" else "cpu")

    return {
        "device": device,
        "device_type": device_type,
        "precision": precision,
        "autocast_dtype": autocast_dtype,
        "autocast_enabled": bool(cuda_available and precision in ("bfloat16", "float16")),
        "tf32_enabled": bool(cuda_available and tf32_enabled),
        "scaler": scaler,
    }


def _is_colab_runtime() -> bool:
    if any(os.environ.get(k, "").strip() for k in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION")):
        return True
    return importlib.util.find_spec("google.colab") is not None or Path("/content").is_dir()


def resolve_artifact_dir(default: str = "./artifacts") -> Path:
    """Resolve persistent ARTIFACT_DIR and ensure standard artifact subdirectories exist."""
    env_raw = os.environ.get("ARTIFACT_DIR", "").strip()
    on_colab = _is_colab_runtime()
    if env_raw:
        raw = env_raw
        if on_colab:
            posix = Path(raw).expanduser().as_posix()
            if posix == "/content" or (posix.startswith("/content/") and not posix.startswith("/content/drive/")):
                raise ValueError(
                    "ARTIFACT_DIR must be set to persistent storage (e.g. Google Drive) when running on Colab."
                )
    else:
        if on_colab:
            default_posix = Path(default).expanduser().as_posix()
            if not default_posix.startswith("/content/drive/"):
                raise ValueError(
                    "ARTIFACT_DIR must be set to persistent storage (e.g. Google Drive) when running on Colab."
                )
        raw = default
    base = Path(raw).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    for sub in ARTIFACT_SUBDIRS:
        (base / sub).mkdir(parents=True, exist_ok=True)
    return base


def _capture_rng_state() -> dict[str, Any]:
    cuda_rng = None
    if torch.cuda.is_available():
        try:
            cuda_rng = torch.cuda.get_rng_state_all()
        except (RuntimeError, AssertionError):
            cuda_rng = None
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": cuda_rng,
    }


def _restore_rng_state(rng_state: dict[str, Any] | None) -> None:
    if not isinstance(rng_state, dict):
        return
    if rng_state.get("python") is not None:
        random.setstate(rng_state["python"])
    if rng_state.get("numpy") is not None:
        np.random.set_state(rng_state["numpy"])
    if rng_state.get("torch") is not None:
        t_state = rng_state["torch"]
        if isinstance(t_state, torch.Tensor):
            t_state = t_state.to(dtype=torch.uint8, device="cpu")
        torch.set_rng_state(t_state)
    cuda_states = rng_state.get("torch_cuda")
    if cuda_states is not None and torch.cuda.is_available():
        try:
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)
        except (RuntimeError, AssertionError, TypeError):
            pass


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    *,
    epoch: int = 0,
    step: int = 0,
    best_metric: float = float("-inf"),
    gpu_profile: GpuProfile | dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically save a full resumable training checkpoint (weights, optimizer, scheduler, scaler, RNG)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    scaler_state = None
    if scaler is not None:
        is_enabled = getattr(scaler, "is_enabled", None)
        if not callable(is_enabled) or is_enabled():
            scaler_state = scaler.state_dict()

    prof_payload = asdict(gpu_profile) if is_dataclass(gpu_profile) else gpu_profile
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler_state,
        "epoch": int(epoch),
        "step": int(step),
        "best_metric": float(best_metric),
        "rng_state": _capture_rng_state(),
        "gpu_profile": prof_payload,
        "extra": dict(extra) if extra is not None else {},
    }

    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return target


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    *,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load a resumable checkpoint and restore model, optimizer, scheduler, scaler, and RNG states."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    if model is not None and ckpt.get("model_state_dict") is not None:
        model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    if restore_rng:
        _restore_rng_state(ckpt.get("rng_state"))
    return ckpt
