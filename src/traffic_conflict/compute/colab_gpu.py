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


def _classify_gpu_tier(gpu_name: str) -> str:
    upper = gpu_name.upper()
    if re.search(r"\bA100\b", upper) or "A100" in upper:
        return "a100"
    if re.search(r"\bL4\b", upper):
        return "l4"
    if re.search(r"\bT4\b", upper):
        return "t4"
    return "cuda_other"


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
    """Inspect CUDA availability and return precision, TF32, GradScaler, and VRAM-scaled batch settings."""
    if not torch.cuda.is_available():
        batch, accum = _scale_batch_and_accum(
            0.0,
            False,
            target_effective_batch=target_effective_batch,
            base_batch_16gb=base_batch_16gb,
        )
        profile = GpuProfile(
            cuda_available=False,
            device="cpu",
            gpu_name=None,
            total_memory_gb=0.0,
            compute_capability=None,
            tier="cpu",
            precision="float32",
            tf32_enabled=False,
            use_grad_scaler=False,
            recommended_batch_size=batch,
            grad_accum_steps=accum,
        )
        return profile.to_dict()

    gpu_name = str(torch.cuda.get_device_name(0))
    props = torch.cuda.get_device_properties(0)
    total_bytes = float(getattr(props, "total_memory", 0))
    total_memory_gb = round(total_bytes / (1024**3), 2)
    major = int(getattr(props, "major", 0))
    minor = int(getattr(props, "minor", 0))
    compute_capability = (major, minor)

    tier = _classify_gpu_tier(gpu_name)
    upper = gpu_name.upper()
    ampere_or_newer = tier in ("a100", "l4") or "H100" in upper or major >= 8

    if ampere_or_newer and tier != "t4":
        precision = "bfloat16"
        tf32_enabled = True
        use_grad_scaler = False
    else:
        precision = "float16"
        tf32_enabled = False
        use_grad_scaler = True

    batch, accum = _scale_batch_and_accum(
        total_memory_gb,
        True,
        target_effective_batch=target_effective_batch,
        base_batch_16gb=base_batch_16gb,
    )

    profile = GpuProfile(
        cuda_available=True,
        device="cuda:0",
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

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    autocast_dtype = dtype_map.get(precision, torch.float32)

    if cuda_available:
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = tf32_enabled
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = tf32_enabled

    scaler_enabled = bool(cuda_available and use_grad_scaler)
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    device_type = "cuda" if cuda_available else "cpu"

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
