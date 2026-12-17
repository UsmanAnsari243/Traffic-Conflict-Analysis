"""Compute and hardware resource management package."""
from .colab_gpu import (
    ARTIFACT_SUBDIRS,
    GpuProfile,
    configure_torch_precision,
    detect_gpu_profile,
    detect_runtime_accelerator,
    load_checkpoint,
    resolve_artifact_dir,
    resolve_torch_dtype,
    save_checkpoint,
    select_best_cuda_device,
)
from .hardware import PROFILES, detect_hardware, resolve_compute_profile

__all__ = [
    "ARTIFACT_SUBDIRS",
    "PROFILES",
    "GpuProfile",
    "configure_torch_precision",
    "detect_gpu_profile",
    "detect_hardware",
    "detect_runtime_accelerator",
    "load_checkpoint",
    "resolve_artifact_dir",
    "resolve_compute_profile",
    "resolve_torch_dtype",
    "save_checkpoint",
    "select_best_cuda_device",
]
