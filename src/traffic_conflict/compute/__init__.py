"""Compute and hardware resource management package."""
from .colab_gpu import (
    ARTIFACT_SUBDIRS,
    GpuProfile,
    configure_torch_precision,
    detect_gpu_profile,
    load_checkpoint,
    resolve_artifact_dir,
    save_checkpoint,
)
from .hardware import PROFILES, detect_hardware, resolve_compute_profile

__all__ = [
    "ARTIFACT_SUBDIRS",
    "PROFILES",
    "GpuProfile",
    "configure_torch_precision",
    "detect_gpu_profile",
    "detect_hardware",
    "load_checkpoint",
    "resolve_artifact_dir",
    "resolve_compute_profile",
    "save_checkpoint",
]
