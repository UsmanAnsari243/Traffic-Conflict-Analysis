"""Compute and hardware resource management package."""
from .hardware import PROFILES, detect_hardware, resolve_compute_profile

__all__ = ["PROFILES", "detect_hardware", "resolve_compute_profile"]
