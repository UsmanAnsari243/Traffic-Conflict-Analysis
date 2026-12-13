"""Local-first hardware detection, compute profiles, and adaptive CPU/GPU budgeting."""
from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]

PROFILES: dict[str, dict[str, Any]] = {
    "lightweight": {
        "name": "Lightweight (CPU-First)",
        "mode_map": "fast",
        "imgsz": 640,
        "target_fps": 10.0,
        "frame_stride": 2,
        "multiscale": False,
        "max_workers": 1,
        "tracker": "bytetrack",
        "description": "Low-RAM CPU execution with 640px ByteTrack and adaptive frame striding.",
    },
    "balanced": {
        "name": "Balanced (Recommended)",
        "mode_map": "balanced",
        "imgsz": 832,
        "target_fps": 15.0,
        "frame_stride": 1,
        "multiscale": False,
        "max_workers": 2,
        "tracker": "botsort",
        "description": "BoT-SORT with sparse optical flow CMC for reliable trajectories on laptop CPUs.",
    },
    "high_performance": {
        "name": "High Performance (GPU / Precision)",
        "mode_map": "accurate",
        "imgsz": 1280,
        "target_fps": 30.0,
        "frame_stride": 1,
        "multiscale": True,
        "max_workers": 2,
        "tracker": "botsort",
        "description": "Full resolution + upper-horizon zoom crop fusion; recommended when CUDA/L4 GPU is present.",
    },
    "custom": {
        "name": "Custom Compute Profile",
        "mode_map": "balanced",
        "imgsz": 832,
        "target_fps": 15.0,
        "frame_stride": 1,
        "multiscale": False,
        "max_workers": 2,
        "tracker": "botsort",
        "description": "User-tuned inference size, stride, threads, and enabled analytics modules.",
    },
}


def _total_ram_gb() -> float:
    """Detect physical system RAM in GB using OS stdlib APIs (no extra dependency)."""
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_sz > 0:
                return round((pages * page_sz) / (1024**3), 2)
    except Exception:
        pass
    return 0.0


def _available_ram_gb() -> float | None:
    """Free RAM in GB, capped by the container limit; None when the platform does not report it."""
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullAvailPhys / (1024**3), 2)
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemAvailable:"):
                        host = int(line.split()[1]) / (1024**2)
                        room = _cgroup_free_gb()
                        return round(host if room is None else min(host, room), 2)
    except Exception:
        pass
    return None


def _cgroup_free_gb(root: Path = Path("/sys/fs/cgroup")) -> float | None:
    """Memory left under a cgroup v2 limit; /proc/meminfo shows the host's inside a container."""
    try:
        limit = (root / "memory.max").read_text(encoding="utf-8").strip()
        if limit == "max":
            return None
        used = int((root / "memory.current").read_text(encoding="utf-8"))
        return max(0, int(limit) - used) / (1024**3)
    except (OSError, ValueError):
        return None


def detect_hardware() -> dict[str, Any]:
    """Probe CPU, RAM, disk, CUDA GPU, and optional inference/training backends."""
    cuda_available = False
    gpu_name = None
    vram_gb = 0.0
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = str(torch.cuda.get_device_name(0))
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    except Exception:
        pass

    du = shutil.disk_usage(str(ROOT))
    ram_total = _total_ram_gb()
    ram_avail = _available_ram_gb()

    backends = {
        "ultralytics": importlib.util.find_spec("ultralytics") is not None,
        "onnxruntime": importlib.util.find_spec("onnxruntime") is not None,
        "openvino": importlib.util.find_spec("openvino") is not None,
        "lightgbm": importlib.util.find_spec("lightgbm") is not None,
        "transformers": importlib.util.find_spec("transformers") is not None,
        "eclipse_sumo": importlib.util.find_spec("sumo") is not None,
    }

    cpu_count = int(os.cpu_count() or 4)
    if cuda_available and vram_gb >= 6.0:
        rec_profile = "high_performance"
    elif ram_total > 0 and ram_total < 8.5:
        rec_profile = "lightweight"
    else:
        rec_profile = "balanced"

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor() or platform.machine(),
        "cpu_logical": cpu_count,
        "ram_total_gb": ram_total,
        "ram_available_gb": ram_avail,
        "disk_free_gb": round(du.free / (1024**3), 2),
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "backends": backends,
        "recommended_profile": rec_profile,
        "colab_optional_hint": (
            "Local CPU mode active — sufficient for real-time Lightweight/Balanced monitoring and offline video analysis; "
            "use Colab GPU only for heavy detector fine-tuning or multi-hour HD batch runs."
            if not cuda_available
            else f"Local CUDA GPU ({gpu_name}, {vram_gb} GB VRAM) active."
        ),
    }


def resolve_compute_profile(name: str = "balanced", overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return concrete execution parameters for lightweight/balanced/high_performance/custom."""
    hw = detect_hardware()
    key = str(name or hw["recommended_profile"]).lower()
    if key == "fast":
        key = "lightweight"
    elif key in ("accurate", "sota"):
        key = "high_performance"
    if key not in PROFILES:
        key = hw["recommended_profile"]

    spec = dict(PROFILES[key])
    spec["profile_id"] = key
    if overrides and isinstance(overrides, dict):
        for k in ("imgsz", "target_fps", "frame_stride", "max_workers"):
            if k in overrides and overrides[k] is not None:
                spec[k] = int(overrides[k]) if k != "target_fps" else float(overrides[k])
        if "multiscale" in overrides and overrides["multiscale"] is not None:
            spec["multiscale"] = bool(overrides["multiscale"])

    # Prevent OOM or severe UI freeze on <=8 GB RAM CPU laptops when high_performance is requested without GPU
    degraded_reasons: list[str] = []
    if not hw["cuda_available"] and key == "high_performance":
        spec["imgsz"] = min(int(spec["imgsz"]), 960)
        degraded_reasons.append("CUDA unavailable: capped imgsz to 960px for CPU responsiveness")
    if hw["ram_available_gb"] and hw["ram_available_gb"] < 2.2:
        spec["frame_stride"] = max(int(spec["frame_stride"]), 2)
        spec["max_workers"] = 1
        degraded_reasons.append("Low free RAM (<2.2 GB): reduced concurrent workers & increased stride")

    spec["hardware_summary"] = {
        "cuda": hw["cuda_available"],
        "cpu_logical": hw["cpu_logical"],
        "ram_total_gb": hw["ram_total_gb"],
        "ram_available_gb": hw["ram_available_gb"],
    }
    spec["degraded"] = bool(degraded_reasons)
    spec["degraded_reasons"] = degraded_reasons
    return spec
