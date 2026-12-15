"""Loads YAML configs from configs/."""
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]      # repo root (src/traffic_conflict/utils -> up three)


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=None)
def cfg(name: str) -> dict:
    """configs/<name>.yaml, cached. A missing file gives {} so callers fall back to their defaults."""
    p = ROOT / "configs" / f"{name}.yaml"
    return load_config(p) or {} if p.exists() else {}


def get(name: str, *keys, default=None):
    """get('risk', 'events', 'min_steps', default=3) walks configs/risk.yaml -> events -> min_steps."""
    node = cfg(name)
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def default_path(key: str, fallback: str | Path | None = None) -> Path | None:
    """Resolve a configured path under configs/default.yaml -> paths.<key> relative to ROOT."""
    raw = get("default", "paths", key, default=fallback)
    if raw is None:
        return None
    p = Path(raw)
    return p if p.is_absolute() else (ROOT / p)


def default_video_setting(key: str, fallback: Any = None) -> Any:
    """Read a video setting under configs/default.yaml -> video.<key>."""
    return get("default", "video", key, default=fallback)


def scenes_for(split: str) -> list[str]:
    """Scene names for 'train' | 'val' | 'test' from configs/splits.yaml."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unsupported split {split!r}; expected one of 'train', 'val', 'test'.")
    s = cfg("splits")
    return [f"{sc}_s{seed}" for sc in s["scenarios"] for seed in s[f"{split}_seeds"]]


def extra_train_scenes() -> list[str]:
    """Additional multi-topology training scenes (highway cut-in, rural opposing, arterial cross)."""
    s = cfg("splits")
    extra_sc = s.get("extra_train_scenarios") or []
    extra_sd = s.get("extra_train_seeds") or []
    return [f"{sc}_s{seed}" for sc in extra_sc for seed in extra_sd]
