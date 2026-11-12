"""Loads YAML configs from configs/."""
from functools import lru_cache
from pathlib import Path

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


def scenes_for(split: str) -> list[str]:
    """Scene names for 'train' | 'val' | 'test' | 'demo' from configs/splits.yaml."""
    s = cfg("splits")
    return [f"{sc}_s{seed}" for sc in s["scenarios"] for seed in s[f"{split}_seeds"]]
