"""Dataset quality audits and real-world trajectory/conflict annotation ingestion."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def audit_trajectory_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Detect invalid timestamps, duplicate rows, impossible kinematics, and class imbalance."""
    if df is None or df.empty:
        return {"valid": False, "rows": 0, "issues": ["empty_dataframe"]}

    issues: list[str] = []
    n = len(df)
    dup_count = 0
    if {"scene_id", "track_id", "frame"} <= set(df.columns):
        dup_count = int(df.duplicated(subset=["scene_id", "track_id", "frame"]).sum())
    elif {"track_id", "frame"} <= set(df.columns):
        dup_count = int(df.duplicated(subset=["track_id", "frame"]).sum())
    if dup_count > 0:
        issues.append(f"duplicate_track_frames:{dup_count}")

    non_mono = 0
    if {"track_id", "t"} <= set(df.columns):
        dt = df.groupby("track_id", sort=False)["t"].diff()
        non_mono = int((dt.notna() & (dt < -1e-6)).sum())
        if non_mono > 0:
            issues.append(f"non_monotonic_timestamps:{non_mono}")

    impossible_speed = 0
    if "speed" in df.columns:
        spd = pd.to_numeric(df["speed"], errors="coerce")
        impossible_speed = int((spd > 55.0).sum() + (spd < -0.1).sum())
        if impossible_speed > 0:
            issues.append(f"impossible_speed_rows:{impossible_speed}")

    impossible_accel = 0
    if "accel" in df.columns:
        acc = pd.to_numeric(df["accel"], errors="coerce")
        impossible_accel = int((acc.abs() > 18.0).sum())
        if impossible_accel > 0:
            issues.append(f"impossible_accel_rows:{impossible_accel}")

    cls_dist = {}
    if "cls" in df.columns:
        cls_dist = {str(k): int(v) for k, v in df["cls"].astype(str).value_counts().items()}

    return {
        "valid": len(issues) == 0,
        "rows": int(n),
        "tracks": int(df["track_id"].nunique()) if "track_id" in df.columns else 0,
        "duplicate_rows": dup_count,
        "non_monotonic_timestamps": non_mono,
        "impossible_speed_rows": impossible_speed,
        "impossible_accel_rows": impossible_accel,
        "class_distribution": cls_dist,
        "issues": issues,
    }


def load_conflict_annotations(path: str | Path) -> pd.DataFrame:
    """Load validated JSON or CSV near-miss/signal-violation annotations into standard schema.

    Canonical columns: scene_id, track_id_a, track_id_b, t_start, t_end, conflict_type, severity, label_source.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Annotation file not found: {p}")
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        rows = raw.get("annotations", raw) if isinstance(raw, dict) else raw
        df = pd.DataFrame(rows)
    else:
        df = pd.read_csv(p)

    required = {"track_id_a", "track_id_b", "conflict_type"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Annotation schema missing required columns: {missing}")

    if "scene_id" not in df.columns:
        df["scene_id"] = p.stem
    if "t_start" not in df.columns and "t_crit" in df.columns:
        df["t_start"] = df["t_crit"].astype(float) - 1.0
        df["t_end"] = df["t_crit"].astype(float)
    for c in ("t_start", "t_end"):
        if c not in df.columns:
            df[c] = 0.0
    if "severity" not in df.columns:
        df["severity"] = "medium"
    if "label_source" not in df.columns:
        df["label_source"] = "manual_annotation"
    return df
