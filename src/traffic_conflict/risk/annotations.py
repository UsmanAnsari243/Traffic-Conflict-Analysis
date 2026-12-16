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
        return {
            "valid": None,
            "status": "not_evaluated",
            "reason": "no_trajectory_rows",
            "rows": 0,
            "tracks": 0,
            "duplicate_rows": None,
            "non_monotonic_timestamps": None,
            "impossible_speed_rows": None,
            "impossible_accel_rows": None,
            "non_finite_rows": None,
            "class_distribution": {},
            "checked_checks": [],
            "issues": ["empty_dataframe"],
        }

    issues: list[str] = []
    checked_checks: list[str] = []
    cols = set(df.columns)
    n = len(df)

    dup_count: int | None = None
    if {"scene_id", "track_id", "frame"} <= cols:
        checked_checks.append("duplicate_track_frames")
        dup_count = int(df.duplicated(subset=["scene_id", "track_id", "frame"]).sum())
    elif {"track_id", "frame"} <= cols:
        checked_checks.append("duplicate_track_frames")
        dup_count = int(df.duplicated(subset=["track_id", "frame"]).sum())
    if dup_count is not None and dup_count > 0:
        issues.append(f"duplicate_track_frames:{dup_count}")

    non_mono: int | None = None
    if {"track_id", "t"} <= cols:
        t_num = pd.to_numeric(df["t"], errors="coerce")
        if t_num.notna().any():
            checked_checks.append("monotonic_timestamps")
            work_t = df.assign(_t_audit=t_num)
            dt = work_t.groupby("track_id", sort=False)["_t_audit"].diff()
            non_mono = int((dt.notna() & (dt < -1e-6)).sum())
            if non_mono > 0:
                issues.append(f"non_monotonic_timestamps:{non_mono}")

    impossible_speed: int | None = None
    if "speed" in cols:
        spd = pd.to_numeric(df["speed"], errors="coerce")
        if spd.notna().any():
            checked_checks.append("kinematics_speed")
            impossible_speed = int((spd > 55.0).sum() + (spd < -0.1).sum())
            if impossible_speed > 0:
                issues.append(f"impossible_speed_rows:{impossible_speed}")

    impossible_accel: int | None = None
    if "accel" in cols:
        acc = pd.to_numeric(df["accel"], errors="coerce")
        if acc.notna().any():
            checked_checks.append("kinematics_accel")
            impossible_accel = int((acc.abs() > 18.0).sum())
            if impossible_accel > 0:
                issues.append(f"impossible_accel_rows:{impossible_accel}")

    kinematic_cols = [c for c in ("x", "y", "vx", "vy", "t", "speed", "accel") if c in cols]
    non_finite_rows: int | None = None
    if kinematic_cols:
        checked_checks.append("finite_kinematics")
        bad_mask = np.zeros(n, dtype=bool)
        for col in kinematic_cols:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            bad_mask |= ~np.isfinite(vals)
        non_finite_rows = int(bad_mask.sum())
        if non_finite_rows > 0:
            issues.append(f"non_finite_rows:{non_finite_rows}")

    cls_dist: dict[str, int] = {}
    if "cls" in cols:
        cls_dist = {str(k): int(v) for k, v in df["cls"].astype(str).value_counts().items()}

    if not checked_checks:
        status = "not_evaluated"
        valid: bool | None = None
    elif len(checked_checks) < 4:
        status = "partial"
        valid = len(issues) == 0
    else:
        status = "evaluated"
        valid = len(issues) == 0

    return {
        "valid": valid,
        "status": status,
        "reason": "insufficient_trajectory_columns" if not checked_checks else None,
        "rows": n,
        "tracks": int(df["track_id"].nunique()) if "track_id" in cols else None,
        "duplicate_rows": dup_count,
        "non_monotonic_timestamps": non_mono,
        "impossible_speed_rows": impossible_speed,
        "impossible_accel_rows": impossible_accel,
        "non_finite_rows": non_finite_rows,
        "class_distribution": cls_dist,
        "checked_checks": checked_checks,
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
