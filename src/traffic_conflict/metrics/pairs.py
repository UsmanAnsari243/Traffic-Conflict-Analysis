"""Builds pairwise interaction rows (one per pair per timestep) from trajectories with uncertainty propagation
and opposing-carriageway / horizon-compression geometric validity gates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .fast_ops import (
    candidate_pair_arrays,
    compute_pair_metrics_dict,
    map_class_dimensions,
)

# Pair states whose distance or motion could not be measured. Parked and opposing-carriageway pairs were
# measured and found not to be conflicts, so they are not listed.
UNMEASURABLE_PAIR_STATES = ("out_of_range", "geometrically_inconsistent", "horizon_compressed")

OPTIONAL_TRAJ_COLS = (
    "display_id",
    "range_m",
    "pos_sigma_m",
    "x_sigma_m",
    "y_sigma_m",
    "vel_sigma_mps",
    "pos_confidence",
    "vel_confidence",
    "measurement_validity",
    "near_horizon",
    "parked",
    "motion_regime",
    "x1",
    "y1",
    "x2",
    "y2",
)


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _candidate_pair_arrays(a: pd.DataFrame, max_dist: float):
    """Collect (ia, ib, dx, dy, distance) within each (scene_id, frame, t) without N^2 DataFrame explosion."""
    if len(a) < 2:
        empty_i = np.empty(0, dtype=np.intp)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, empty_f, empty_f, empty_f
    return candidate_pair_arrays(
        a["scene_id"].to_numpy(),
        a["frame"].to_numpy(),
        a["t"].to_numpy(),
        a["track_id"].to_numpy(),
        a["x"].to_numpy(dtype=np.float64, copy=False),
        a["y"].to_numpy(dtype=np.float64, copy=False),
        max_dist,
    )


def _bbox_iou_2d(p: pd.DataFrame) -> np.ndarray:
    """Compute 2D image bounding-box IoU when pixel coordinates x1/y1/x2/y2 are present."""
    req = {"x1_a", "y1_a", "x2_a", "y2_a", "x1_b", "y1_b", "x2_b", "y2_b"}
    if not (req <= set(p.columns)) or len(p) == 0:
        return np.zeros(len(p), dtype=float)
    x1a, y1a, x2a, y2a = (p[c].to_numpy(dtype=float) for c in ("x1_a", "y1_a", "x2_a", "y2_a"))
    x1b, y1b, x2b, y2b = (p[c].to_numpy(dtype=float) for c in ("x1_b", "y1_b", "x2_b", "y2_b"))
    ix1, iy1 = np.maximum(x1a, x1b), np.maximum(y1a, y1b)
    ix2, iy2 = np.minimum(x2a, x2b), np.minimum(y2a, y2b)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, x2a - x1a) * np.maximum(0.0, y2a - y1a)
    area_b = np.maximum(0.0, x2b - x1b) * np.maximum(0.0, y2b - y1b)
    union = np.maximum(area_a + area_b - inter, 1e-6)
    return np.where((area_a > 0) & (area_b > 0), inter / union, 0.0)


def build_pairs(traj: pd.DataFrame, max_dist: float = 30.0, radius: float = 2.5) -> pd.DataFrame:
    keep = ["scene_id", "frame", "t", "track_id", "x", "y", "vx", "vy", "speed", "accel", "heading"]
    has_lc = "lane_change" in traj.columns          # simulation only: SUMO knows the lanes, a video does not
    has_cls = "cls" in traj.columns
    opt_present = [c for c in OPTIONAL_TRAJ_COLS if c in traj.columns]
    extra = (["lane_change"] if has_lc else []) + (["cls"] if has_cls else []) + opt_present
    a = traj[keep + extra]
    # an empty table arrives with object dtype; numpy ufuncs (isinf, hypot) then fail
    float_cols = ("t", "x", "y", "vx", "vy", "speed", "accel", "heading")
    if len(a) == 0 or any(a[c].dtype == object for c in float_cols):
        a = a.astype({c: float for c in float_cols})
    if len(a) >= 2:
        sc_raw = a["scene_id"].to_numpy()
        fr_raw = a["frame"].to_numpy()
        tv_raw = a["t"].to_numpy(dtype=np.float64, copy=False)
        tid_raw = a["track_id"].to_numpy()
        single_group = (
            len(a) <= 256
            and bool(np.all(fr_raw[1:] == fr_raw[:-1]))
            and bool(np.all(sc_raw[1:] == sc_raw[:-1]))
            and (bool(np.all(tv_raw[1:] == tv_raw[:-1])) or bool(np.all(np.isnan(tv_raw))))
        )
        if single_group:
            if not bool(np.all(tid_raw[:-1] <= tid_raw[1:])):
                order = np.argsort(tid_raw, kind="mergesort")
                a = a.iloc[order].reset_index(drop=True)
        else:
            a = a.sort_values(["scene_id", "frame", "t", "track_id"], kind="mergesort").reset_index(drop=True)

    ia, ib, dx_all, dy_all, dist_all = _candidate_pair_arrays(a, max_dist)

    other_cols = [c for c in a.columns if c not in ("scene_id", "frame", "t")]
    data: dict[str, object] = {
        "scene_id": a["scene_id"].to_numpy()[ia],
        "frame": a["frame"].to_numpy()[ia],
        "t": a["t"].to_numpy(dtype=np.float64, copy=False)[ia],
    }
    for col in other_cols:
        arr = a[col].to_numpy()
        data[f"{col}_a"] = arr[ia]
        data[f"{col}_b"] = arr[ib]
    data["dx"] = dx_all
    data["dy"] = dy_all
    data["distance"] = dist_all

    if has_cls:
        len_vec, wid_vec = map_class_dimensions(a["cls"].to_numpy())
        len_a: np.ndarray | float = len_vec[ia]
        wid_a: np.ndarray | float = wid_vec[ia]
        len_b: np.ndarray | float = len_vec[ib]
        wid_b: np.ndarray | float = wid_vec[ib]
        pair_radius = np.minimum(float(radius), np.maximum(0.75, 0.5 * (wid_a + wid_b) * 1.15))
    else:
        len_a = len_b = 4.5
        wid_a = wid_b = 1.8
        pair_radius = np.full(len(dist_all), float(radius), dtype=np.float64)
    del a

    compute_pair_metrics_dict(
        data=data,
        dx=dx_all,
        dy=dy_all,
        dist=dist_all,
        len_a=len_a,
        wid_a=wid_a,
        len_b=len_b,
        wid_b=wid_b,
        pair_radius=pair_radius,
        has_cls=has_cls,
        has_lc=has_lc,
    )
    return pd.DataFrame(data)
