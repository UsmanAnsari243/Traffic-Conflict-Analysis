"""Builds pairwise features: relative speed, distance, trajectory intersection, braking, lane change, road context."""
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.path import Path as Polygon

from ..utils.config import get

FEATURES = ["distance", "rel_speed", "closing_speed", "ttc_capped", "heading_diff",
            "lateral_closing", "abs_lat", "max_decel", "speed_max", "density", "in_zone"]

EXTENDED_FEATURES = FEATURES + [
    "ttc_obb_capped",
    "drac",
    "psd",
    "vru_involved",
    "dttc_dt",
    "accel_min",
    "closing_trend",
]

_VRU_CLASSES = frozenset({"person", "bicycle", "motorcycle"})


def _in_zone(mid: np.ndarray, zone) -> np.ndarray:
    """zone: one polygon [(x, y), ...] or a list of polygons (a network with several junctions)."""
    polys = zone if isinstance(zone[0][0], (list, tuple)) else [zone]
    inside = np.zeros(len(mid), dtype=bool)
    for poly in polys:
        inside |= Polygon(poly).contains_points(mid)
    return inside


def _compute_pair_slopes(f: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Rolling pair temporal slopes (dttc/dt and d(closing_speed)/dt) grouped by (scene_id, pair_id)."""
    zeros = pd.Series(0.0, index=f.index, dtype=float)
    m = len(f)
    if m <= 1 or not ({"scene_id", "pair_id"} <= set(f.columns)):
        return zeros, zeros

    order_col = "t" if "t" in f.columns else ("frame" if "frame" in f.columns else None)
    if order_col is None:
        return zeros, zeros

    sub_cols = ["scene_id", "pair_id", order_col]
    for c in ("t", "ttc_capped", "closing_speed"):
        if c in f.columns and c not in sub_cols:
            sub_cols.append(c)

    work = f[sub_cols].copy()
    work["_pos"] = np.arange(m, dtype=np.intp)
    work = work.sort_values(["scene_id", "pair_id", order_col], kind="mergesort")
    pos = work["_pos"].to_numpy()
    sc = work["scene_id"].to_numpy()
    pid = work["pair_id"].to_numpy()
    boundary = np.empty(m, dtype=np.int8)
    boundary[0] = 0
    boundary[1:] = (sc[1:] != sc[:-1]) | (pid[1:] != pid[:-1])
    gid = np.cumsum(boundary, dtype=np.int32)
    t_vals = work["t"].to_numpy(dtype=np.float64) if "t" in work.columns else work["frame"].to_numpy(dtype=np.float64) * 0.1

    def _slope(vals: np.ndarray, lo: float, hi: float) -> pd.Series:
        res = np.zeros(m, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            if m > 1:
                dt1 = t_vals[1:] - t_vals[:-1]
                ok1 = (gid[1:] == gid[:-1]) & (dt1 > 1e-4) & (dt1 <= 0.5)
                d1 = np.where(ok1, (vals[1:] - vals[:-1]) / np.where(ok1, dt1, 1.0), 0.0)
                res[1:] = np.where(ok1, d1, 0.0)
            if m > 3:
                dt3 = t_vals[3:] - t_vals[:-3]
                ok3 = (gid[3:] == gid[:-3]) & (dt3 > 1e-4) & (dt3 <= 1.2)
                d3 = np.where(ok3, (vals[3:] - vals[:-3]) / np.where(ok3, dt3, 1.0), res[3:])
                res[3:] = np.where(ok3, d3, res[3:])
        res = np.clip(np.nan_to_num(res, nan=0.0, posinf=hi, neginf=lo), lo, hi)
        out = np.zeros(m, dtype=np.float64)
        out[pos] = res
        return pd.Series(out, index=f.index, dtype=float)

    dttc = _slope(work["ttc_capped"].to_numpy(dtype=np.float64), -10.0, 10.0) if "ttc_capped" in work.columns else zeros
    closing_tr = _slope(work["closing_speed"].to_numpy(dtype=np.float64), -20.0, 20.0) if "closing_speed" in work.columns else zeros
    return dttc, closing_tr


def ensure_feature_columns(df: pd.DataFrame, cols: list[str] | None = None, *, copy: bool = True) -> pd.DataFrame:
    """Ensure all requested feature columns exist on `df` (computing extended SOTA / temporal features safely)."""
    target = list(cols) if cols is not None else EXTENDED_FEATURES
    if set(target) <= set(df.columns):
        return df

    f = df.copy() if copy else df
    if "ttc_capped" not in f.columns and "ttc_capped" in target:
        f["ttc_capped"] = f["ttc"].clip(upper=10.0) if "ttc" in f.columns else 10.0
    if "abs_lat" not in f.columns and "abs_lat" in target:
        f["abs_lat"] = f["lat"].abs() if "lat" in f.columns else 0.0
    if "speed_max" not in f.columns and "speed_max" in target:
        f["speed_max"] = np.maximum(f["speed_a"], f["speed_b"]) if {"speed_a", "speed_b"} <= set(f.columns) else 0.0
    if "in_zone" not in f.columns and "in_zone" in target:
        f["in_zone"] = 0

    if "ttc_obb_capped" not in f.columns and "ttc_obb_capped" in target:
        if "ttc_obb" in f.columns:
            f["ttc_obb_capped"] = f["ttc_obb"].clip(upper=10.0)
        else:
            f["ttc_obb_capped"] = f["ttc_capped"] if "ttc_capped" in f.columns else 10.0

    rad = f["collision_radius"].to_numpy(dtype=float) if "collision_radius" in f.columns else 2.5
    if "drac" not in f.columns and "drac" in target:
        if {"closing_speed", "distance"} <= set(f.columns) and len(f):
            closing = f["closing_speed"].to_numpy(dtype=float)
            d_eff = np.maximum(f["distance"].to_numpy(dtype=float) - rad, 0.25)
            f["drac"] = np.where(closing > 0.2, (np.maximum(closing, 0.0) ** 2) / (2.0 * d_eff), 0.0)
        else:
            f["drac"] = 0.0

    if "psd" not in f.columns and "psd" in target:
        if {"closing_speed", "distance"} <= set(f.columns) and len(f):
            closing = np.maximum(f["closing_speed"].to_numpy(dtype=float), 0.0)
            dist = np.maximum(f["distance"].to_numpy(dtype=float) - rad, 0.1)
            stopping_dist = (closing ** 2) / (2.0 * 3.4)
            f["psd"] = np.round(np.clip(np.where(closing > 0.5, dist / np.maximum(stopping_dist, 0.2), 99.0), 0.0, 99.0), 3)
        else:
            f["psd"] = 99.0

    if "vru_involved" not in f.columns and "vru_involved" in target:
        if {"cls_a", "cls_b"} <= set(f.columns) and len(f):
            ca = f["cls_a"].astype(str).str.lower().isin(_VRU_CLASSES)
            cb = f["cls_b"].astype(str).str.lower().isin(_VRU_CLASSES)
            f["vru_involved"] = (ca | cb).astype(int)
        else:
            f["vru_involved"] = 0
    elif "vru_involved" in f.columns:
        f["vru_involved"] = f["vru_involved"].astype(int)

    if "accel_min" not in f.columns and "accel_min" in target:
        if {"accel_a", "accel_b"} <= set(f.columns) and len(f):
            f["accel_min"] = np.minimum(f["accel_a"].to_numpy(dtype=float), f["accel_b"].to_numpy(dtype=float))
        elif "max_decel" in f.columns:
            f["accel_min"] = -f["max_decel"].to_numpy(dtype=float)
        else:
            f["accel_min"] = 0.0

    if ("dttc_dt" not in f.columns and "dttc_dt" in target) or ("closing_trend" not in f.columns and "closing_trend" in target):
        dttc_dt, closing_trend = _compute_pair_slopes(f)
        if "dttc_dt" not in f.columns:
            f["dttc_dt"] = dttc_dt
        if "closing_trend" not in f.columns:
            f["closing_trend"] = closing_trend

    for col in target:
        if col not in f.columns:
            f[col] = 0.0
    return f


def feature_semantics_report(df: pd.DataFrame | None, *, has_zone_polygon: bool) -> dict[str, Any]:
    """Summarize train-vs-video feature semantics (SCI-1) for manifests and audit reports."""
    row_count = int(len(df)) if df is not None else 0
    density_min: float | None = None
    density_max: float | None = None
    if df is not None and not df.empty and "density" in df.columns:
        dens = pd.to_numeric(df["density"], errors="coerce").to_numpy(dtype=float)
        finite = dens[np.isfinite(dens)]
        if len(finite):
            density_min = float(np.min(finite))
            density_max = float(np.max(finite))
    return {
        "in_zone_source": "polygon" if has_zone_polygon else "kinematic_proxy",
        "density_semantics": "raw_frame_pair_count",
        "density_min": density_min,
        "density_max": density_max,
        "row_count": row_count,
    }


def add_features(pairs: pd.DataFrame, zone_polygon=None, *, zone_mode: str = "polygon") -> pd.DataFrame:
    """zone_polygon: polygon (or list of polygons) in metres outlining junctions / merge areas (road context).

    zone_mode: ``"polygon"`` (use ``zone_polygon`` when supplied, else kinematic proxy) or ``"kinematic_proxy"``
    (ignore any polygon and derive ``in_zone`` from crossing-trajectory kinematics).
    """
    if zone_mode not in ("polygon", "kinematic_proxy"):
        raise ValueError(f"Unsupported zone_mode {zone_mode!r}; expected 'polygon' or 'kinematic_proxy'")
    f = pairs.copy()
    f["ttc_capped"] = f["ttc"].clip(upper=10.0)          # inf -> 10 s so models can use it
    f["abs_lat"] = f["lat"].abs()
    f["speed_max"] = np.maximum(f.speed_a, f.speed_b)
    use_poly = zone_mode == "polygon" and zone_polygon is not None and len(zone_polygon) > 0
    if use_poly:
        mid = np.c_[(f.x_a + f.x_b) / 2, (f.y_a + f.y_b) / 2]
        f["in_zone"] = _in_zone(mid, zone_polygon).astype(int)
    elif {"heading_diff", "closing_speed"} <= set(f.columns):
        # Infer genuine intersecting-trajectory crossing conflict zone dynamically when no polygon is supplied:
        # requires crossing angle 35° <= heading_diff <= 145°, converging approach paths, and ttc_2d < 4.5s
        miss = f["miss_distance"].to_numpy(dtype=float) if "miss_distance" in f.columns else np.zeros(len(f), dtype=float)
        ttc_ref = (
            f["ttc_2d"].to_numpy(dtype=float)
            if "ttc_2d" in f.columns
            else (f["ttc"].to_numpy(dtype=float) if "ttc" in f.columns else np.full(len(f), np.inf, dtype=float))
        )
        f["in_zone"] = (
            (f["heading_diff"] >= 35.0)
            & (f["heading_diff"] <= 145.0)
            & (f["closing_speed"] > 1.0)
            & (miss < 4.5)
            & (ttc_ref < 4.5)
        ).astype(int)
    else:
        f["in_zone"] = 0
    return ensure_feature_columns(f, EXTENDED_FEATURES, copy=False)


def add_future_label(f: pd.DataFrame, horizon_s: float | None = None, hz: float | None = None,
                     ttc_threshold: float | None = None) -> pd.DataFrame:
    """label = 1 if this pair's TTC drops below the threshold within the NEXT `horizon_s` seconds.

    Uses only the future, so the model has to predict, not copy today's TTC.
    """
    horizon_s = horizon_s or get("risk", "label", "horizon_s", default=2.0)
    hz = hz or get("risk", "label", "hz", default=10.0)
    ttc_threshold = ttc_threshold or get("risk", "label", "ttc_threshold_s", default=1.5)
    n = int(horizon_s * hz)
    f = f.sort_values(["scene_id", "pair_id", "frame"], kind="mergesort").copy()
    if "t" not in f:
        f["t"] = f["frame"] / hz

    m = len(f)
    fut = np.full(m, np.inf, dtype=np.float64)
    if m > 1 and n >= 1:
        sc = f["scene_id"].to_numpy()
        pid = f["pair_id"].to_numpy()
        boundary = np.empty(m, dtype=np.int8)
        boundary[0] = 0
        boundary[1:] = (sc[1:] != sc[:-1]) | (pid[1:] != pid[:-1])
        gid = np.cumsum(boundary, dtype=np.int32)
        t_arr = f["t"].to_numpy(dtype=np.float64, copy=False)
        ttc_arr = f["ttc"].to_numpy(dtype=np.float64, copy=False)
        for k in range(1, min(n, m - 1) + 1):       # look k rows ahead, only within same pair and horizon
            same = gid[:-k] == gid[k:]
            within = (t_arr[k:] - t_arr[:-k]) <= horizon_s + 1e-6
            better = same & within & (ttc_arr[k:] < fut[:-k])
            if np.any(better):
                fut[:-k][better] = ttc_arr[k:][better]
    f["future_min_ttc"] = fut
    f["label"] = (fut < ttc_threshold).astype(int)
    return f
