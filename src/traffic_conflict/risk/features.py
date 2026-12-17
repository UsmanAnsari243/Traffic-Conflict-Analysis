"""Builds pairwise features: relative speed, distance, trajectory intersection, braking, lane change, road context."""
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.path import Path as Polygon

from ..metrics.fast_ops import (
    compute_pair_slopes_arrays,
    future_min_ttc_arrays,
    is_vru_mask,
    psd_2d_vec,
)
from ..metrics.ttc import COMFORTABLE_DECEL_MPS2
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

    t_vals = (
        f["t"].to_numpy(dtype=np.float64, copy=False)
        if "t" in f.columns
        else f["frame"].to_numpy(dtype=np.float64, copy=False) * 0.1
    )
    ttc_cap = f["ttc_capped"].to_numpy(dtype=np.float64, copy=False) if "ttc_capped" in f.columns else None
    closing_sp = f["closing_speed"].to_numpy(dtype=np.float64, copy=False) if "closing_speed" in f.columns else None

    dttc_arr, closing_arr = compute_pair_slopes_arrays(
        np.asarray(f["scene_id"].to_numpy(), dtype=object),
        np.asarray(f["pair_id"].to_numpy(), dtype=object),
        t_vals,
        ttc_cap,
        closing_sp,
    )
    return (
        pd.Series(dttc_arr, index=f.index, dtype=float) if ttc_cap is not None else zeros,
        pd.Series(closing_arr, index=f.index, dtype=float) if closing_sp is not None else zeros,
    )


def ensure_feature_columns(df: pd.DataFrame, cols: list[str] | None = None, *, copy: bool = True) -> pd.DataFrame:
    """Ensure all requested feature columns exist on `df` (computing extended SOTA / temporal features safely)."""
    target = list(cols) if cols is not None else EXTENDED_FEATURES
    if set(target) <= set(df.columns):
        return df

    f = df.copy() if copy else df
    m = len(f)
    cols_set = set(f.columns)
    updates: dict[str, Any] = {}

    def _col(name: str) -> Any:
        return updates[name] if name in updates else f[name].to_numpy(dtype=np.float64, copy=False)

    if "ttc_capped" not in cols_set and "ttc_capped" in target:
        updates["ttc_capped"] = np.minimum(f["ttc"].to_numpy(dtype=np.float64, copy=False), 10.0) if "ttc" in cols_set else 10.0
    if "abs_lat" not in cols_set and "abs_lat" in target:
        updates["abs_lat"] = np.abs(f["lat"].to_numpy(dtype=np.float64, copy=False)) if "lat" in cols_set else 0.0
    if "speed_max" not in cols_set and "speed_max" in target:
        if {"speed_a", "speed_b"} <= cols_set:
            updates["speed_max"] = np.maximum(
                f["speed_a"].to_numpy(dtype=np.float64, copy=False),
                f["speed_b"].to_numpy(dtype=np.float64, copy=False),
            )
        else:
            updates["speed_max"] = 0.0
    if "in_zone" not in cols_set and "in_zone" in target:
        updates["in_zone"] = 0

    if "ttc_obb_capped" not in cols_set and "ttc_obb_capped" in target:
        if "ttc_obb" in cols_set:
            updates["ttc_obb_capped"] = np.minimum(f["ttc_obb"].to_numpy(dtype=np.float64, copy=False), 10.0)
        elif "ttc_capped" in updates or "ttc_capped" in cols_set:
            updates["ttc_obb_capped"] = _col("ttc_capped")
        else:
            updates["ttc_obb_capped"] = 10.0

    rad = f["collision_radius"].to_numpy(dtype=np.float64, copy=False) if "collision_radius" in cols_set else 2.5
    if "drac" not in cols_set and "drac" in target:
        if {"closing_speed", "distance"} <= cols_set and m:
            closing = f["closing_speed"].to_numpy(dtype=np.float64, copy=False)
            d_eff = np.maximum(f["distance"].to_numpy(dtype=np.float64, copy=False) - rad, 0.25)
            updates["drac"] = np.where(closing > 0.2, (np.maximum(closing, 0.0) ** 2) / (2.0 * d_eff), 0.0)
        else:
            updates["drac"] = 0.0

    if "psd" not in cols_set and "psd" in target:
        if {"closing_speed", "distance"} <= cols_set and m:
            updates["psd"] = psd_2d_vec(
                f["distance"].to_numpy(dtype=np.float64, copy=False),
                f["closing_speed"].to_numpy(dtype=np.float64, copy=False),
                radius=rad,
                decel_mps2=COMFORTABLE_DECEL_MPS2,
            )
        else:
            updates["psd"] = 99.0

    if "vru_involved" not in cols_set and "vru_involved" in target:
        if {"cls_a", "cls_b"} <= cols_set and m:
            updates["vru_involved"] = is_vru_mask(f["cls_a"].to_numpy(), f["cls_b"].to_numpy())
        else:
            updates["vru_involved"] = 0
    elif "vru_involved" in cols_set:
        updates["vru_involved"] = f["vru_involved"].astype(int)

    if "accel_min" not in cols_set and "accel_min" in target:
        if {"accel_a", "accel_b"} <= cols_set and m:
            updates["accel_min"] = np.minimum(
                f["accel_a"].to_numpy(dtype=np.float64, copy=False),
                f["accel_b"].to_numpy(dtype=np.float64, copy=False),
            )
        elif "max_decel" in cols_set:
            updates["accel_min"] = -f["max_decel"].to_numpy(dtype=np.float64, copy=False)
        else:
            updates["accel_min"] = 0.0

    if ("dttc_dt" not in cols_set and "dttc_dt" in target) or ("closing_trend" not in cols_set and "closing_trend" in target):
        if m > 1 and {"scene_id", "pair_id"} <= cols_set and ("t" in cols_set or "frame" in cols_set):
            t_vals = (
                f["t"].to_numpy(dtype=np.float64, copy=False)
                if "t" in cols_set
                else f["frame"].to_numpy(dtype=np.float64, copy=False) * 0.1
            )
            ttc_cap = _col("ttc_capped") if ("ttc_capped" in updates or "ttc_capped" in cols_set) else None
            closing_sp = f["closing_speed"].to_numpy(dtype=np.float64, copy=False) if "closing_speed" in cols_set else None
            dttc_arr, closing_arr = compute_pair_slopes_arrays(
                np.asarray(f["scene_id"].to_numpy(), dtype=object),
                np.asarray(f["pair_id"].to_numpy(), dtype=object),
                t_vals,
                ttc_cap,
                closing_sp,
            )
            if "dttc_dt" not in cols_set:
                updates["dttc_dt"] = dttc_arr if ttc_cap is not None else 0.0
            if "closing_trend" not in cols_set:
                updates["closing_trend"] = closing_arr if closing_sp is not None else 0.0
        else:
            if "dttc_dt" not in cols_set:
                updates["dttc_dt"] = 0.0
            if "closing_trend" not in cols_set:
                updates["closing_trend"] = 0.0

    for col in target:
        if col not in cols_set and col not in updates:
            updates[col] = 0.0
    if updates:
        if copy:
            f = f.assign(**updates)
        else:
            for k, v in updates.items():
                f[k] = v
    return f


def feature_semantics_report(df: pd.DataFrame | None, *, has_zone_polygon: bool) -> dict[str, Any]:
    """Summarize train-vs-video feature semantics (SCI-1) for manifests and audit reports."""
    row_count = len(df) if df is not None else 0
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
    f["ttc_capped"] = np.minimum(f["ttc"].to_numpy(dtype=np.float64, copy=False), 10.0)
    f["abs_lat"] = np.abs(f["lat"].to_numpy(dtype=np.float64, copy=False))
    f["speed_max"] = np.maximum(
        f["speed_a"].to_numpy(dtype=np.float64, copy=False),
        f["speed_b"].to_numpy(dtype=np.float64, copy=False),
    )
    use_poly = zone_mode == "polygon" and zone_polygon is not None and len(zone_polygon) > 0
    if use_poly:
        mid = np.c_[
            0.5 * (f["x_a"].to_numpy(dtype=np.float64, copy=False) + f["x_b"].to_numpy(dtype=np.float64, copy=False)),
            0.5 * (f["y_a"].to_numpy(dtype=np.float64, copy=False) + f["y_b"].to_numpy(dtype=np.float64, copy=False)),
        ]
        f["in_zone"] = _in_zone(mid, zone_polygon).astype(int)
    elif {"heading_diff", "closing_speed"} <= set(f.columns):
        # Infer genuine intersecting-trajectory crossing conflict zone dynamically when no polygon is supplied:
        # requires crossing angle 35° <= heading_diff <= 145°, converging approach paths, and ttc_2d < 4.5s
        miss = f["miss_distance"].to_numpy(dtype=np.float64, copy=False) if "miss_distance" in f.columns else np.zeros(len(f), dtype=np.float64)
        ttc_ref = (
            f["ttc_2d"].to_numpy(dtype=np.float64, copy=False)
            if "ttc_2d" in f.columns
            else (f["ttc"].to_numpy(dtype=np.float64, copy=False) if "ttc" in f.columns else np.full(len(f), np.inf, dtype=np.float64))
        )
        hd = f["heading_diff"].to_numpy(dtype=np.float64, copy=False)
        cs = f["closing_speed"].to_numpy(dtype=np.float64, copy=False)
        f["in_zone"] = ((hd >= 35.0) & (hd <= 145.0) & (cs > 1.0) & (miss < 4.5) & (ttc_ref < 4.5)).astype(int)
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
    if m > 1 and n >= 1:
        sc = f["scene_id"].to_numpy()
        pid = f["pair_id"].to_numpy()
        boundary = np.empty(m, dtype=np.int8)
        boundary[0] = 0
        boundary[1:] = (sc[1:] != sc[:-1]) | (pid[1:] != pid[:-1])
        gid = np.cumsum(boundary, dtype=np.int32)
        t_arr = f["t"].to_numpy(dtype=np.float64, copy=False)
        ttc_arr = f["ttc"].to_numpy(dtype=np.float64, copy=False)
        fut = future_min_ttc_arrays(gid, t_arr, ttc_arr, n, float(horizon_s))
    else:
        fut = np.full(m, np.inf, dtype=np.float64)
    f["future_min_ttc"] = fut
    f["label"] = (fut < ttc_threshold).astype(int)
    return f
