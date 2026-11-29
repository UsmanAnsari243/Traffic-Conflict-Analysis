"""Conflict type labels and the classifier that assigns them (including VRU subtypes and physical validity gates)."""
from __future__ import annotations

import numpy as np
import pandas as pd

CONFLICT_TYPES = [
    "safe",
    "rear_end",
    "unsafe_lane_merge",
    "crossing",
    "head_on",
]

VRU_CLASSES = frozenset({"person", "bicycle", "motorcycle"})
VRU_CONFLICT_SUBTYPES = [
    "vru_crossing",
    "vru_right_hook",
    "vru_merge",
    "vru_rear_end",
    "vru_head_on",
]

_LEAD_OR_STATIONARY_REGIMES = frozenset({
    "same_speed_lead",
    "slower_lead",
    "faster_lead",
    "stationary_world",
    "parked",
})


def _is_stationary_or_lead_ahead(f: pd.DataFrame) -> np.ndarray:
    """Detect when one participant is stationary/parked or a same-lane lead object ahead (rear_end, NOT head_on)."""
    n = len(f)
    lead_mask = np.zeros(n, dtype=bool)

    for col in ("motion_regime", "motion_regime_a", "motion_regime_b"):
        if col in f.columns:
            lead_mask |= f[col].astype(str).str.lower().isin(_LEAD_OR_STATIONARY_REGIMES).to_numpy()

    for col in ("parked", "parked_a", "parked_b"):
        if col in f.columns:
            lead_mask |= f[col].astype(bool).to_numpy()

    if {"speed_a", "speed_b"} <= set(f.columns):
        sa = f["speed_a"].to_numpy(dtype=float)
        sb = f["speed_b"].to_numpy(dtype=float)
        # If one vehicle is stationary (< 0.45 m/s), its atan2 heading is noisy and cannot be a head-on oncoming driver
        one_stationary = (sa < 0.45) | (sb < 0.45)
        abs_lat = f["abs_lat"].to_numpy(dtype=float) if "abs_lat" in f.columns else (
            np.abs(f["lat"].to_numpy(dtype=float)) if "lat" in f.columns else np.zeros(n)
        )
        in_lane_stationary = one_stationary & (abs_lat < 2.2)
        lead_mask |= in_lane_stationary

    return lead_mask


def _is_invalid_or_diverging(f: pd.DataFrame, *, strict_event: bool = False) -> np.ndarray:
    """Detect pairs on separated opposing carriageways, horizon-compressed artifacts, or diverging trajectories."""
    n = len(f)
    invalid = np.zeros(n, dtype=bool)

    if "carriageway_separated" in f.columns:
        invalid |= f["carriageway_separated"].astype(bool).to_numpy()

    if "pair_validity" in f.columns:
        pv = f["pair_validity"].astype(str).to_numpy()
        invalid |= np.isin(
            pv,
            [
                "opposing_carriageway_separated",
                "horizon_compressed",
                "parked_non_collision",
                "geometrically_inconsistent",
            ],
        )

    if not strict_event and "closing_speed" in f.columns:
        cs = f["closing_speed"].to_numpy(dtype=float)
        dist = f["distance"].to_numpy(dtype=float) if "distance" in f.columns else np.full(n, 10.0)
        rad = f["collision_radius"].to_numpy(dtype=float) if "collision_radius" in f.columns else np.full(n, 2.5)
        invalid |= (cs <= 0.3) & (dist > rad)

    return invalid


def _base_kind(f: pd.DataFrame, risk_col: str, risk_threshold: float) -> np.ndarray:
    hd = f["heading_diff"].to_numpy(dtype=float)
    abs_lat = f["abs_lat"].to_numpy(dtype=float) if "abs_lat" in f.columns else (
        np.abs(f["lat"].to_numpy(dtype=float)) if "lat" in f.columns else np.zeros(len(f))
    )
    lat_c = f["lateral_closing"].to_numpy(dtype=float) if "lateral_closing" in f.columns else np.zeros(len(f))
    risk_vals = f[risk_col].to_numpy(dtype=float) if risk_col in f.columns else np.zeros(len(f))

    lead_or_stat = _is_stationary_or_lead_ahead(f)
    is_event_context = risk_vals >= risk_threshold
    invalid_or_div = _is_invalid_or_diverging(f, strict_event=bool(len(f) and is_event_context.all()))

    same_dir = (hd < 45) | lead_or_stat
    has_lc = (f["lane_change"].to_numpy(dtype=float) > 0) if "lane_change" in f.columns else False
    merge = (
        (same_dir & (((abs_lat > 1.2) & (lat_c > 0.25))
                     | (has_lc & (abs_lat > 0.7) & (lat_c > 0.1))))
        | (has_lc & (hd < 60) & (lat_c > 0.25))
    )

    head_on_cond = (hd >= 135) & (~lead_or_stat) & (~invalid_or_div)
    crossing_cond = (hd >= 45) & (~lead_or_stat) & (~invalid_or_div)

    return np.select(
        [
            (risk_vals < risk_threshold) | invalid_or_div,
            head_on_cond,
            merge,
            crossing_cond,
        ],
        ["safe", "head_on", "unsafe_lane_merge", "crossing"],
        default="rear_end",
    )


def _vru_mask(f: pd.DataFrame) -> np.ndarray:
    if "vru_involved" in f.columns:
        return f["vru_involved"].astype(bool).to_numpy()
    if {"cls_a", "cls_b"} <= set(f.columns):
        ca = f["cls_a"].astype(str).str.lower().isin(VRU_CLASSES)
        cb = f["cls_b"].astype(str).str.lower().isin(VRU_CLASSES)
        return (ca | cb).to_numpy()
    return np.zeros(len(f), dtype=bool)


def classify_subtype(f: pd.DataFrame, risk_col: str = "risk", risk_threshold: float = 60) -> pd.Series:
    """Return granular conflict subtype (e.g. vru_crossing, vru_right_hook, vru_merge when VRUs are involved)."""
    if f.empty:
        return pd.Series([], index=f.index, dtype=object)
    base = _base_kind(f, risk_col, risk_threshold)
    vru = _vru_mask(f)
    if not vru.any():
        return pd.Series(base, index=f.index)

    hd = f["heading_diff"].to_numpy(dtype=float)
    lat_c = f["lateral_closing"].to_numpy(dtype=float) if "lateral_closing" in f.columns else np.zeros(len(f))
    abs_lat = f["abs_lat"].to_numpy(dtype=float) if "abs_lat" in f.columns else np.zeros(len(f))

    # Turning vehicle hooking laterally across a parallel/angled cyclist or pedestrian
    right_hook = (
        vru
        & (base != "safe")
        & (
            ((base == "crossing") & (hd <= 115.0) & (abs_lat < 4.5) & (lat_c > 0.4))
            | ((base == "unsafe_lane_merge") & (hd >= 15.0) & (lat_c > 0.4))
        )
    )
    vru_map = {
        "crossing": "vru_crossing",
        "unsafe_lane_merge": "vru_merge",
        "rear_end": "vru_rear_end",
        "head_on": "vru_head_on",
        "safe": "safe",
    }
    sub = np.where(
        right_hook,
        "vru_right_hook",
        np.where(vru, [vru_map.get(str(k), str(k)) for k in base], base),
    )
    return pd.Series(sub, index=f.index)


def classify(f: pd.DataFrame, risk_col: str = "risk", risk_threshold: float = 60,
             include_vru: bool = True) -> pd.Series:
    """Geometry rules on the pair at its riskiest moment.

    Preserves base CONFLICT_TYPES when no VRU class metadata is present (or include_vru=False),
    and classifies VRU encounters into vru_crossing / vru_right_hook / vru_merge when VRUs are present.
    """
    if f.empty:
        return pd.Series([], index=f.index, dtype=object)
    if include_vru and _vru_mask(f).any():
        return classify_subtype(f, risk_col, risk_threshold)
    return pd.Series(_base_kind(f, risk_col, risk_threshold), index=f.index)
