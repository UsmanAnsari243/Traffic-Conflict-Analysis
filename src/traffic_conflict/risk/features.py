"""Builds pairwise features: relative speed, distance, trajectory intersection, braking, lane change, road context."""
import numpy as np
import pandas as pd
from matplotlib.path import Path as Polygon

from ..utils.config import get

FEATURES = ["distance", "rel_speed", "closing_speed", "ttc_capped", "heading_diff",
            "lateral_closing", "abs_lat", "max_decel", "speed_max", "density", "in_zone"]


def _in_zone(mid: np.ndarray, zone) -> np.ndarray:
    """zone: one polygon [(x, y), ...] or a list of polygons (a network with several junctions)."""
    polys = zone if isinstance(zone[0][0], (list, tuple)) else [zone]
    inside = np.zeros(len(mid), dtype=bool)
    for poly in polys:
        inside |= Polygon(poly).contains_points(mid)
    return inside


def add_features(pairs: pd.DataFrame, zone_polygon=None) -> pd.DataFrame:
    """zone_polygon: polygon (or list of polygons) in metres outlining junctions / merge areas (road context)."""
    f = pairs.copy()
    f["ttc_capped"] = f["ttc"].clip(upper=10.0)          # inf -> 10 s so models can use it
    f["abs_lat"] = f["lat"].abs()
    f["speed_max"] = np.maximum(f.speed_a, f.speed_b)
    if zone_polygon:
        mid = np.c_[(f.x_a + f.x_b) / 2, (f.y_a + f.y_b) / 2]
        f["in_zone"] = _in_zone(mid, zone_polygon).astype(int)
    else:
        f["in_zone"] = 0
    return f


def add_future_label(f: pd.DataFrame, horizon_s: float | None = None, hz: float | None = None,
                     ttc_threshold: float | None = None) -> pd.DataFrame:
    """label = 1 if this pair's TTC drops below the threshold within the NEXT `horizon_s` seconds.

    Uses only the future, so the model has to predict, not copy today's TTC.
    """
    horizon_s = horizon_s or get("risk", "label", "horizon_s", default=2.0)
    hz = hz or get("risk", "label", "hz", default=10.0)
    ttc_threshold = ttc_threshold or get("risk", "label", "ttc_threshold_s", default=1.5)
    n = int(horizon_s * hz)
    f = f.sort_values(["scene_id", "pair_id", "frame"]).copy()
    if "t" not in f:
        f["t"] = f["frame"] / hz
    g = f.groupby(["scene_id", "pair_id"])
    fut = pd.Series(float("inf"), index=f.index)
    for k in range(1, n + 1):                       # look k rows ahead, but only if that row is truly within the horizon
        t_k, ttc_k = g["t"].shift(-k), g["ttc"].shift(-k)
        ok = (t_k - f["t"]) <= horizon_s + 1e-6     # a pair that left the 30 m view and came back is not "the future"
        fut = fut.where(~ok | ~(ttc_k < fut), ttc_k)
    f["future_min_ttc"] = fut
    f["label"] = (f["future_min_ttc"] < ttc_threshold).astype(int)
    return f
