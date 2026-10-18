"""Builds pairwise features: relative speed, distance, trajectory intersection, braking, lane change, road context."""
import numpy as np
import pandas as pd
from matplotlib.path import Path as Polygon

FEATURES = ["distance", "rel_speed", "closing_speed", "ttc_capped", "heading_diff",
            "lateral_closing", "abs_lat", "max_decel", "speed_max", "density", "in_zone"]


def add_features(pairs: pd.DataFrame, zone_polygon=None) -> pd.DataFrame:
    """zone_polygon: list of (x, y) metres outlining the junction / merge area (road context)."""
    f = pairs.copy()
    f["ttc_capped"] = f["ttc"].clip(upper=10.0)          # inf -> 10 s so models can use it
    f["abs_lat"] = f["lat"].abs()
    f["speed_max"] = np.maximum(f.speed_a, f.speed_b)
    if zone_polygon:
        mid = np.c_[(f.x_a + f.x_b) / 2, (f.y_a + f.y_b) / 2]
        f["in_zone"] = Polygon(zone_polygon).contains_points(mid).astype(int)
    else:
        f["in_zone"] = 0
    return f


def add_future_label(f: pd.DataFrame, horizon_s: float = 2.0, hz: float = 10.0,
                     ttc_threshold: float = 1.5) -> pd.DataFrame:
    """label = 1 if this pair's TTC drops below the threshold within the NEXT `horizon_s` seconds.

    Uses only the future, so the model has to predict, not copy today's TTC.
    """
    n = int(horizon_s * hz)
    f = f.sort_values(["scene_id", "pair_id", "frame"]).copy()

    def future_min(s: pd.Series) -> pd.Series:
        rev = s[::-1].rolling(n, min_periods=1).min()[::-1]   # min over [i, i+n-1]
        return rev.shift(-1)                                   # min over [i+1, i+n]

    f["future_min_ttc"] = f.groupby(["scene_id", "pair_id"])["ttc"].transform(future_min)
    f["label"] = (f["future_min_ttc"] < ttc_threshold).astype(int)
    return f
