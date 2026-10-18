"""Conflict type labels and the classifier that assigns them."""
import numpy as np
import pandas as pd

CONFLICT_TYPES = [
    "safe",
    "rear_end",
    "unsafe_lane_merge",
    "crossing",
    "head_on",
]


def classify(f: pd.DataFrame, risk_col: str = "risk", risk_threshold: float = 60) -> pd.Series:
    """Geometry rules on the pair at its riskiest moment. No training labels needed."""
    hd = f["heading_diff"]
    same_dir = hd < 45
    merge = same_dir & (f["abs_lat"] > 1.5) & (f["lateral_closing"] > 0.3)
    kind = np.select(
        [f[risk_col] < risk_threshold, hd >= 135, hd >= 45, merge],
        ["safe", "head_on", "crossing", "unsafe_lane_merge"],
        default="rear_end",
    )
    return pd.Series(kind, index=f.index)
