"""Post-Encroachment Time (PET, Allen et al. 1978): time lapse between the first road user leaving a
shared spatial conflict zone and the second road user entering that zone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.config import get

STATIC_SPEED_MPS = 0.3


def _segment_speeds(df: pd.DataFrame) -> np.ndarray | None:
    if "speed" in df.columns and len(df):
        return df["speed"].to_numpy(dtype=float)
    if len(df) >= 2:
        pts = df[["x", "y"]].to_numpy(dtype=float)
        ts = df["t"].to_numpy(dtype=float)
        dt = np.maximum(np.diff(ts), 1e-6)
        sp = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])) / dt
        return np.r_[sp, sp[-1]]
    return None


def pet(traj_a: pd.DataFrame, traj_b: pd.DataFrame, zone_radius: float = 1.5) -> float:
    """Compute Post-Encroachment Time (PET) for one trajectory pair across an interaction window.

    Mathematical Definition
    -----------------------
    Given trajectory samples :math:`\\{(\\mathbf{p}_A(t_i), t_i)\\}` and :math:`\\{(\\mathbf{p}_B(t_j), t_j)\\}`,
    identifies the spatial conflict zone set
    :math:`\\mathcal{Z} = \\{(i, j) : \\|\\mathbf{p}_A(t_i) - \\mathbf{p}_B(t_j)\\|_2 < r_{\\text{zone}}\\`
    and evaluates:

    .. math::
        \\text{PET} = \\min_{(i, j) \\in \\mathcal{Z}} |t_i - t_j|

    Validity Conditions & Edge Cases
    --------------------------------
    - Both road users must be dynamically moving (:math:`\\text{median}(v) \\ge 0.3\\text{ m/s}`).
    - Excludes stationary side-by-side parking overlaps where both participants are stopped.
    - Returns ``float("inf")`` when trajectories never intersect within ``zone_radius`` or either participant is parked.
    """
    pa, pb = traj_a[["x", "y"]].to_numpy(), traj_b[["x", "y"]].to_numpy()
    if len(pa) == 0 or len(pb) == 0:
        return float("inf")

    sa, sb = _segment_speeds(traj_a), _segment_speeds(traj_b)
    if sa is not None and float(np.median(sa)) < STATIC_SPEED_MPS:
        return float("inf")
    if sb is not None and float(np.median(sb)) < STATIC_SPEED_MPS:
        return float("inf")

    dist = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
    ia, ib = np.nonzero(dist < zone_radius)
    if len(ia) == 0:
        return float("inf")

    # Exclude continuous stationary overlaps where both participants are stopped (e.g. parked side-by-side)
    if sa is not None and sb is not None:
        moving_hit = (sa[ia] >= STATIC_SPEED_MPS) | (sb[ib] >= STATIC_SPEED_MPS)
        ia, ib = ia[moving_hit], ib[moving_hit]
        if len(ia) == 0:
            return float("inf")

    gaps = np.abs(traj_a["t"].to_numpy()[ia] - traj_b["t"].to_numpy()[ib])
    return float(gaps.min())


def event_pets(traj: pd.DataFrame, events: pd.DataFrame, zone_radius: float | None = None,
               window_s: float | None = None) -> pd.Series:
    """Compute PET for every conflict event within a local temporal window :math:`[t_{\\text{start}}-W, t_{\\text{end}}+W]`."""
    zone_radius = zone_radius or get("risk", "pet", "zone_radius_m", default=1.5)
    window_s = window_s or get("risk", "pet", "window_s", default=6.0)
    by_track = {k: g for k, g in traj.groupby(["scene_id", "track_id"])}
    out = []
    for e in events.itertuples():
        lo, hi = e.t_start - window_s, e.t_end + window_s
        seg = []
        for tid in (e.track_id_a, e.track_id_b):
            g = by_track.get((e.scene_id, tid))
            seg.append(g[(g.t >= lo) & (g.t <= hi)] if g is not None else traj.iloc[0:0])
        out.append(pet(seg[0], seg[1], zone_radius))
    return pd.Series(out, index=events.index, name="pet")
