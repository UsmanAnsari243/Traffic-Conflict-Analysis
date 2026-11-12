"""Post-Encroachment Time (PET): time between one user leaving a conflict zone and the next entering it."""
import numpy as np
import pandas as pd

from ..utils.config import get


def pet(traj_a: pd.DataFrame, traj_b: pd.DataFrame, zone_radius: float = 1.5) -> float:
    """Approximate PET for one pair from their full paths.

    The conflict zone is wherever the two paths come within `zone_radius` metres.
    PET = smallest time gap between A and B occupying the same spot. inf if paths never meet.
    """
    pa, pb = traj_a[["x", "y"]].to_numpy(), traj_b[["x", "y"]].to_numpy()
    if len(pa) == 0 or len(pb) == 0:
        return float("inf")
    dist = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
    ia, ib = np.nonzero(dist < zone_radius)
    if len(ia) == 0:
        return float("inf")
    gaps = np.abs(traj_a["t"].to_numpy()[ia] - traj_b["t"].to_numpy()[ib])
    return float(gaps.min())


def event_pets(traj: pd.DataFrame, events: pd.DataFrame, zone_radius: float | None = None,
               window_s: float | None = None) -> pd.Series:
    """PET for every conflict event, using each pair's paths around the event (not the whole recording,
    so two passes through the same spot minutes apart are not mistaken for one close call)."""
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
