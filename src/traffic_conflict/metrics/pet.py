"""Post-Encroachment Time (PET): time between one user leaving a conflict zone and the next entering it."""
import numpy as np
import pandas as pd


def pet(traj_a: pd.DataFrame, traj_b: pd.DataFrame, zone_radius: float = 1.5) -> float:
    """Approximate PET for one pair from their full paths.

    The conflict zone is wherever the two paths come within `zone_radius` metres.
    PET = smallest time gap between A and B occupying the same spot. inf if paths never meet.
    """
    pa, pb = traj_a[["x", "y"]].to_numpy(), traj_b[["x", "y"]].to_numpy()
    dist = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
    ia, ib = np.nonzero(dist < zone_radius)
    if len(ia) == 0:
        return float("inf")
    gaps = np.abs(traj_a["t"].to_numpy()[ia] - traj_b["t"].to_numpy()[ib])
    return float(gaps.min())
