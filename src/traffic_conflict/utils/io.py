"""Reading/writing videos, CSV/Parquet trajectories and results."""
import numpy as np
import pandas as pd

EGO_TRACK_ID = 0          # the camera-carrying vehicle in a trajectory table

TRAJ_COLUMNS = ["scene_id", "source", "frame", "t", "track_id", "cls",
                "x", "y", "vx", "vy", "speed", "accel", "heading", "u", "v"]


def validate_trajectories(traj: pd.DataFrame) -> pd.DataFrame:
    """Fail fast if a producer (video or SUMO) breaks the shared contract."""
    missing = set(TRAJ_COLUMNS) - set(traj.columns)
    assert not missing, f"missing columns: {missing}"
    if traj.empty:
        return traj
    assert traj.duplicated(["scene_id", "track_id", "frame"]).sum() == 0, "duplicate rows"
    assert traj[["x", "y", "vx", "vy", "speed", "t"]].notna().all().all(), "NaNs in motion columns"
    assert traj.speed.max() < 70, "speed > 70 m/s: calibration is probably in pixels"
    assert traj["heading"].between(-np.pi - 0.05, np.pi + 0.05).all(), "heading must be in radians [-pi, pi]"
    dt = traj.sort_values("t").groupby(["scene_id", "track_id"]).t.diff().dropna()
    if len(dt):
        assert np.allclose(dt.median(), 0.1, atol=0.02), f"expected 10 Hz rows, got dt={dt.median():.3f}s"
    return traj
