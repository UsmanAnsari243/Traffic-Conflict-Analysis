import numpy as np
import pandas as pd
import pytest

from traffic_conflict.utils.io import TRAJ_COLUMNS, validate_trajectories


def make_traj(speed=10.0):
    t = np.arange(20) * 0.1
    return pd.DataFrame({"scene_id": "s", "source": "sumo", "frame": np.arange(20), "t": t,
                         "track_id": 1, "cls": "car", "x": speed * t, "y": 0.0, "vx": speed, "vy": 0.0,
                         "speed": speed, "accel": 0.0, "heading": 0.0, "u": np.nan, "v": np.nan})[TRAJ_COLUMNS]


def test_valid_trajectory_passes():
    validate_trajectories(make_traj())


def test_pixel_speeds_rejected():
    with pytest.raises(AssertionError, match="pixels"):
        validate_trajectories(make_traj(speed=300.0))
