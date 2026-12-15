"""B-11: trajectory rows are 10 Hz whatever the frame rate of the clip."""

import numpy as np
import pandas as pd
import pytest

from traffic_conflict.trajectory.calibration import default_homography
from traffic_conflict.trajectory.motion import tracks_to_trajectories
from traffic_conflict.utils.io import validate_trajectories

W, H_PX = 1280, 720


def _tracks(fps, seconds=4.0, gap=None):
    rows = []
    for f in range(int(fps * seconds)):
        t = f / fps
        if gap and gap[0] <= t < gap[1]:
            continue
        rows.append({"scene_id": "s", "frame": f, "track_id": 1, "cls": "car", "conf": 0.9,
                         "x1": 600.0, "y1": 360.0 + 30 * t, "x2": 680.0, "y2": 420.0 + 30 * t})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("fps", [12.0, 14.0, 15.0, 16.0, 24.0, 25.0, 29.97, 30.0])
def test_rows_are_ten_hertz(fps):
    traj = validate_trajectories(tracks_to_trajectories(_tracks(fps), default_homography(W, H_PX), fps,
                                                        frame_dims=(W, H_PX)))
    steps = traj.sort_values("t").t.diff().dropna()
    assert np.allclose(steps, 0.1, atol=0.005), (steps.min(), steps.max())
    assert not traj.frame.duplicated().any()
    assert np.allclose(traj.frame / fps, traj.t, atol=0.5 / fps + 1e-6)


def test_a_long_dropout_stays_empty():
    traj = tracks_to_trajectories(_tracks(15.0, seconds=8.0, gap=(3.0, 6.0)), default_homography(W, H_PX), 15.0,
                                  frame_dims=(W, H_PX))
    assert not ((traj.t > 3.05) & (traj.t < 5.95)).any()
