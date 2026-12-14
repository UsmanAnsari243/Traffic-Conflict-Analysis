"""B-02 / N-D-6: every trajectory row says how the camera was really calibrated."""

import numpy as np
import pandas as pd
import pytest

from traffic_conflict.server.studio_bridge import compute_calibration_diagnostics
from traffic_conflict.trajectory.calibration import default_homography
from traffic_conflict.trajectory.motion import tracks_to_trajectories

W, H_PX, FPS = 1280, 720, 30.0


def _tracks():
    return pd.DataFrame([{"scene_id": "s", "frame": f, "track_id": 1, "cls": "car", "conf": 0.9,
                          "x1": 600.0, "y1": 420.0 + f, "x2": 680.0, "y2": 480.0 + f} for f in range(45)])


@pytest.mark.parametrize("mode, status", [
    ("manual_4pt_homography", "calibrated"),
    ("auto_vp_pinhole", "auto_calibrated"),
    ("default_perspective", "default_uncalibrated"),
    (None, "not_stated"),
])
def test_rows_carry_the_stated_calibration(mode, status):
    info = {"calibration_mode": mode} if mode else {}
    traj = tracks_to_trajectories(_tracks(), default_homography(W, H_PX), FPS, frame_dims=(W, H_PX), info=info)
    assert set(traj.calibration_status) == {status}
    assert info["calibration_status"] == status
    if mode == "default_perspective":
        assert "valid" not in set(traj.measurement_validity)
        assert traj.pos_confidence.max() <= 0.60


@pytest.mark.parametrize("mode, words", [
    ("default_perspective", "not calibrated"),
    ("manual_4pt_homography", "Manual"),
    ("auto_vp_pinhole", "Automatic"),
])
def test_diagnostics_name_the_calibration(mode, words):
    diag = compute_calibration_diagnostics({"calibration_mode": mode, "auto_calibrated": mode == "auto_vp_pinhole"})
    assert diag["calibration_mode"] == mode
    assert words in diag["calibration_status"]
