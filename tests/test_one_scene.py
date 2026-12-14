"""CAL-3: track ids and camera motion belong to one scene, so two are refused."""

import pandas as pd
import pytest

from traffic_conflict.trajectory.calibration import default_homography
from traffic_conflict.trajectory.motion import tracks_to_trajectories


def test_two_scenes_are_refused_rather_than_merged():
    rows = [{"scene_id": s, "frame": f, "track_id": 1, "cls": "car", "conf": 0.9,
             "x1": 600.0, "y1": 420.0, "x2": 680.0, "y2": 480.0} for s in ("a", "b") for f in range(45)]
    with pytest.raises(ValueError, match="one scene"):
        tracks_to_trajectories(pd.DataFrame(rows), default_homography(1280, 720), 30.0, frame_dims=(1280, 720))
