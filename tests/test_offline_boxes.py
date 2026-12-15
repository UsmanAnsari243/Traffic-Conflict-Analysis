"""SCI-2: uploaded video keeps the boxes, so the overlap checks run as they do live."""

import numpy as np
import pandas as pd

from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.trajectory.calibration import default_homography
from traffic_conflict.trajectory.motion import tracks_to_trajectories


def test_trajectories_keep_the_image_boxes_in_full_frame_coordinates():
    tracks = pd.DataFrame([{"scene_id": "s", "frame": f, "track_id": 1, "cls": "car", "conf": 0.9,
                                "x1": 600.0, "y1": 420.0, "x2": 680.0, "y2": 480.0} for f in range(45)])
    traj = tracks_to_trajectories(tracks, default_homography(1280, 640), 30.0, frame_dims=(1280, 640),
                                  active_area=(0, 40, 1280, 680))
    assert np.allclose(traj[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float), [600.0, 420.0, 680.0, 480.0])


def test_a_road_user_without_a_box_is_not_taken_to_be_apart():
    def rows(tid, x, y, sigma):
        return [{"scene_id": "s", "source": "video", "frame": f, "t": f / 10, "track_id": tid, "cls": "car", "x": x, "y": y, "vx": 0.0,
                     "vy": 2.0 if tid == 0 else 0.0, "speed": 2.0 if tid == 0 else 0.0, "accel": 0.0, "heading": np.pi / 2,
                     "u": 0.0, "v": 0.0, "pos_sigma_m": sigma, "vel_sigma_mps": 0.2} for f in range(5)]
    traj = pd.DataFrame(rows(0, 0.0, 0.0, 1.2) + rows(1, 0.0, 1.5, 1.2))
    without = build_pairs(traj)
    empty = build_pairs(traj.assign(x1=np.nan, y1=np.nan, x2=np.nan, y2=np.nan))
    assert list(empty.pair_validity) == list(without.pair_validity)
