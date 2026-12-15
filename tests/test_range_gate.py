"""The 120 m measurement range is a distance from the camera, not from the world origin (N-A2-4)."""
import numpy as np
import pandas as pd
import pytest

from tests import test_dashcam_motion as dash
from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.trajectory.calibration import default_homography, pixels_to_metres
from traffic_conflict.trajectory.motion import EGO_TRACK_ID, tracks_to_trajectories

W, H_PX, FPS = dash.W, dash.H_PX, dash.FPS


def _following_tracks(frames: int = 60) -> pd.DataFrame:
    """Two cars in one lane closing on each other, seen by a fixed camera."""
    rows = []
    for f in range(frames):
        for tid, y2 in ((1, 300.0 - 0.2 * f), (2, 232.0 - 0.02 * f)):
            rows.append({"scene_id": "s", "frame": f, "track_id": tid, "cls": "car", "conf": 0.9,
                             "x1": 300.0, "y1": y2 - 45.0, "x2": 344.0, "y2": y2})
    return pd.DataFrame(rows)


def _shifted(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]) @ default_homography(W, H_PX)


@pytest.mark.parametrize("offset", [50.0, 119.0, 121.0, 500.0, 5000.0])
def test_results_do_not_depend_on_where_the_world_origin_is(offset):
    tracks = _following_tracks()
    near = tracks_to_trajectories(tracks, _shifted(0.0, 0.0), FPS, frame_dims=(W, H_PX))
    far = tracks_to_trajectories(tracks, _shifted(offset, offset), FPS, frame_dims=(W, H_PX))

    assert list(far.measurement_validity) == list(near.measurement_validity)
    assert "out_of_range" not in set(far.measurement_validity)
    near_pairs, far_pairs = build_pairs(near), build_pairs(far)
    assert list(far_pairs.pair_validity) == list(near_pairs.pair_validity)
    assert np.isfinite(near_pairs.ttc_2d).any()


def test_a_road_user_far_from_the_camera_is_flagged_and_reported():
    H = np.diag([12.0, 12.0, 1.0]) @ default_homography(W, H_PX)      # a camera that sees hundreds of metres
    anchor = pixels_to_metres(H, [[W / 2, H_PX]])[0]
    far_point = pixels_to_metres(H, [[322.0, 180.0]])[0]
    assert np.hypot(*(far_point - anchor)) > 120.0
    tracks = pd.DataFrame([{"scene_id": "s", "frame": f, "track_id": 1, "cls": "car", "conf": 0.9,
                                "x1": 312.0, "y1": 160.0, "x2": 332.0, "y2": 180.0} for f in range(30)])
    info = {}
    traj = tracks_to_trajectories(tracks, H, FPS, frame_dims=(W, H_PX), info=info, horizon_frac=0.3)

    assert set(traj.measurement_validity) == {"out_of_range"}
    assert any("120 m" in w and "not evaluated" in w for w in info["warnings"])


def test_long_drive_keeps_the_lead_car_evaluated(tmp_path, monkeypatch):
    """A real rendered drive of about 190 m, tracked by the real optical-flow odometry."""
    monkeypatch.setattr(dash, "SECONDS", 16.0)
    monkeypatch.setattr(dash, "TEX_H", int(260 * dash.PPM))
    monkeypatch.setattr(dash, "LEAD_V", dash.EGO_V)              # the lead car stays 22 m ahead
    path = tmp_path / "long.mp4"
    tracks = dash._render(path)
    info = {}
    traj = tracks_to_trajectories(tracks, default_homography(W, H_PX), FPS, video_path=str(path),
                                  frame_dims=(W, H_PX), info=info)
    assert info["ego_motion"] == "visual_odometry"
    ego = traj[traj.track_id == EGO_TRACK_ID].sort_values("t")
    assert ego.y.iloc[-1] - ego.y.iloc[0] > 150.0                 # the drive really leaves the 120 m circle

    pairs = build_pairs(traj)
    lead = pairs[(pairs.track_id_a == EGO_TRACK_ID) & (pairs.track_id_b == 2)]
    last = lead[lead.t > 13.0]
    assert len(last) > 0
    assert "out_of_range" not in set(last.pair_validity)
    assert "out_of_range" not in set(traj[traj.track_id == 2].measurement_validity)
