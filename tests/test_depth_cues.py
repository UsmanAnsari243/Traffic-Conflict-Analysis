"""N-A2-2, N-A2-3: both depth cues are measured from the camera, and the sigma is that of the position reported."""

import numpy as np
import pandas as pd
import pytest

from traffic_conflict.trajectory import motion
from traffic_conflict.trajectory.calibration import pinhole_homography
from traffic_conflict.trajectory.motion import tracks_to_trajectories

W, H_PX, FPS, CAM_H = 1280, 720, 30.0, 1.4
FOCAL = 0.78 * W
H = pinhole_homography(W, H_PX, W / 2, H_PX / 2, cam_height_m=CAM_H)      # level camera


def _parked_car(distance_m, scene="s", tid=1):
    """An exact pinhole view of a 1.8 m wide car whose ground contact is distance_m ahead."""
    u, v = W / 2, H_PX / 2 + FOCAL * CAM_H / distance_m
    half = 0.5 * FOCAL * 1.8 / distance_m
    return pd.DataFrame([{"scene_id": scene, "frame": f, "track_id": tid, "cls": "car", "conf": 0.9,
                          "x1": u - half, "y1": v - 1.4 * half, "x2": u + half, "y2": v} for f in range(45)])


@pytest.mark.parametrize("distance", [6.0, 12.0, 25.0])
def test_both_depth_cues_agree_on_an_exact_camera(distance):
    traj = tracks_to_trajectories(_parked_car(distance), H, FPS, frame_dims=(W, H_PX),
                                  info={"calibration_mode": "auto_vp_pinhole"})
    assert np.allclose(traj.y, distance, rtol=0.03)
    assert "geometrically_inconsistent" not in set(traj.measurement_validity)


@pytest.mark.parametrize("mode", ["manual_4pt_homography", "default_perspective"])
def test_size_depth_is_not_used_when_the_camera_is_unknown(mode, monkeypatch):
    monkeypatch.setattr(motion, "fuse_ground_and_size_depth", lambda *a, **k: pytest.fail("fused without a focal length"))
    tracks_to_trajectories(_parked_car(12.0), H, FPS, frame_dims=(W, H_PX), info={"calibration_mode": mode})


def test_position_sigma_is_that_of_the_homography_estimate(monkeypatch):
    def run():
        return tracks_to_trajectories(_parked_car(25.0), H, FPS, frame_dims=(W, H_PX),
                                      info={"calibration_mode": "auto_vp_pinhole"}).y_sigma_m.to_numpy()

    plain, fuse = run(), motion.fuse_ground_and_size_depth
    monkeypatch.setattr(motion, "fuse_ground_and_size_depth",
                        lambda *a: dict(fuse(*a), sigma_y_fused=np.full(len(a[0]), 9.0)))
    assert np.allclose(run(), plain)          # the fused sigma belongs to a position that is not reported
