"""CAL-3, N-A2-3, ARCH-3: reversing host handling, homography sigma consistency, multi-scene guard, and odometry split."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from traffic_conflict.trajectory import motion, odometry
from traffic_conflict.trajectory.calibration import pinhole_homography
from traffic_conflict.trajectory.motion import (
    _refine_moving_camera_lead_kinematics,
    tracks_to_trajectories,
)


def test_reversing_host_sets_flag_and_bypasses_forward_lead_refinement():
    frames = pd.DataFrame({
        "frame": range(10),
        "x": np.zeros(10),
        "y": np.linspace(12.0, 20.0, 10),
        "vx": np.zeros(10),
        "vy": np.full(10, 1.0),
        "speed": np.full(10, 1.0),
        "heading": np.full(10, 0.5 * np.pi),
    })
    tr_cam = pd.DataFrame({
        "frame": range(10),
        "x_cam": np.zeros(10),
        "y_cam": np.linspace(12.0, 20.0, 10),
    })
    ego_rev = pd.DataFrame({
        "frame": range(10),
        "vx": np.zeros(10),
        "vy": np.full(10, -3.5),
        "speed": np.full(10, 3.5),
        "heading": np.full(10, -0.5 * np.pi),
        "x_cam": np.zeros(10),
        "y_cam": np.zeros(10),
    })
    info: dict = {}
    out, not_parked = _refine_moving_camera_lead_kinematics(frames, tr_cam, ego_rev, 10.0, info=info)
    assert info["ego_reversing"] is True
    assert not not_parked.any()
    assert out.equals(frames)


def test_tracks_to_trajectories_rejects_multi_scene_dataframe():
    H = pinhole_homography(1280, 720, 640.0, 260.0, cam_height_m=1.45)
    df = pd.DataFrame([
        {"scene_id": "scene_a", "frame": 0, "track_id": 1, "cls": "car", "x1": 600.0, "y1": 360.0, "x2": 680.0, "y2": 430.0},
        {"scene_id": "scene_b", "frame": 0, "track_id": 2, "cls": "car", "x1": 500.0, "y1": 360.0, "x2": 580.0, "y2": 430.0},
    ])
    with pytest.raises(ValueError, match="one scene at a time"):
        tracks_to_trajectories(df, H, 30.0, frame_dims=(1280, 720))


def test_pinhole_mode_preserves_homography_position_and_sigma_consistency(monkeypatch):
    w, h, fps, cam_h = 1280, 720, 30.0, 1.45
    focal = 0.78 * w
    H = pinhole_homography(w, h, w / 2, h / 2, cam_height_m=cam_h)
    dist = 18.0
    u, v = w / 2, h / 2 + focal * cam_h / dist
    half = 0.5 * focal * 1.8 / dist
    df = pd.DataFrame([
        {
            "scene_id": "s_pin",
            "frame": f,
            "track_id": 1,
            "cls": "car",
            "conf": 0.9,
            "x1": u - half,
            "y1": v - 1.4 * half,
            "x2": u + half,
            "y2": v,
        }
        for f in range(40)
    ])

    baseline = tracks_to_trajectories(df, H, fps, frame_dims=(w, h), info={"calibration_mode": "auto_vp_pinhole"})
    orig_fuse = motion.fuse_ground_and_size_depth
    monkeypatch.setattr(
        motion,
        "fuse_ground_and_size_depth",
        lambda *a, **kw: {
            **orig_fuse(*a, **kw),
            "y_fused": np.full(len(a[0]), 99.0),
            "sigma_y_fused": np.full(len(a[0]), 12.0),
        },
    )
    with_override = tracks_to_trajectories(df, H, fps, frame_dims=(w, h), info={"calibration_mode": "auto_vp_pinhole"})
    assert np.allclose(with_override["y"].to_numpy(), baseline["y"].to_numpy())
    assert np.allclose(with_override["y_sigma_m"].to_numpy(), baseline["y_sigma_m"].to_numpy())


def test_odometry_symbols_reexported_from_motion():
    for name in (
        "scan_video_motion",
        "_chain_poses",
        "_detect_frame_times",
        "_grid_road_features",
        "_rigid_2d",
        "_check_planar_consistency",
    ):
        assert getattr(motion, name) is getattr(odometry, name)
