import cv2
import numpy as np
import pandas as pd

from traffic_conflict.trajectory.calibration import fit_homography, reprojection_error_m
from traffic_conflict.trajectory.motion import tracks_to_trajectories
from traffic_conflict.utils.io import validate_trajectories

WORLD = [[0, 0], [40, 0], [40, 30], [0, 30]]
PIX = [[200, 700], [1080, 700], [800, 150], [480, 150]]


def test_homography_recovers_points():
    H = fit_homography(PIX, WORLD)
    assert reprojection_error_m(H, PIX, WORLD) < 1e-3


def test_tracks_to_trajectories_gives_metres_per_second():
    # one car driving at 12 m/s along y = 15 m, seen by a perspective camera at 30 fps with 1 px jitter
    fps, n = 30, 90
    t = np.arange(n) / fps
    world = np.c_[5 + 12 * t, np.full(n, 15.0)].astype(np.float32)
    H_w2p = cv2.getPerspectiveTransform(np.float32(WORLD), np.float32(PIX))
    uv = cv2.perspectiveTransform(world.reshape(-1, 1, 2), H_w2p).reshape(-1, 2)
    uv += np.random.default_rng(0).normal(0, 1.0, uv.shape)
    tracks = pd.DataFrame({"scene_id": "cam", "frame": np.arange(n), "track_id": 7, "cls": "car",
                           "conf": 0.9, "x1": uv[:, 0] - 20, "x2": uv[:, 0] + 20,
                           "y1": uv[:, 1] - 30, "y2": uv[:, 1]})
    tracks = tracks.drop(index=[40, 41, 42])          # a short detection gap
    traj = validate_trajectories(tracks_to_trajectories(tracks, fit_homography(PIX, WORLD), fps))
    mid = traj[(traj.t > 0.5) & (traj.t < 2.5)]       # ignore the smoothing edges
    assert abs(mid.speed.median() - 12) < 0.5
    assert abs(np.degrees(mid.heading.median())) < 5  # driving along +x


def test_filter_ego_tracks():
    from traffic_conflict.trajectory.motion import filter_ego_tracks
    # Simulate ego vehicle occupying 75% of screen at the bottom
    w, h = 900, 500
    tracks = pd.DataFrame([
        {"scene_id": "test", "frame": 0, "track_id": 1, "cls": "motorcycle", "x1": 50, "y1": 100, "x2": 850, "y2": 500},
        {"scene_id": "test", "frame": 0, "track_id": 2, "cls": "car", "x1": 200, "y1": 150, "x2": 320, "y2": 240},
    ])
    clean, ego_tids = filter_ego_tracks(tracks, w, h)
    assert 1 in ego_tids
    assert 2 not in ego_tids
    assert len(clean) == 1
    assert clean.iloc[0].track_id == 2


def test_long_occlusion_does_not_freeze_and_teleport():
    """Gaps longer than 2 s must not be forward-filled and produce zero-then-spike velocities."""
    fps = 10
    frames = np.r_[np.arange(0, 20), np.arange(50, 70)]  # 3.0 s occlusion gap, >50% coverage
    x_world = frames * 1.2
    H_w2p = cv2.getPerspectiveTransform(np.float32(WORLD), np.float32(PIX))
    world = np.c_[x_world, np.full(len(frames), 15.0)].astype(np.float32)
    uv = cv2.perspectiveTransform(world.reshape(-1, 1, 2), H_w2p).reshape(-1, 2)
    tracks = pd.DataFrame({
        "scene_id": "occ", "frame": frames, "track_id": 5, "cls": "car", "conf": 0.9,
        "x1": uv[:, 0] - 20, "x2": uv[:, 0] + 20, "y1": uv[:, 1] - 30, "y2": uv[:, 1],
    })
    traj = tracks_to_trajectories(tracks, fit_homography(PIX, WORLD), fps)
    assert len(traj) == 40
    # Gap frames (20..49) should NOT be fabricated with frozen coordinates
    assert not traj["frame"].between(20, 49).any()
    assert traj["speed"].max() < 20.0


def test_preprocess_resize_and_extract_frames(tmp_path):
    from traffic_conflict.detection.preprocess import extract_frames, resize_frame
    big = np.zeros((1080, 1920, 3), dtype=np.uint8)
    small = resize_frame(big, target_width=1280)
    assert small.shape == (720, 1280, 3)

    vid = tmp_path / "sample.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(6):
        vw.write(np.full((240, 320, 3), 120, dtype=np.uint8))
    vw.release()
    out_frames = extract_frames(str(vid), str(tmp_path / "frames"), stride=2, max_frames=2)
    assert len(out_frames) == 2


def test_densify_strided_tracks():
    from traffic_conflict.tracking.tracker import _densify_strided_tracks

    df = pd.DataFrame([
        {"scene_id": "s", "frame": 0, "track_id": 1, "cls": "car", "conf": 0.9, "x1": 100.0, "y1": 200.0, "x2": 160.0, "y2": 260.0},
        {"scene_id": "s", "frame": 3, "track_id": 1, "cls": "car", "conf": 0.9, "x1": 130.0, "y1": 200.0, "x2": 190.0, "y2": 260.0},
    ])
    dense = _densify_strided_tracks(df, stride=3, total_frames=5)
    assert list(dense["frame"]) == [0, 1, 2, 3, 4]
    assert np.isclose(dense.loc[dense["frame"] == 1, "x1"].iloc[0], 110.0)
    assert np.isclose(dense.loc[dense["frame"] == 2, "x1"].iloc[0], 120.0)


def test_auto_estimate_homography_from_lanes_and_fallback(tmp_path):
    from traffic_conflict.trajectory.calibration import (
        auto_estimate_homography,
        default_homography,
        homography_horizon_y,
        pixels_to_metres,
    )

    w, h = 640, 360
    # Fallback when no geometry exists
    H_fb = auto_estimate_homography(None, None, w, h)
    assert np.allclose(H_fb, default_homography(w, h))

    # Synthetic road with off-center vanishing point at (430, 110)
    vp_x, vp_y = 430, 110
    vid = tmp_path / "lanes.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    for _ in range(6):
        img = np.full((h, w, 3), 40, dtype=np.uint8)
        cv2.line(img, (80, 340), (vp_x, vp_y), (235, 235, 235), 4)
        cv2.line(img, (590, 340), (vp_x, vp_y), (235, 235, 235), 4)
        cv2.line(img, (220, 340), (vp_x, vp_y), (220, 220, 100), 3)
        vw.write(img)
    vw.release()

    H_est = auto_estimate_homography(str(vid), None, w, h)
    v_h = homography_horizon_y(H_est, w)
    assert v_h is not None and abs(v_h - vp_y) < 35.0
    # Points along the left/right lane lines should stay near constant world x as y increases
    p_near = pixels_to_metres(H_est, [[160, 290]])[0]
    p_far = pixels_to_metres(H_est, [[310, 190]])[0]
    assert np.isfinite(p_near).all() and np.isfinite(p_far).all()
    assert p_far[1] > p_near[1] > 0


def test_auto_estimate_homography_from_tracks():
    from traffic_conflict.trajectory.calibration import (
        auto_estimate_homography,
        homography_horizon_y,
    )

    w, h = 800, 450
    vp_x, vp_y = 260.0, 140.0
    rows = []
    for tid, xb in enumerate([100.0, 620.0], start=1):
        for i, t in enumerate(np.linspace(0.0, 0.7, 10)):
            u = xb + t * (vp_x - xb)
            v = 420.0 + t * (vp_y - 420.0)
            rows.append({"track_id": tid, "frame": i, "x1": u - 18, "x2": u + 18, "y1": v - 28, "y2": v})
    H = auto_estimate_homography(None, pd.DataFrame(rows), w, h)
    v_h = homography_horizon_y(H, w)
    assert v_h is not None and abs(v_h - vp_y) < 20.0


def test_depth_anchor_cpu_fallback_and_mocked_transformers():
    from unittest.mock import MagicMock, patch

    from traffic_conflict.trajectory.calibration import (
        DepthAnchor,
        estimate_depth_scales,
        monocular_depth_available,
    )

    # Without transformers installed locally, returns False / None cleanly
    assert monocular_depth_available() is False
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    assert estimate_depth_scales(frame, [[10, 20, 50, 80]]) is None
    assert DepthAnchor().estimate_depth_scales(frame, [[10, 20, 50, 80]]) is None

    # Mocked transformers pipeline returns normalized box depth scales
    mock_pipe = MagicMock(return_value={"depth": np.full((120, 160), 2.0, dtype=np.float32)})
    mock_tf = MagicMock()
    mock_tf.DepthAnythingForDepthEstimation = object
    mock_tf.pipeline = MagicMock(return_value=mock_pipe)
    with patch.dict("sys.modules", {"transformers": mock_tf}):
        assert monocular_depth_available() is True
        scales = estimate_depth_scales(frame, [[20, 30, 60, 90], [80, 30, 120, 90]])
        assert scales is not None and len(scales) == 2
        assert np.allclose(scales, [1.0, 1.0])


def test_heading_preserved_across_stopped_occlusion_gap():
    """A vehicle driving East before a >1.5 s gap must keep heading ~0 when stopped afterwards."""
    fps = 10
    frames = np.r_[np.arange(0, 15), np.arange(35, 55)]  # 2.0 s gap splits into 2 segments
    x_world = np.r_[np.linspace(5.0, 20.0, 15), np.full(20, 20.0)]  # drives East, then stopped
    H_w2p = cv2.getPerspectiveTransform(np.float32(WORLD), np.float32(PIX))
    world = np.c_[x_world, np.full(len(frames), 15.0)].astype(np.float32)
    uv = cv2.perspectiveTransform(world.reshape(-1, 1, 2), H_w2p).reshape(-1, 2)
    tracks = pd.DataFrame({
        "scene_id": "stop_gap", "frame": frames, "track_id": 4, "cls": "car", "conf": 0.9,
        "x1": uv[:, 0] - 20, "x2": uv[:, 0] + 20, "y1": uv[:, 1] - 30, "y2": uv[:, 1],
    })
    traj = validate_trajectories(tracks_to_trajectories(tracks, fit_homography(PIX, WORLD), fps))
    stopped_seg = traj[traj["frame"] >= 35]
    assert len(stopped_seg) == 20
    assert np.all(np.abs(stopped_seg["heading"]) < 0.25)
    assert traj["heading"].between(-np.pi, np.pi).all()


def test_fuse_rider_tracks_fuses_cyclist_and_keeps_pedestrian():
    from traffic_conflict.tracking.tracker import fuse_rider_tracks

    rows = []
    # Person 10 riding directly on top of bicycle 20 across 5 frames (matching displacement)
    for f in range(5):
        dx = f * 6.0
        rows.append({"scene_id": "s", "frame": f, "track_id": 20, "cls": "bicycle", "conf": 0.82,
                         "x1": 100.0 + dx, "y1": 200.0, "x2": 150.0 + dx, "y2": 260.0})
        rows.append({"scene_id": "s", "frame": f, "track_id": 10, "cls": "person", "conf": 0.88,
                         "x1": 108.0 + dx, "y1": 160.0, "x2": 142.0 + dx, "y2": 235.0})
    # Pedestrian 30 walking opposite direction across parked motorcycle 40 -> must NOT fuse
    for f in range(5):
        rows.append({"scene_id": "s", "frame": f, "track_id": 40, "cls": "motorcycle", "conf": 0.85,
                         "x1": 400.0, "y1": 210.0, "x2": 460.0, "y2": 270.0})
        rows.append({"scene_id": "s", "frame": f, "track_id": 30, "cls": "person", "conf": 0.80,
                         "x1": 395.0 + f * 15.0, "y1": 180.0, "x2": 435.0 + f * 15.0, "y2": 265.0})

    fused = fuse_rider_tracks(pd.DataFrame(rows))
    assert set(fused["track_id"].unique()) == {20, 30, 40}
    # Bicycle box top expanded upward to include rider while keeping wheel contact y2=260
    bike_rows = fused[fused["track_id"] == 20]
    assert (bike_rows["y1"] == 160.0).all()
    assert (bike_rows["y2"] == 260.0).all()


def test_get_device_spec_and_resolve_exported_weights(tmp_path):
    from unittest.mock import patch

    from traffic_conflict.tracking.tracker import get_device_spec, resolve_weights

    with patch("traffic_conflict.tracking.tracker.torch.cuda.is_available", return_value=False):
        assert get_device_spec("yolo26n.pt") == {"device": "cpu", "half": False}
    with patch("traffic_conflict.tracking.tracker.torch.cuda.is_available", return_value=True):
        assert get_device_spec("yolo26n.pt") == {"device": 0, "half": True}
        assert get_device_spec("yolo26n_openvino_model") == {"device": "cpu", "half": False}

    pt = tmp_path / "yolo26n.pt"
    pt.write_bytes(b"pt")
    onnx_f = tmp_path / "yolo26n.onnx"
    onnx_f.write_bytes(b"onnx")
    ov_dir = tmp_path / "yolo26n_openvino_model"
    ov_dir.mkdir()

    # Default keeps .pt
    assert resolve_weights(str(pt)).endswith("yolo26n.pt")

    # prefer_exported=True on CPU prefers OpenVINO if openvino is installed, else ONNX if onnxruntime is installed
    with patch("traffic_conflict.tracking.tracker.torch.cuda.is_available", return_value=False):
        with patch("traffic_conflict.tracking.tracker.find_spec", side_effect=lambda name: object() if name == "openvino" else None):
            assert resolve_weights(str(pt), prefer_exported=True).endswith("_openvino_model")
        with patch("traffic_conflict.tracking.tracker.find_spec", side_effect=lambda name: object() if name == "onnxruntime" else None):
            assert resolve_weights(str(pt), prefer_exported=True).endswith(".onnx")




def test_densify_pads_only_tracks_present_at_the_end_and_needs_no_scene_id():
    import pandas as pd

    from traffic_conflict.tracking.tracker import _densify_strided_tracks

    box = {"cls": "car", "conf": 0.9, "x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0}
    tracks = pd.DataFrame([{"frame": f, "track_id": t, **box} for t, f in [(1, 0), (1, 4), (2, 4), (2, 8)]])
    out = _densify_strided_tracks(tracks, stride=4, total_frames=100)
    assert out[out.track_id == 1]["frame"].max() == 4      # left mid-clip: no frozen tail
    assert out[out.track_id == 2]["frame"].max() == 11
