"""Capture cadence and camera geometry checks, independent of detector weights."""
import cv2
import numpy as np
import pandas as pd
import pytest

from traffic_conflict.pipeline.camera_manager import CameraSession
from traffic_conflict.pipeline.stream import LiveConflictDetector
from traffic_conflict.trajectory import calibration as cal
from traffic_conflict.trajectory.motion import _refine_moving_camera_lead_kinematics


def test_flow_uses_adjacent_frames_even_after_processing_gap():
    # Two pixels every 40 ms at 0.1 m/pixel is 5 m/s.
    frame = np.random.default_rng(8).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    for stride in (1, 5, 20):
        det = LiveConflictDetector.__new__(LiveConflictDetector)
        det.homography = np.diag([0.1, -0.1, 1.0])
        det.ego_speed_kmh = None
        det._update_live_odometry(frame, 0.0, [])
        prev = np.roll(frame, 2 * (stride - 1), axis=0)
        curr = np.roll(frame, 2 * stride, axis=0)
        measured = det._update_live_odometry(curr, stride / 25, [], prev_frame=prev, prev_dt=0.04)
        assert measured[1] == pytest.approx(5, abs=0.15)


def test_dropped_queue_frames_preserve_the_previous_capture(tmp_path):
    path = tmp_path / "capture.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 64))
    assert writer.isOpened()
    for i in range(6):
        writer.write(np.full((64, 96, 3), 20 * i, dtype=np.uint8))
    writer.release()
    camera = CameraSession("drop", source=str(path), persist=False)
    camera._capture_loop()
    assert camera._frame_q.qsize() == 2
    for expected in (5, 6):
        idx, _, ts, image, prev, dt = camera._frame_q.get_nowait()
        assert idx == expected
        assert ts == pytest.approx((expected - 1) / 25)
        assert image.mean() - prev.mean() == pytest.approx(20, abs=1)
        assert dt == pytest.approx(1 / 25)


def test_focal_metadata_scales_with_video_width(tmp_path, monkeypatch):
    path = tmp_path / "lens.json"
    path.write_text('{"img_w": 1280, "focal_px": 1000}')
    monkeypatch.setattr(cal, "_vp_from_tracks", lambda *_: (320, 150, 10))
    info = {}
    H = cal.auto_estimate_homography(img_w=640, img_h=360, calib_meta=cal.load_calibration_metadata(path), info=info)
    assert info == {"focal_source": "calibration_file", "focal_px": 500.0}
    assert np.allclose(H, cal.pinhole_homography(640, 360, 320, 150, focal_px=500))
    f, *_ = cal.calibrate_camera_from_tracks(None, 320, 150, 640, 360, calib_meta={"img_w": 1280, "fov_deg": 90})
    assert f == pytest.approx(320)


def test_drift_ignores_camera_travel_and_masked_traffic():
    frame = np.random.default_rng(3).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    shifted = np.roll(frame, 20, axis=1)
    monitor = cal.DriftMonitor(frame)
    for _ in range(3):
        assert not monitor.check(shifted, camera_mode="moving")
    assert not cal.detect_calibration_drift(frame, shifted, foreground_boxes=[(0, 0, 320, 240)])["evaluated"]


def test_reversing_for_part_of_a_track_disables_forward_only_refinement():
    frames = pd.DataFrame({"frame": range(8)})
    ego = frames.assign(vx=0, vy=[4] * 5 + [-3] * 3, speed=4, heading=0)
    info = {}
    out, mask = _refine_moving_camera_lead_kinematics(
        frames, frames.assign(x_cam=0, y_cam=10), ego, 10, info=info,
    )
    assert info["ego_reversing"] and not mask.any()
    assert out.equals(frames)
