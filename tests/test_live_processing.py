"""Live camera path: stored calibration (N-L-3), velocity window (N-L-14), unmeasured camera motion (PERF-3)."""
import numpy as np
import pytest

from traffic_conflict.pipeline.camera_manager import CameraSession
from traffic_conflict.pipeline.stream import LiveConflictDetector, velocity_window
from traffic_conflict.storage.db import upsert_camera
from traffic_conflict.trajectory.calibration import fit_homography

SQUARE = {"pixel_pts": [[100, 400], [540, 400], [420, 250], [220, 250]],
          "world_pts": [[-4, 5], [4, 5], [4, 30], [-4, 30]]}


def _init(tmp_path, monkeypatch, calibration):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "t.db"))
    upsert_camera({"id": "cam", "source_uri": "a.mp4", "calibration": calibration})
    got = {}
    session = CameraSession("cam", source="a.mp4", detector_factory=lambda **kw: got.update(kw))
    session._init_detector()
    return got, session.status


def test_the_stored_calibration_of_a_camera_reaches_the_live_detector(tmp_path, monkeypatch):
    got, status = _init(tmp_path, monkeypatch, SQUARE)
    assert np.allclose(got["homography"], fit_homography(SQUARE["pixel_pts"], SQUARE["world_pts"]))
    assert status["calibration"] == "stored"


def test_a_camera_without_calibration_says_the_road_geometry_is_assumed(tmp_path, monkeypatch):
    got, status = _init(tmp_path, monkeypatch, {})
    assert "homography" not in got and status["calibration"] == "assumed" and not status["degraded"]


def test_a_calibration_that_cannot_be_used_is_reported_not_skipped(tmp_path, monkeypatch):
    got, status = _init(tmp_path, monkeypatch, {"pixel_pts": [[1, 1]], "world_pts": [[0, 0]]})
    assert "homography" not in got and status["degraded"] and "calibration" in status["degraded_reason"]


@pytest.mark.parametrize("fps,samples", [(25.0, 12), (3.0, 4)])
def test_the_velocity_window_is_a_length_of_time_not_a_count_at_the_source_rate(fps, samples):
    history = [{"t": i / fps} for i in range(30)]
    window = velocity_window(history, history[-1]["t"])
    assert len(window) == samples and window[-1] is history[-1]


def test_camera_motion_that_could_not_be_measured_is_not_reported_as_standing_still():
    det = LiveConflictDetector.__new__(LiveConflictDetector)
    det.camera_mode, det._last_ego, det.homography = "moving", None, np.eye(3)
    frame = np.zeros((480, 640, 3), np.uint8)
    assert det._update_live_odometry(frame, 0.0, []) is None              # nothing to compare with yet
    assert det._update_live_odometry(frame, 0.6, []) is None              # frames too far apart

    assert det._ego_velocity((1.0, 9.0, 9.1), 10.0) == (1.0, 9.0, "measured")
    assert det._ego_velocity(None, 10.8) == (1.0, 9.0, "held")            # briefly: keep the last value
    assert det._ego_velocity(None, 11.5) == (0.0, 0.0, "unmeasured")
    det.camera_mode = "static"
    assert det._ego_velocity(None, 30.0) == (0.0, 0.0, "static")
