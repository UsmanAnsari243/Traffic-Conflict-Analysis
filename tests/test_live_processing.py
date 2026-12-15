"""Live camera path: stored calibration (N-L-3), velocity window (N-L-14), unmeasured camera motion (PERF-3)."""
import json
import time

import cv2
import numpy as np
import pytest

from traffic_conflict.pipeline import camera_manager as cm
from traffic_conflict.pipeline.camera_manager import CameraSession
from traffic_conflict.pipeline.stream import LiveConflictDetector, velocity_window
from traffic_conflict.storage.db import upsert_camera
from traffic_conflict.trajectory.calibration import fit_homography

SQUARE = {"pixel_pts": [[100, 400], [540, 400], [420, 250], [220, 250]],
          "world_pts": [[-4, 5], [4, 5], [4, 30], [-4, 30]]}


def _init(tmp_path, monkeypatch, calibration):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "t.db"))
    # P6-6: pin balanced profile settings so low host free RAM (<2.2 GB) does not mark calibration tests degraded.
    monkeypatch.setattr(
        cm,
        "resolve_compute_profile",
        lambda mode: {
            "profile_id": "balanced",
            "mode_map": "balanced",
            "imgsz": 832,
            "tracker": "botsort",
            "frame_stride": 1,
            "max_workers": 2,
            "target_fps": 15.0,
            "multiscale": False,
            "degraded": False,
            "degraded_reasons": [],
        },
    )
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


class _UnmeasuredEgoDetector:
    def __init__(self, **_):
        self.latest_tracks = []
        self.ego_motion = "unmeasured"
        self.ego_speed_kmh = 42.5
        self.camera_mode = "moving"

    def process_frame(self, frame, timestamp=None):
        return frame, []


def test_camera_session_reports_null_ego_speed_when_ego_motion_is_unmeasured(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "t.db"))
    video = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (64, 48))
    assert writer.isOpened()
    frame = np.zeros((48, 64, 3), np.uint8)
    for _ in range(10):
        writer.write(frame)
    writer.release()

    session = CameraSession("cam-ego", source=str(video), detector_factory=_UnmeasuredEgoDetector)
    session.start()
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            snap = session.snapshot()
            if snap.get("frame", 0) > 0:
                break
            if not session.is_alive() and snap.get("state") in ("failed", "stopped"):
                break
            time.sleep(0.05)
        snap = session.snapshot()
    finally:
        session.stop()

    assert snap["frame"] > 0
    assert snap["ego_motion"] == "unmeasured"
    assert snap["ego_speed_kmh"] is None
    serialized = json.dumps(snap)
    assert '"ego_speed_kmh": null' in serialized
    assert json.loads(serialized)["ego_speed_kmh"] is None


def test_live_odometry_stride_invariance_and_large_gap_with_capture_pairs():
    from traffic_conflict.trajectory.calibration import default_homography

    rng = np.random.default_rng(11)
    w, h = 640, 360
    H = default_homography(w, h)
    g2p = np.linalg.inv(H)
    tex = cv2.GaussianBlur(rng.integers(0, 255, (1400, 800), dtype=np.uint8), (0, 0), 1.3)
    tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
    tex2world = np.array([[1 / 16.0, 0.0, -25.0], [0.0, 1 / 16.0, -5.0], [0.0, 0.0, 1.0]])

    true_v_mps = 12.0  # 43.2 km/h
    fps = 25.0
    dt_cap = 1.0 / fps

    def render_at(t_s: float) -> np.ndarray:
        w2c = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -(true_v_mps * t_s)], [0.0, 0.0, 1.0]])
        return cv2.warpPerspective(tex, g2p @ w2c @ tex2world, (w, h))

    for stride in (1, 4, 7):
        det = LiveConflictDetector.__new__(LiveConflictDetector)
        det.homography = H.copy()
        det.ego_speed_kmh = None
        det.camera_mode = "static"
        det._last_ego = None

        f0 = render_at(0.0)
        det._update_live_odometry(f0, 0.0, [])
        for step in range(1, 7):
            k = step * stride
            prev = render_at((k - 1) * dt_cap)
            curr = render_at(k * dt_cap)
            est = det._update_live_odometry(curr, k * dt_cap, [], prev_frame=prev, prev_dt=dt_cap)
            assert est is not None
        assert det.ego_speed_kmh is not None
        assert det.ego_speed_kmh == pytest.approx(true_v_mps * 3.6, rel=0.15)

    # Gap tolerance (PERF-3): processed dt = 0.65 s > 0.5 s still succeeds when prev_frame pair is supplied
    det_gap = LiveConflictDetector.__new__(LiveConflictDetector)
    det_gap.homography = H.copy()
    det_gap.ego_speed_kmh = None
    det_gap.camera_mode = "static"
    det_gap._last_ego = None
    det_gap._update_live_odometry(render_at(0.0), 0.0, [])
    est_gap = det_gap._update_live_odometry(
        render_at(0.65),
        0.65,
        [],
        prev_frame=render_at(0.65 - dt_cap),
        prev_dt=dt_cap,
    )
    assert est_gap is not None
    assert det_gap.ego_speed_kmh is not None
    assert det_gap.ego_speed_kmh == pytest.approx(true_v_mps * 3.6, rel=0.15)
