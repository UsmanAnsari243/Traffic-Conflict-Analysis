"""Tests for trajectory prediction, stateful warning lifecycle, and multi-camera isolation."""
import queue
import time

import cv2
import numpy as np
import pytest

from traffic_conflict.pipeline import camera_manager as cm
from traffic_conflict.pipeline.camera_manager import (
    CameraLimitError,
    CameraManager,
    as_offline,
)
from traffic_conflict.pipeline.warnings import WarningLifecycleEngine
from traffic_conflict.trajectory.calibration import detect_calibration_drift
from traffic_conflict.trajectory.predictor import (
    predict_pair_interaction,
    predict_single_trajectory,
)


def test_trajectory_predictor_modes_and_uncertainty():
    st = {"x": 0.0, "y": 0.0, "vx": 10.0, "vy": 0.0, "speed": 10.0, "accel": -4.0, "heading": 0.0, "yaw_rate": 0.3}
    cv = predict_single_trajectory(st, horizon_s=2.0, dt_s=0.5, mode="constant_velocity")
    kd = predict_single_trajectory(st, horizon_s=2.0, dt_s=0.5, mode="kinematic_damped")
    ctrv = predict_single_trajectory(st, horizon_s=2.0, dt_s=0.5, mode="ctrv")
    assert cv["points"][-1]["x"] > kd["points"][-1]["x"]
    assert ctrv["points"][-1]["y"] > 0.5
    assert cv["points"][-1]["sigma_m"] > cv["points"][0]["sigma_m"]

    inter = predict_pair_interaction(
        {"x": 0.0, "y": 0.0, "vx": 12.0, "vy": 0.0, "speed": 12.0, "heading": 0.0},
        {"x": 16.0, "y": 0.0, "vx": 2.0, "vy": 0.0, "speed": 2.0, "heading": 0.0},
        horizon_s=2.5,
    )
    assert inter["is_prediction"] is True
    assert inter["min_predicted_dist_m"] < 5.0
    assert inter["predicted_conflict_prob"] > 0.3


def test_warning_lifecycle_dedup_escalation_and_resolution():
    eng = WarningLifecycleEngine(camera_id="cam_n", persist_frames=2, resolve_grace_s=1.0, expire_after_s=2.5, persist_to_db=False)

    # Single-frame weak flicker below critical does not alert
    r1 = eng.step(0.0, [{"id_a": 1, "id_b": 2, "risk": 40.0, "confidence": 0.85, "ttc": 2.2}])
    assert len(r1["active_warnings"]) == 0

    # Second persistent frame activates ONE warning_id
    r2 = eng.step(0.2, [{"id_a": 1, "id_b": 2, "risk": 44.0, "confidence": 0.85, "ttc": 2.0}])
    assert len(r2["active_warnings"]) == 1
    wid = r2["active_warnings"][0]["warning_id"]
    assert r2["active_warnings"][0]["state"] == "warning"

    # Continuous updates reuse same warning_id & escalate smoothly to critical
    r3 = eng.step(0.4, [{"id_a": 1, "id_b": 2, "risk": 78.0, "confidence": 0.90, "ttc": 0.9, "vru_involved": True}])
    assert len(r3["active_warnings"]) == 1
    assert r3["active_warnings"][0]["warning_id"] == wid
    assert r3["active_warnings"][0]["state"] == "critical"

    # Risk clears past grace window -> resolved
    eng.step(1.0, [{"id_a": 1, "id_b": 2, "risk": 5.0, "confidence": 0.90, "ttc": 9.0}])
    r_res = eng.step(2.1, [{"id_a": 1, "id_b": 2, "risk": 4.0, "confidence": 0.90, "ttc": 9.5}])
    assert len(r_res["active_warnings"]) == 0
    assert any(t["state"] == "resolved" for t in r_res["transitions"])


def _pin_balanced_camera_runtime(
    monkeypatch: pytest.MonkeyPatch, *, frame_stride: int = 1, max_workers: int = 2
) -> None:
    profile = {
        "profile_id": "balanced",
        "mode_map": "balanced",
        "imgsz": 832,
        "target_fps": 15.0,
        "frame_stride": frame_stride,
        "multiscale": False,
        "max_workers": max_workers,
        "tracker": "botsort",
        "degraded": False,
        "degraded_reasons": [],
    }
    monkeypatch.setattr(cm, "resolve_compute_profile", lambda mode="balanced": dict(profile))
    monkeypatch.setattr(
        cm,
        "resolve_profile_spec",
        lambda mode="balanced": {"weights": "yolo26n.pt", "profile": "balanced", "tracker": "botsort.yaml", "conf": 0.16},
    )
    monkeypatch.setattr(cm, "get_camera", lambda camera_id: None)
    monkeypatch.setattr(cm, "update_camera_Runtime_state", lambda *a, **k: None)


def test_calibration_drift_and_multi_camera_isolation(tmp_path, monkeypatch):
    import cv2

    _pin_balanced_camera_runtime(monkeypatch)

    rng = np.random.default_rng(7)
    base = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(40):
        x, y = int(rng.integers(30, 290)), int(rng.integers(20, 120))
        cv2.circle(base, (x, y), 4, (240, 240, 240), -1)

    same = detect_calibration_drift(base, base.copy())
    assert same["drift_detected"] is False

    shifted = np.roll(base, shift=25, axis=1)
    moved = detect_calibration_drift(base, shifted)
    assert moved["drift_detected"] is True

    # Write a tiny valid 5-frame AVI/MP4 clip and run two independent dummy-detector cameras concurrently
    clip = tmp_path / "mini.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for i in range(6):
        writer.write(np.full((120, 160, 3), 50 + i * 10, dtype=np.uint8))
    writer.release()

    class DummyDet:
        current_fps = 10.0
        ego_speed_kmh = None
        camera_mode = "static"
        def __init__(self) -> None:
            self.latest_tracks = [{"id": 1, "cls": "car", "speed_kmh": 30.0, "distance_m": 12.0, "risk": 0.0, "level": "safe"}]

        def process_frame(self, frame, timestamp=None):
            return frame, []

    mgr = CameraManager()
    s1 = mgr.start_camera("cam_a", source=str(clip), detector_factory=lambda **kw: DummyDet(), loop_file=False, max_frames=5)
    s2 = mgr.start_camera("cam_b", source=str(clip), detector_factory=lambda **kw: DummyDet(), loop_file=False, max_frames=5)
    deadline = time.monotonic() + 5.0
    while (s1.snapshot()["frame"] < 1 or s2.snapshot()["frame"] < 1) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert s1.snapshot()["camera_id"] == "cam_a"
    assert s2.snapshot()["camera_id"] == "cam_b"
    assert s1.snapshot()["frame"] >= 1 and s2.snapshot()["frame"] >= 1
    mgr.stop_all()


def test_evidence_min_ttc_is_never_a_placeholder():
    eng = WarningLifecycleEngine(camera_id="cam_ttc", persist_frames=1, persist_to_db=False)
    hot = {"id_a": 1, "id_b": 2, "risk": 70.0, "confidence": 0.9}
    first = eng.step(0.0, [{**hot, "ttc": None}])["active_warnings"][0]
    assert first["evidence"]["min_ttc_s"] is None
    eng.step(0.1, [{**hot, "ttc": 1.1}])
    later = eng.step(0.2, [{**hot, "ttc": None}])["active_warnings"][0]
    assert later["evidence"]["min_ttc_s"] == 1.1


def test_unmeasured_confidence_is_stored_as_null(tmp_path, monkeypatch):
    from traffic_conflict.storage.db import list_warnings

    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "conf.sqlite"))
    eng = WarningLifecycleEngine(camera_id="cam_conf", persist_frames=1)
    out = eng.step(0.0, [{"id_a": 1, "id_b": 2, "risk": 70.0, "confidence": None, "ttc": 1.0}])
    assert out["active_warnings"][0]["confidence"] is None
    assert out["active_warnings"][0]["state"] == "developing_risk"
    assert list_warnings()[0]["confidence"] is None


def test_acknowledgement_survives_until_a_higher_tier_and_then_resolves():
    eng = WarningLifecycleEngine(camera_id="cam_ack", persist_frames=1, persist_to_db=False)
    pair = {"id_a": 1, "id_b": 2, "confidence": 0.9}
    wid = eng.step(0.0, [{**pair, "risk": 40.0, "ttc": 2.2}])["active_warnings"][0]["warning_id"]
    eng.acknowledge(wid)
    same = eng.step(0.2, [{**pair, "risk": 40.0, "ttc": 2.2}])
    assert same["transitions"] == [] and same["active_warnings"] == []
    higher = eng.step(0.4, [{**pair, "risk": 90.0, "ttc": 0.6}])
    assert higher["active_warnings"][0]["state"] == "critical"
    eng.acknowledge(wid)
    eng.step(1.0, [{**pair, "risk": 4.0, "ttc": 9.0}])
    done = eng.step(3.0, [{**pair, "risk": 4.0, "ttc": 9.0}])
    assert done["transitions"][0]["state"] == "resolved"


def test_warning_persistence_needs_consecutive_hits_and_clears_or_closes():
    hot = {"id_a": 1, "id_b": 2, "risk": 40.0, "confidence": 0.9, "ttc": 2.2}
    eng = WarningLifecycleEngine(camera_id="cam_gap", persist_frames=2, persist_to_db=False)
    eng.step(0.0, [hot])
    assert eng.step(600.0, [hot])["active_warnings"] == []      # an isolated hit long ago does not count
    assert eng.step(600.1, [hot])["active_warnings"]
    cleared = eng.step(602.0, [], visible_ids={1, 2})["transitions"]
    assert cleared[0]["reason"] == "risk_cleared"
    eng.step(603.0, [hot])
    eng.step(603.1, [hot])
    assert eng.close()[0]["state"] == "expired" and eng.step(603.2, [])["active_warnings"] == []


class _QuietDetector:
    def __init__(self, fail=False):
        self.frames = 0
        self.fail = fail
        self.latest_tracks = [None] if not fail else 5        # an int here breaks the loop after detection

    def process_frame(self, frame, timestamp=None):
        self.frames += 1
        return frame, []


def _clip(path, frames=20, fps=20.0):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for _ in range(frames):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    return str(path)


def test_file_camera_is_paced_and_restarts_only_after_ending_on_its_own(tmp_path, monkeypatch):
    _pin_balanced_camera_runtime(monkeypatch)
    mgr = CameraManager()
    det = _QuietDetector()
    args = {"source": _clip(tmp_path / "c.mp4"), "detector_factory": lambda **kw: det}
    started = time.monotonic()
    sess = mgr.get_or_start("cam_pace", **args)
    while sess.is_alive() and time.monotonic() - started < 10:
        time.sleep(0.02)
    assert time.monotonic() - started >= 0.8        # 20 frames at 20 fps
    assert det.frames >= 15                         # unpaced, the queue dropped nearly all of them
    assert mgr.get_or_start("cam_pace", **args) is not sess
    mgr.stop_camera("cam_pace")
    stopped = mgr.get_session("cam_pace")
    assert mgr.get_or_start("cam_pace", **args) is stopped


def test_camera_limit_and_crash_after_detection(tmp_path, monkeypatch):
    _pin_balanced_camera_runtime(monkeypatch, max_workers=2)
    mgr = CameraManager()
    clip = _clip(tmp_path / "l.mp4", frames=200)
    for cid in ("a", "b"):
        mgr.start_camera(cid, source=clip, detector_factory=lambda **kw: _QuietDetector())
    with pytest.raises(CameraLimitError):
        mgr.start_camera("c", source=clip, detector_factory=lambda **kw: _QuietDetector())
    mgr.stop_all()
    sess = mgr.start_camera("d", source=clip, detector_factory=lambda **kw: _QuietDetector(fail=True))
    deadline = time.monotonic() + 5
    while sess.is_alive() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert sess.snapshot()["state"] == "failed" and not sess.is_alive()


def test_stored_running_state_without_a_session_reads_stopped():
    assert as_offline({"status": "running"})["status"] == "stopped"
    assert as_offline({"status": "failed"})["status"] == "failed"


def test_finished_and_vanished_pairs_leave_no_bookkeeping(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "w.sqlite"))
    eng = WarningLifecycleEngine(camera_id="cam_mem", persist_frames=1, resolve_grace_s=0.5, expire_after_s=1.0)
    for i in range(40):
        t = i * 2.0
        eng.step(t, [{"id_a": i, "id_b": i + 1000, "risk": 40.0, "confidence": 0.9, "ttc": 2.0}])
    eng.step(1000.0, [])
    assert not eng._active and not eng._pending_hits and not eng._last_db_flush


@pytest.mark.parametrize(
    "stride, frame_indices, expected_init, expected_checks",
    [
        (7, list(range(1, 316)), 7, [154, 301]),
        (4, list(range(1, 311)), 4, [152, 300]),
        (1, list(range(306)), 0, [150, 300]),
        (1, [0, 1, 149, 151, 299, 302, 303], 0, [151, 302]),
        (1, [0, 1, 310, 311, 460], 0, [310, 460]),
    ],
)
def test_drift_check_handles_frame_strides_and_dropped_frames(
    monkeypatch, stride, frame_indices, expected_init, expected_checks
):
    rng = np.random.default_rng(7)
    base = np.full((240, 320, 3), 90, dtype=np.uint8)
    for _ in range(120):
        x, y = int(rng.uniform(0, 300)), int(rng.uniform(0, 220))
        cv2.rectangle(
            base,
            (x, y),
            (x + int(rng.uniform(6, 18)), y + int(rng.uniform(6, 18))),
            tuple(int(c) for c in rng.uniform(0, 255, 3)),
            -1,
        )
    shifted = cv2.warpAffine(base, np.float32([[1, 0, 25], [0, 1, 0]]), (320, 240), borderMode=cv2.BORDER_REPLICATE)

    init_frames: list[int] = []
    checked_frames: list[int] = []
    idx_by_id: dict[int, int] = {}
    keep_refs: list[np.ndarray] = []

    class _TrackedDriftMonitor(cm.DriftMonitor):
        def __init__(self, ref_frame):
            init_frames.append(idx_by_id[id(ref_frame)])
            super().__init__(ref_frame)

        def check(self, frame):
            checked_frames.append(idx_by_id[id(frame)])
            return super().check(frame)

    _pin_balanced_camera_runtime(monkeypatch, frame_stride=stride)
    monkeypatch.setattr(cm, "DriftMonitor", _TrackedDriftMonitor)

    sess = cm.CameraSession("cam_drift", source="0", detector_factory=lambda **kw: _QuietDetector(), persist=False)
    sess._frame_q = queue.Queue()
    for idx in frame_indices:
        src = base if idx <= expected_init else shifted
        frame_view = src.view()
        keep_refs.append(frame_view)
        idx_by_id[id(frame_view)] = idx
        sess._frame_q.put((idx, time.monotonic(), frame_view))

    sess._stop_event.set()
    sess._process_frames()

    assert init_frames == [expected_init]
    assert checked_frames == expected_checks
    assert sess.snapshot()["calibration_drift"] is True
