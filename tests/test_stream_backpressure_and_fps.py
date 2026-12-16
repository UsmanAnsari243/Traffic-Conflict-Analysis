"""Tests for bounded-queue backpressure, stale-frame eviction, FPS/latency budgets, and remote fallback."""
from __future__ import annotations

import base64
import time
import tracemalloc

import cv2
import numpy as np

from traffic_conflict.pipeline import camera_manager as cm
from traffic_conflict.pipeline.camera_manager import CameraSession
from traffic_conflict.pipeline.live_dashcam import LiveDashcamPipeline
from traffic_conflict.pipeline.tts_scheduler import TTSScheduler


class _SlowDummyDetector:
    def __init__(self, delay_s: float = 0.06, **_kwargs):
        self.delay_s = delay_s
        self.latest_tracks = [
            {
                "id": 1,
                "cls": "car",
                "conf": 0.9,
                "x": 0.0,
                "y": 14.0,
                "vx": 0.0,
                "vy": 2.0,
                "speed": 2.0,
                "speed_kmh": 7.2,
                "distance_m": 14.0,
                "measurement_validity": "valid",
                "box": [280, 180, 360, 260],
            }
        ]
        self.ego_motion = "measured"
        self.ego_speed_kmh = 40.0
        self.camera_mode = "moving"
        self.world_origin = (0.0, 0.0)
        self._user_homography = True
        self._last_ego = (0.0, 0.0, 11.1)
        self.current_fps = 15.0

    def process_frame(self, frame, timestamp=None):
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        return frame, []


def test_bounded_queue_evicts_stale_frames_with_bounded_memory():
    det = _SlowDummyDetector(delay_s=0.04)
    pipe = LiveDashcamPipeline(
        mode="lightweight",
        detector=det,
        queue_maxsize=2,
        fps_budget=10.0,
        latency_budget_ms=100.0,
    )

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    tracemalloc.start()
    try:
        # Burst-push 40 frames rapidly into maxsize=2 queue without draining
        for i in range(40):
            pipe.push_frame(frame, timestamp_s=i * 0.03, frame_idx=i + 1)
            assert pipe.metrics()["queue_depth"] <= 2

        cur_bytes, _peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert pipe.dropped_frames == 38
    assert pipe.metrics()["queue_depth"] == 2
    # No unbounded frame retention in Python allocations (< 5 MB for 40 pushed frames)
    assert cur_bytes < 5 * 1024 * 1024

    # Drain the remaining 2 frames
    out1 = pipe.process_next(timeout_s=0.2)
    out2 = pipe.process_next(timeout_s=0.2)
    assert out1 is not None and out2 is not None
    assert out1["frame_idx"] == 39 and out2["frame_idx"] == 40


def test_fps_latency_budgets_and_degraded_state():
    # Slow detector (~120 ms/frame -> ~8.3 FPS < 0.6 * 25 = 15 FPS) triggers degraded=True after warmup
    slow_det = _SlowDummyDetector(delay_s=0.12)
    pipe = LiveDashcamPipeline(
        mode="high_performance",
        detector=slow_det,
        fps_budget=25.0,
        latency_budget_ms=40.0,
        degraded_fps_ratio=0.6,
    )
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    for i in range(6):
        res = pipe.process_frame(frame, timestamp_s=i * 0.04, frame_idx=i + 1)
    m = res["metrics"]
    assert m["degraded"] is True
    assert m["degraded_reason"] is not None
    assert m["processing_fps"] < 15.0
    assert m["p50_latency_ms"] >= 100.0
    assert m["p95_latency_ms"] >= m["p50_latency_ms"]

    # Fast detector meets lightweight budget without degraded flag
    fast_det = _SlowDummyDetector(delay_s=0.0)
    fast_pipe = LiveDashcamPipeline(mode="lightweight", detector=fast_det, fps_budget=10.0)
    for i in range(6):
        fast_res = fast_pipe.process_frame(frame, timestamp_s=i * 0.1, frame_idx=i + 1)
    assert fast_res["metrics"]["degraded"] is False
    assert fast_res["metrics"]["processing_fps"] >= 10.0


def test_camera_session_remote_inference_and_local_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "cam.sqlite"))
    monkeypatch.setattr(
        cm,
        "resolve_compute_profile",
        lambda mode: {
            "profile_id": "balanced",
            "mode_map": "balanced",
            "imgsz": 640,
            "tracker": "botsort",
            "frame_stride": 1,
            "max_workers": 2,
            "target_fps": 15.0,
            "multiscale": False,
            "degraded": False,
            "degraded_reasons": [],
        },
    )

    clip = tmp_path / "dash.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (160, 120))
    frame_img = np.full((120, 160, 3), 64, dtype=np.uint8)
    for _ in range(12):
        writer.write(frame_img)
    writer.release()

    ok_enc, jpg = cv2.imencode(".jpg", frame_img)
    assert ok_enc
    jpg_b64 = base64.b64encode(jpg.tobytes()).decode("ascii")

    class _MockRemoteClient:
        def __init__(self) -> None:
            self.calls = 0
            self.circuit_state = "closed"
            self.last_rtt_ms = 12.5

        def is_available(self) -> bool:
            return self.circuit_state != "open"

        def infer_frame(self, frame, **kwargs):
            self.calls += 1
            if self.calls >= 3:
                self.circuit_state = "open"
                raise TimeoutError("remote timeout")
            return {
                "camera_id": kwargs.get("camera_id", "dash_cam"),
                "frame_idx": kwargs.get("frame_idx", 1),
                "timestamp_s": kwargs.get("timestamp_s", 0.0),
                "device": "cuda:0",
                "inference_ms": 11.4,
                "ego_speed_kmh": 48.0,
                "camera_mode": "moving",
                "tracks": [
                    {
                        "id": 7,
                        "cls": "car",
                        "conf": 0.91,
                        "x": 0.0,
                        "y": 15.0,
                        "vx": 0.0,
                        "vy": 3.0,
                        "speed": 3.0,
                        "distance_m": 15.0,
                        "measurement_validity": "valid",
                    }
                ],
                "conflicts": [],
                "annotated_jpeg_b64": jpg_b64,
            }

    remote = _MockRemoteClient()
    sess = CameraSession(
        "dash_cam",
        source=str(clip),
        mode="balanced",
        detector_factory=lambda **kw: _SlowDummyDetector(delay_s=0.0),
        remote_client=remote,
        persist=False,
    )
    sess.start()
    seen_backends: set[str] = set()
    try:
        deadline = time.monotonic() + 8.0
        while sess.is_alive() and time.monotonic() < deadline:
            snap = sess.snapshot()
            if snap.get("frame", 0) >= 1:
                seen_backends.add(str(snap.get("inference_backend")))
            if "remote_gpu" in seen_backends and "fallback_local" in seen_backends:
                break
            time.sleep(0.02)
        sess._proc_thread.join(timeout=4.0)
        final_snap = sess.snapshot()
    finally:
        sess.stop()

    assert "remote_gpu" in seen_backends
    assert "fallback_local" in seen_backends or final_snap["inference_backend"] == "fallback_local"
    assert final_snap["remote_circuit_state"] == "open"
    for key in (
        "directional_alerts",
        "guidance",
        "tts_events",
        "tts_stats",
        "inference_backend",
        "remote_rtt_ms",
        "remote_circuit_state",
    ):
        assert key in final_snap


def _write_dummy_clip(path, *, frames: int = 12) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (160, 120))
    frame_img = np.full((120, 160, 3), 64, dtype=np.uint8)
    for _ in range(frames):
        writer.write(frame_img)
    writer.release()


def _mock_balanced_profile(monkeypatch):
    monkeypatch.setattr(
        cm,
        "resolve_compute_profile",
        lambda mode: {
            "profile_id": "balanced",
            "mode_map": "balanced",
            "imgsz": 640,
            "tracker": "botsort",
            "frame_stride": 1,
            "max_workers": 2,
            "target_fps": 15.0,
            "multiscale": False,
            "degraded": False,
            "degraded_reasons": [],
        },
    )


def test_camera_session_init_detector_wires_guidance_and_tts_and_respects_configure_tts(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "cam_tts.sqlite"))
    _mock_balanced_profile(monkeypatch)

    captured_kwargs = {}

    class _FakeLiveDetector:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)
            self.ml_scorer = None

    monkeypatch.setattr(cm, "LiveConflictDetector", _FakeLiveDetector)
    monkeypatch.setattr(cm, "resolve_profile_spec", lambda m: {"weights": "w.pt", "conf": 0.25, "tracker": "botsort", "profile": m})

    sess_wire = CameraSession("wire_cam", source="0", mode="balanced", persist=False)
    det_wired = sess_wire._init_detector()
    assert isinstance(det_wired, _FakeLiveDetector)
    assert captured_kwargs["guidance_engine"] is sess_wire._guidance_engine
    assert captured_kwargs["tts_scheduler"] is sess_wire._tts_scheduler
    assert captured_kwargs["enable_guidance"] is False

    # Detector that populates latest_guidance and has its own tts_scheduler still respects CameraSession.configure_tts
    clip = tmp_path / "tts_clip.avi"
    _write_dummy_clip(clip, frames=20)

    class _GuidedDetector(_SlowDummyDetector):
        def __init__(self):
            super().__init__(delay_s=0.01)
            self.tts_scheduler = TTSScheduler(preset="Balanced", enabled=True)
            self.latest_guidance = {}
            self.latest_tts_events = []
            self.calls = 0

        def process_frame(self, frame, timestamp=None):
            self.calls += 1
            alert = {
                "track_id": 10 + self.calls,
                "severity": "caution",
                "zone": "front",
                "cls": "car",
                "cls_spoken": "car",
                "distance_m": 18.0,
                "ttc_ego_s": 3.0,
                "confidence": 0.9,
                "recommended_speed_kmh": 30.0,
                "parked_static": False,
            }
            self.latest_guidance = {
                "highest_severity": "caution",
                "action": "ease_off",
                "instruction": "Ease off, car ahead",
                "recommended_speed_kmh": 30.0,
                "directional_alerts": [alert],
                "zones": {},
            }
            self.latest_tts_events = [{"event_id": "det_evt", "severity": "caution", "text": "bypass"}]
            return frame, []

    det_instance = _GuidedDetector()
    sess = CameraSession(
        "guided_cam",
        source=str(clip),
        mode="balanced",
        loop_file=True,
        detector_factory=lambda **kw: det_instance,
        tts_preset="Balanced",
        tts_enabled=True,
        persist=False,
    )
    sess.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if sess.snapshot().get("frame", 0) >= 2:
                break
            time.sleep(0.02)

        stats_ao = sess.configure_tts(preset="Alert-Only")
        assert stats_ao["preset"] == "Alert-Only"
        assert det_instance.tts_scheduler.preset == "Alert-Only"

        # Wait a few frames in Alert-Only: caution must be suppressed, never bypassed via latest_tts_events
        frame_before = sess.snapshot()["frame"]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            snap = sess.snapshot()
            if snap["frame"] >= frame_before + 3:
                assert snap["tts_events"] == []
                assert snap["tts_stats"]["preset"] == "Alert-Only"
                break
            time.sleep(0.02)

        stats_off = sess.configure_tts(enabled=False)
        assert stats_off["enabled"] is False
        assert det_instance.tts_scheduler.enabled is False
        frame_off = sess.snapshot()["frame"]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            snap = sess.snapshot()
            if snap["frame"] >= frame_off + 2:
                assert snap["tts_events"] == []
                assert snap["tts_stats"]["enabled"] is False
                break
            time.sleep(0.02)
    finally:
        sess.stop()


def test_camera_session_remote_mode_respects_configure_tts_and_updates_stats(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "cam_remote_tts.sqlite"))
    _mock_balanced_profile(monkeypatch)

    clip = tmp_path / "remote_tts.avi"
    _write_dummy_clip(clip, frames=20)
    frame_img = np.full((120, 160, 3), 64, dtype=np.uint8)
    ok_enc, jpg = cv2.imencode(".jpg", frame_img)
    assert ok_enc
    jpg_b64 = base64.b64encode(jpg.tobytes()).decode("ascii")

    class _GuidanceRemoteClient:
        def __init__(self) -> None:
            self.calls = 0
            self.circuit_state = "closed"
            self.last_rtt_ms = 5.0

        def is_available(self) -> bool:
            return True

        def infer_frame(self, frame, **kwargs):
            self.calls += 1
            return {
                "camera_id": "remote_tts_cam",
                "frame_idx": kwargs.get("frame_idx", self.calls),
                "timestamp_s": kwargs.get("timestamp_s", 0.0),
                "device": "cuda:0",
                "ego_speed_kmh": 50.0,
                "camera_mode": "moving",
                "tracks": [],
                "conflicts": [],
                "annotated_jpeg_b64": jpg_b64,
                "guidance": {
                    "highest_severity": "critical",
                    "action": "brake_now",
                    "instruction": "Brake now! Pedestrian ahead at 5 metres",
                    "recommended_speed_kmh": 0.0,
                    "directional_alerts": [
                        {
                            "track_id": 500 + self.calls,
                            "severity": "critical",
                            "zone": "front",
                            "cls": "person",
                            "cls_spoken": "pedestrian",
                            "distance_m": 5.0,
                            "ttc_ego_s": 0.8,
                            "confidence": 0.92,
                            "recommended_speed_kmh": 0.0,
                            "parked_static": False,
                        }
                    ],
                    "zones": {},
                },
                "tts_events": [{"event_id": "remote_bypass", "severity": "critical", "text": "should_not_bypass"}],
            }

    sess = CameraSession(
        "remote_tts_cam",
        source=str(clip),
        mode="balanced",
        loop_file=True,
        remote_client=_GuidanceRemoteClient(),
        tts_enabled=False,
        persist=False,
    )
    sess.start()
    try:
        # While muted, remote tts_events must NOT bypass local TTSScheduler
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            snap = sess.snapshot()
            if snap.get("frame", 0) >= 2:
                assert snap["tts_events"] == []
                assert snap["tts_stats"]["enabled"] is False
                assert snap["tts_stats"]["spoken_count"] == 0
                break
            time.sleep(0.02)

        # Enable locally -> TTSScheduler evaluates remote directional_alerts and updates tts_stats
        sess.configure_tts(enabled=True, preset="Conservative")
        seen_local_evt = False
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            snap = sess.snapshot()
            if snap.get("tts_events") and snap["tts_stats"]["spoken_count"] >= 1:
                assert snap["tts_events"][0]["event_id"] != "remote_bypass"
                assert snap["tts_stats"]["preset"] == "Conservative"
                seen_local_evt = True
                break
            time.sleep(0.02)
        assert seen_local_evt
    finally:
        sess.stop()


def test_camera_session_set_homography_updates_active_detector(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "cam_h.sqlite"))
    _mock_balanced_profile(monkeypatch)

    clip = tmp_path / "homog.avi"
    _write_dummy_clip(clip, frames=20)

    class _HomographyDetector(_SlowDummyDetector):
        def __init__(self):
            super().__init__(delay_s=0.01)
            self.homography = np.eye(3, dtype=np.float64)
            self._user_homography = False

    det_obj = _HomographyDetector()
    sess = CameraSession(
        "homog_cam",
        source=str(clip),
        mode="balanced",
        loop_file=True,
        detector_factory=lambda **kw: det_obj,
        persist=False,
    )

    h_initial = np.diag([2.0, 2.0, 1.0]).astype(np.float64)
    sess.set_homography(h_initial)
    assert sess.snapshot()["calibration"] == "stored"

    sess.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if sess.snapshot().get("frame", 0) >= 2:
                break
            time.sleep(0.02)
        assert np.allclose(det_obj.homography, h_initial)
        assert det_obj._user_homography is True

        h_updated = np.diag([3.5, 1.5, 1.0]).astype(np.float64)
        sess.set_homography(h_updated)
        assert np.allclose(det_obj.homography, h_updated)
        assert det_obj._user_homography is True
    finally:
        sess.stop()
    assert sess._detector is None


def test_camera_session_snapshot_reports_queue_depth(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "cam_q.sqlite"))
    sess = CameraSession("q_cam", source="0", mode="balanced", persist=False)
    assert sess.snapshot()["queue_depth"] == 0

    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    sess._enqueue_latest(1, time.monotonic(), frame)
    assert sess.snapshot()["queue_depth"] == 1
    sess._enqueue_latest(2, time.monotonic(), frame)
    assert sess.snapshot()["queue_depth"] == 2
    sess._enqueue_latest(3, time.monotonic(), frame)
    assert sess.snapshot()["queue_depth"] == 2
    sess._frame_q.get_nowait()
    assert sess.snapshot()["queue_depth"] == 1
    sess._frame_q.get_nowait()
    assert sess.snapshot()["queue_depth"] == 0
