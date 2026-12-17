"""The browser's live view runs on the same camera engine as registered cameras (ARCH-2)."""
import io
import json
from unittest.mock import MagicMock

import cv2
import numpy as np

from traffic_conflict.pipeline import camera_manager as cm
from traffic_conflict.server import api_server
from traffic_conflict.storage.db import list_cameras, list_warnings


class _Detector:
    """Stands in for the model; reports one close pair on every frame."""
    ego_speed_kmh, camera_mode, ego_motion, world_origin, ml_scorer, ml_error = None, "static", "static", (0.0, 0.0), None, None

    def __init__(self, **_):
        self.latest_tracks = [{"id": i, "cls": "car", "x": float(i), "y": 0.0, "vx": 0.0, "vy": 0.0, "speed": 0.0} for i in (1, 2)]

    def process_frame(self, frame, timestamp=None):
        return frame, [{"id_a": 1, "id_b": 2, "risk": 80.0, "level": "high", "ttc": 0.8, "distance": 2.0,
                        "delta_v_kmh": 10.0, "vru_involved": False, "confidence": 0.9, "uncertainty_m": 0.3}]


def _handler(path):
    h = api_server.TrafficApiHandler.__new__(api_server.TrafficApiHandler)
    h.path, h.headers, h.wfile = path, {}, io.BytesIO()
    h.send_response, h.send_header, h.end_headers, h.send_error = MagicMock(), MagicMock(), MagicMock(), MagicMock()
    return h


def test_the_live_view_is_fed_by_a_camera_session(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    monkeypatch.setattr(cm, "LiveConflictDetector", _Detector)
    video = tmp_path / "data/raw/videos/a.mp4"
    video.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for _ in range(12):
        writer.write(np.zeros((120, 160, 3), np.uint8))
    writer.release()

    stream = _handler("/api/live-stream?source=raw/videos/a.mp4&mode=fast")
    stream.do_GET()
    stream.send_response.assert_called_with(200)
    assert stream.wfile.getvalue().count(b"--frame\r\n") >= 2

    telemetry = _handler("/api/live-telemetry")
    telemetry.do_GET()
    data = json.loads(telemetry.wfile.getvalue())
    assert data["running"] is False and data["source"] == "raw/videos/a.mp4" and data["frame"] >= 2
    assert data["vehicles"] == 2 and data["active_warnings"] == []          # none stays open after the stream
    logged = list_warnings(camera_id="live-view")
    assert [(w["track_a"], w["track_b"]) for w in logged] == [(1, 2)], "the warning lifecycle runs for the live view"
    assert data["recent_conflicts"][0]["id_a"] == 1
    assert list_cameras() == []          # a passing view is not added to the camera registry
    assert cm.GLOBAL_CAMERA_MANAGER.list_statuses() == []


def test_a_live_source_that_cannot_be_opened_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    monkeypatch.setattr(cm, "LiveConflictDetector", _Detector)
    bad = tmp_path / "data/bad.mp4"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not a video")
    stream = _handler("/api/live-stream?source=bad.mp4")
    stream.do_GET()
    stream.send_response.assert_called_with(503)
    assert "open" in json.loads(stream.wfile.getvalue())["error"].lower()


def test_the_overlay_frame_rate_is_not_replaced_by_the_file_frame_rate(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "t.db"))
    seen = []

    class _Rated(_Detector):
        current_fps = 4.0

        def process_frame(self, frame, timestamp=None):
            seen.append(self.current_fps)
            return super().process_frame(frame, timestamp)

    video = tmp_path / "a.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
    for _ in range(12):
        writer.write(np.zeros((120, 160, 3), np.uint8))
    writer.release()
    session = cm.CameraSession("c", source=str(video), detector_factory=_Rated, persist=False)
    session.start()
    session._proc_thread.join(timeout=30)
    session.stop()
    assert seen and set(seen) == {4.0}


def test_a_short_clip_is_shown_even_when_it_is_read_faster_than_it_is_processed(tmp_path, monkeypatch):
    import time

    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setattr(api_server, "ROOT", tmp_path)

    class _Slow(_Detector):
        def process_frame(self, frame, timestamp=None):
            time.sleep(0.3)
            return super().process_frame(frame, timestamp)

    monkeypatch.setattr(cm, "LiveConflictDetector", _Slow)
    video = tmp_path / "data/a.mp4"
    video.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 100.0, (160, 120))
    for _ in range(4):
        writer.write(np.zeros((120, 160, 3), np.uint8))
    writer.release()
    stream = _handler("/api/live-stream?source=a.mp4&mode=fast")
    stream.do_GET()
    assert stream.wfile.getvalue().count(b"--frame\r\n") >= 1
