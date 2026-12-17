"""Regression tests for defects found by the independent re-audit."""
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from traffic_conflict.server import api_server

ROOT = Path(__file__).resolve().parents[1]


def _handler(headers, path="/api/predict", bind="127.0.0.1"):
    handler = api_server.TrafficApiHandler.__new__(api_server.TrafficApiHandler)
    handler.path, handler.headers, handler.client_address = path, headers, ("127.0.0.1", 1)
    handler.server = SimpleNamespace(server_address=(bind, 8000))
    handler.sent = []
    handler._send_json = lambda body, status=200: handler.sent.append(status)
    handler._handle_predict = lambda: handler.sent.append(200)
    return handler


@pytest.mark.parametrize("headers, status", [
    ({"Host": "localhost:8000"}, 200),
    ({"Host": "localhost:8000", "Origin": "http://localhost:8000"}, 200),
    ({"Host": "abc.trycloudflare.com", "Origin": "https://abc.trycloudflare.com"}, 200),
    ({"Host": "localhost:8000", "Origin": "https://x.colab.googleusercontent.com", "Sec-Fetch-Site": "same-origin"}, 200),
    ({"Host": "localhost:8000", "Origin": "https://evil.example"}, 403),
    ({"Host": "localhost:8000", "Origin": "null", "Sec-Fetch-Site": "cross-site"}, 403),
    ({"Host": "evil.example:8000", "Origin": "http://evil.example:8000"}, 403),
])
def test_foreign_pages_cannot_post(headers, status):
    handler = _handler(headers)
    handler.do_POST()
    assert handler.sent == [status]


@pytest.mark.parametrize("path", ["/api/live-stream", "/api/v1/cameras/cam1/stream"])
def test_cross_site_pages_cannot_start_a_stream(path):
    handler = _handler({"Host": "localhost:8000", "Sec-Fetch-Site": "cross-site"}, path=path)
    handler.do_GET()
    assert handler.sent == [403]


def test_camera_start_never_downloads_missing_weights(monkeypatch, tmp_path):
    from traffic_conflict.pipeline import stream

    loaded = []
    monkeypatch.setattr(stream, "YOLO", lambda w: loaded.append(w))
    monkeypatch.setattr(stream, "resolve_weights", lambda w, **k: str(tmp_path / Path(w).name))
    with pytest.raises(FileNotFoundError, match="not installed"):
        stream.LiveConflictDetector(weights="yolo26s.pt")
    assert loaded == []


def test_deleted_camera_is_not_recreated_by_its_worker(monkeypatch):
    from traffic_conflict.pipeline import camera_manager as cm

    writes = []
    monkeypatch.setattr(cm, "update_camera_Runtime_state", lambda *a, **k: writes.append(a))
    sess = cm.CameraSession("gone", source="x.mp4", allow_private_network=False)
    sess._set_state("running")
    sess.forget()
    sess._set_state("stopped")
    assert len(writes) == 1


def test_simultaneous_starts_respect_the_camera_limit(monkeypatch):
    from traffic_conflict.pipeline import camera_manager as cm

    alive = set()

    def slow_start(self):
        time.sleep(0.02)
        alive.add(self.camera_id)

    monkeypatch.setattr(cm.CameraSession, "start", slow_start)
    monkeypatch.setattr(cm.CameraSession, "is_alive", lambda self: self.camera_id in alive)
    monkeypatch.setattr(cm, "resolve_compute_profile", lambda mode: {"max_workers": 2})
    manager, refused = cm.CameraManager(), []

    def start(i):
        try:
            manager.start_camera(f"c{i}", source="x.mp4", allow_private_network=False)
        except cm.CameraLimitError:
            refused.append(i)

    threads = [threading.Thread(target=start, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(alive) == 2 and len(refused) == 6


def test_previous_model_is_kept_before_retraining(tmp_path):
    import run_all

    model = tmp_path / "gbm.joblib"
    model.write_bytes(b"old")
    model.with_suffix(".json").write_text("{}")
    run_all.keep_previous_model(model)
    assert model.read_bytes() == b"old"
    assert sorted(p.suffix for p in tmp_path.glob("gbm_previous_*")) == [".joblib", ".json"]


def test_live_stream_has_no_frame_limit_unless_asked():
    assert api_server._requested_frame_cap({"loop": ["1"]}) is None
    assert api_server._requested_frame_cap({"max_frames": ["2"]}) == 2
    assert api_server._requested_frame_cap({"max_frames": ["50000"]}) == 50000


def test_warning_persistence_needs_consecutive_frames():
    from traffic_conflict.pipeline.warnings import WarningLifecycleEngine

    engine = WarningLifecycleEngine(persist_to_db=False, persist_frames=2)
    hit = [{"id_a": 1, "id_b": 2, "risk": 50.0, "ttc": 2.0, "confidence": 0.9}]
    for i, interactions in enumerate([hit, [], hit, [], hit]):
        out = engine.step(i * 0.1, interactions)
        assert not out["transitions"]
    assert engine.step(0.5, hit)["transitions"]


def test_acknowledging_an_expired_warning_does_not_reopen_it(tmp_path):
    from traffic_conflict.storage.db import update_warning_state, upsert_warning

    db = tmp_path / "w.sqlite"
    upsert_warning({"warning_id": "w1", "camera_id": "c", "state": "expired", "event_type": "x"}, db_path=db)
    assert update_warning_state("w1", "acknowledged", db_path=db)["state"] == "expired"
    assert update_warning_state("missing", "acknowledged", db_path=db) is None


def test_empty_result_is_reported_alongside_other_warnings():
    warnings = ["Camera motion was large."]
    api_server._note_no_road_users(warnings)
    assert len(warnings) == 2 and "No road users" in warnings[-1]


def test_sumo_person_and_vehicle_ids_never_merge(tmp_path):
    from traffic_conflict.simulation.sumo_runner import fcd_to_trajectories

    fcd = tmp_path / "fcd.xml"
    fcd.write_text(
        '<fcd-export><timestep time="0.00"><person id="0" x="0" y="0" speed="1" angle="0"/></timestep>'
        '<timestep time="1.00"><vehicle id="0" x="50" y="0" speed="5" angle="90" type="car" lane="e_0"/></timestep>'
        "</fcd-export>")
    assert fcd_to_trajectories(str(fcd), "s").track_id.nunique() == 2


def test_sumo_ground_truth_skips_non_numeric_ids(tmp_path):
    from traffic_conflict.simulation.sumo_runner import parse_ground_truth

    ssm = tmp_path / "ssm.xml"
    ssm.write_text('<SSMLog><conflict begin="0" end="1" ego="flow.0" foe="2">'
                   '<minTTC time="0.5" value="0.4"/></conflict></SSMLog>')
    with pytest.warns(UserWarning, match="non-numeric"):
        assert parse_ground_truth(str(ssm), None, "s").empty


def test_ml_scorer_failure_is_recorded_and_logged_once(caplog):
    from traffic_conflict.pipeline.stream import LiveConflictDetector

    detector = LiveConflictDetector.__new__(LiveConflictDetector)
    detector._note_ml_failure(ValueError("bad features"))
    detector._note_ml_failure(ValueError("bad features"))
    assert "rule score" in detector.ml_error
    assert len([r for r in caplog.records if "ML risk scorer" in r.message]) == 1


@pytest.mark.parametrize("message", [
    "cannot open E:\\data\\clip.mp4", "cannot open /opt/app/models/x.pt", "No such file: '/srv/x/y'"])
def test_error_messages_hide_absolute_paths(message):
    assert api_server.safe_error_message(ValueError(message), "failed") == "failed"


def test_relative_paths_stay_readable_and_absolute_ones_are_shortened():
    assert "models/risk" in api_server.safe_error_message(ValueError("models/risk/gbm.joblib is missing"))
    assert api_server._public_path(api_server.ROOT / "data" / "raw" / "a.mp4") == "data/raw/a.mp4"
    assert api_server._public_path(ROOT.anchor + "elsewhere/b.mp4") == "b.mp4"


def test_non_numeric_prediction_input_is_a_client_error():
    handler = _handler({})
    handler._read_json_body = lambda: ({"dist": "far"}, None)
    api_server.TrafficApiHandler._handle_predict(handler)
    assert handler.sent == [400]


def test_an_error_mid_stream_does_not_write_a_second_response():
    handler = _handler({})

    @api_server._guard_route
    def broken_stream(self):
        self._response_started = True
        raise RuntimeError("detector died")

    broken_stream(handler)
    assert handler.sent == [] and handler.close_connection


def test_upload_refuses_files_that_are_not_video(tmp_path, monkeypatch):
    import io

    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    body = (b'--BB\r\nContent-Disposition: form-data; name="video"; filename="run.exe"\r\n\r\nMZ\r\n--BB--\r\n')
    handler = _handler({"Content-Type": "multipart/form-data; boundary=BB", "Content-Length": str(len(body))})
    handler.rfile = io.BytesIO(body)
    handler._handle_upload()
    assert handler.sent == [415]
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_timeline_reports_a_missing_ttc_as_null():
    import numpy as np
    import pandas as pd

    pairs = pd.DataFrame({"t": [0.0, 0.1], "risk": [10.0, 12.0], "ttc": [np.inf, np.inf]})
    assert [b["min_ttc"] for b in api_server._build_timeline(pairs, pd.DataFrame())] == [None]


def test_camera_stream_route_is_rate_limited(monkeypatch):
    monkeypatch.setattr(api_server, "_COMPUTE_LIMITER", api_server.SlidingWindowRateLimiter(max_requests=1, window_s=60))
    handler = _handler({"Host": "localhost:8000"}, path="/api/v1/cameras/c1/stream")
    handler.do_GET()
    handler.do_GET()
    assert handler.sent[-1] == 429
