"""/health says whether analysis can actually run, not only that the server answers."""
import io
import json
from unittest.mock import MagicMock

from traffic_conflict.server import api_server


def _health():
    h = api_server.TrafficApiHandler.__new__(api_server.TrafficApiHandler)
    h.path, h.headers, h.wfile = "/health", {}, io.BytesIO()
    h.send_response, h.send_header, h.end_headers, h.send_error = MagicMock(), MagicMock(), MagicMock(), MagicMock()
    h.do_GET()
    return json.loads(h.wfile.getvalue())


def test_health_lists_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    body = _health()
    assert body["status"] == "ok" and body["ready"] is False
    assert set(body["missing"]) == {"risk_model", "detector_weights"}


def test_health_is_ready_when_both_are_present(tmp_path, monkeypatch):
    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    (tmp_path / "models/risk").mkdir(parents=True)
    (tmp_path / "models/risk/gbm.joblib").write_bytes(b"x")
    monkeypatch.setattr(api_server, "_detector_weights_present", lambda: True)
    body = _health()
    assert body["ready"] is True and body["missing"] == []


def test_detector_weights_present_resolves_against_root(tmp_path, monkeypatch):
    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    assert api_server._detector_weights_present() is False
    weights = api_server.resolve_profile_spec("balanced")["weights"]
    from pathlib import Path
    det_dir = tmp_path / "models" / "detector"
    det_dir.mkdir(parents=True)
    (det_dir / Path(weights).name).write_bytes(b"stub")
    assert api_server._detector_weights_present() is True
