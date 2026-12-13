"""Start-up token gate, request limits, and one run with a real detector when its weight is present."""
from pathlib import Path

import numpy as np
import pytest

from traffic_conflict.server import api_server

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("token, message", [("", "without TCA_API_TOKEN"), ("short", "at least 32 bytes")])
def test_non_loopback_bind_is_refused_without_a_strong_token(monkeypatch, token, message):
    monkeypatch.setenv("TCA_API_TOKEN", token)
    monkeypatch.setattr(api_server, "_ApiServer", lambda *a, **k: pytest.fail("socket was opened"))
    with pytest.raises(RuntimeError, match=message):
        api_server.run_server(port=0, host="0.0.0.0")


def test_compute_routes_are_rate_limited(monkeypatch):
    limiter = api_server.SlidingWindowRateLimiter(max_requests=1, window_s=60)
    monkeypatch.setattr(api_server, "_COMPUTE_LIMITER", limiter)
    handler = api_server.TrafficApiHandler.__new__(api_server.TrafficApiHandler)
    handler.path, handler.headers, handler.client_address = "/api/predict", {}, ("127.0.0.1", 1)
    sent = []
    handler._send_json = lambda body, status=200: sent.append(status)
    handler._handle_predict = lambda: sent.append(200)
    handler.do_POST()
    handler.do_POST()
    assert sent == [200, 429]


def test_real_detector_runs_on_a_blank_frame(monkeypatch):
    weight = ROOT / "models/detector/yolov8n.pt"
    if not weight.is_file():
        pytest.skip("needs models/detector/yolov8n.pt; real inference was not run")
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    from traffic_conflict.detection.detector import VehicleDetector

    detector = VehicleDetector(str(weight), prefer_finetuned=False, prefer_exported=False)
    result = detector.model.predict(np.zeros((320, 320, 3), dtype=np.uint8), imgsz=320, verbose=False)[0]
    xyxy, conf, names = detector._extract_boxes(result)
    assert len(xyxy) == len(conf) == len(names)
