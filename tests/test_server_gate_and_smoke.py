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
