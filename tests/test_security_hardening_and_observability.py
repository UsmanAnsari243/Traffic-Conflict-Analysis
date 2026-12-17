"""Tests for M5 Server Hardening, Observability, WebSocket Ticket Auth, Remote Proxy & Dashcam Calibration."""
from __future__ import annotations

import http.client
import io
import json
import logging
import socketserver
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from traffic_conflict.pipeline.camera_manager import GLOBAL_CAMERA_MANAGER
from traffic_conflict.server import api_server, observability, routes_platform, security
from traffic_conflict.server.remote_infer import (
    RemoteInferenceEngine,
    create_remote_inference_server,
)
from traffic_conflict.server.ws_stream import WebSocketProtocolError, ws_connect_client
from traffic_conflict.storage.db import get_camera, upsert_camera

STRONG_TOKEN = "m5-hardening-test-token-0123456789abcdef"


class _ThreadedTestServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_api_server():
    srv = _ThreadedTestServer(("127.0.0.1", 0), api_server.TrafficApiHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


def _http_call(port: int, method: str, path: str, *, headers: dict[str, str] | None = None, body: bytes | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    raw = resp.read()
    hdrs = dict(resp.getheaders())
    status = resp.status
    conn.close()
    return status, hdrs, raw


def test_health_livez_readyz_and_metrics_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    monkeypatch.delenv("TCA_API_TOKEN", raising=False)
    srv, port = _start_api_server()
    try:
        # /health, /api/health, /api/v1/health preserve exact schema
        for hp in ("/health", "/api/health", "/api/v1/health"):
            st, hdrs, raw = _http_call(port, "GET", hp, headers={"X-Request-ID": "req-probe-42"})
            assert st == 200
            assert hdrs.get("X-Request-ID") == "req-probe-42"
            data = json.loads(raw)
            assert data["status"] == "ok"
            assert data["service"] == "traffic_conflict_ai"
            assert data["ready"] is False
            assert set(data["missing"]) == {"risk_model", "detector_weights"}
            assert "http" not in hdrs.get("Content-Security-Policy", "")
            assert "ws: wss:" in hdrs.get("Content-Security-Policy", "")

        # /livez is always 200; /readyz is 503 when missing models
        st_live, _, raw_live = _http_call(port, "GET", "/livez")
        assert st_live == 200
        assert json.loads(raw_live)["status"] == "alive"

        st_ready, _, raw_ready = _http_call(port, "GET", "/readyz")
        assert st_ready == 503
        assert json.loads(raw_ready)["ready"] is False

        # Make server ready -> /readyz becomes 200
        (tmp_path / "models/risk").mkdir(parents=True)
        (tmp_path / "models/risk/gbm.joblib").write_bytes(b"stub")
        monkeypatch.setattr(api_server, "_detector_weights_present", lambda: True)
        st_ready2, _, raw_ready2 = _http_call(port, "GET", "/readyz")
        assert st_ready2 == 200
        assert json.loads(raw_ready2)["ready"] is True

        # Prometheus /metrics exposition v0.0.4
        st_m, hdrs_m, raw_m = _http_call(port, "GET", "/metrics")
        assert st_m == 200
        assert "text/plain" in hdrs_m.get("Content-Type", "")
        prom_txt = raw_m.decode("utf-8")
        assert "# HELP tca_http_requests_total" in prom_txt
        assert "# TYPE tca_server_ready gauge" in prom_txt
        assert "tca_server_ready 1" in prom_txt

        # JSON /api/v1/metrics
        st_jm, _, raw_jm = _http_call(port, "GET", "/api/v1/metrics")
        assert st_jm == 200
        jm = json.loads(raw_jm)
        for key in (
            "processing_fps",
            "p50_latency_ms",
            "p95_latency_ms",
            "dropped_frames",
            "queue_depth",
            "active_warnings",
            "tts_spoken_count",
            "tts_suppressed_count",
            "remote_circuit_state",
        ):
            assert key in jm
    finally:
        srv.shutdown()
        srv.server_close()


def test_structured_json_logging_correlation_and_token_redaction(monkeypatch):
    monkeypatch.setenv("TCA_API_TOKEN", STRONG_TOKEN)
    monkeypatch.setenv("TCA_LOG_FORMAT", "json")

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(observability.build_log_formatter("json"))
    logger = logging.getLogger("test.obs")
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False

    tok = observability.set_request_id("req-corr-99")
    try:
        logger.info("Auth header Bearer %s and token=%s", STRONG_TOKEN, STRONG_TOKEN)
    finally:
        observability.reset_request_id(tok)

    line = stream.getvalue().strip()
    parsed = json.loads(line)
    assert parsed["level"] == "INFO"
    assert parsed["request_id"] == "req-corr-99"
    assert STRONG_TOKEN not in line
    assert "[REDACTED]" in parsed["msg"]


def test_auth_rate_limit_retry_after_and_malformed_inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_API_TOKEN", STRONG_TOKEN)
    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    (tmp_path / "data/raw/videos").mkdir(parents=True)
    (tmp_path / "data/raw/videos/demo.mp4").write_bytes(b"mp4")
    (tmp_path / "outputs/j1").mkdir(parents=True)
    (tmp_path / "outputs/j1/report.json").write_text("{}", encoding="utf-8")

    limiter = security.SlidingWindowRateLimiter(max_requests=1, window_s=30.0)
    monkeypatch.setattr(api_server, "_COMPUTE_LIMITER", limiter)

    srv, port = _start_api_server()
    try:
        # Unauthenticated requests to protected routes -> 401
        for protected in ("/api/jobs", "/api/v1/metrics", "/api/v1/remote/config", "/outputs/j1/report.json", "/data/raw/videos/demo.mp4"):
            st, _, _ = _http_call(port, "GET", protected)
            assert st == 401, protected

        auth_hdr = {"Authorization": f"Bearer {STRONG_TOKEN}", "Content-Type": "application/json"}

        # NaN / Inf rejection -> 400
        st_nan, _, raw_nan = _http_call(port, "POST", "/api/predict", headers=auth_hdr, body=b'{"dist": NaN}')
        assert st_nan == 400
        assert "error" in json.loads(raw_nan)

        # Oversized JSON body -> 413
        monkeypatch.setattr(api_server, "MAX_JSON_BODY_BYTES", 64)
        st_big, _, _ = _http_call(port, "POST", "/api/v1/live/tts", headers=auth_hdr, body=b'{"x":"' + b"a" * 128 + b'"}')
        assert st_big == 413

        # Rate limit 429 includes Retry-After header
        monkeypatch.setattr(api_server, "MAX_JSON_BODY_BYTES", 10 * 1024 * 1024)
        st1, _, _ = _http_call(port, "POST", "/api/v1/auth/ws-ticket", headers=auth_hdr, body=b"{}")
        assert st1 == 200
        st2, hdrs2, _ = _http_call(port, "POST", "/api/v1/auth/ws-ticket", headers=auth_hdr, body=b"{}")
        assert st2 == 429
        assert int(hdrs2["Retry-After"]) >= 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_websocket_single_use_ticket_and_live_dashcam_stream(monkeypatch):
    monkeypatch.setenv("TCA_API_TOKEN", STRONG_TOKEN)
    srv, port = _start_api_server()
    try:
        # Token in query string must always be refused (401)
        with pytest.raises(WebSocketProtocolError, match="401"):
            ws_connect_client(f"ws://127.0.0.1:{port}/ws/v1/live-dashcam?token={STRONG_TOKEN}")

        # Unauthenticated upgrade must be refused (401)
        with pytest.raises(WebSocketProtocolError, match="401"):
            ws_connect_client(f"ws://127.0.0.1:{port}/ws/v1/live-dashcam")

        # Obtain single-use opaque ticket
        st_tk, _, raw_tk = _http_call(
            port,
            "POST",
            "/api/v1/auth/ws-ticket",
            headers={"Authorization": f"Bearer {STRONG_TOKEN}", "Content-Type": "application/json"},
            body=b"{}",
        )
        assert st_tk == 200
        ticket = json.loads(raw_tk)["ticket"]
        assert ticket and ticket != STRONG_TOKEN

        # Connect with ticket, exchange ping/pong and binary frame ack
        ws = ws_connect_client(f"ws://127.0.0.1:{port}/ws/v1/live-dashcam?ticket={ticket}")
        try:
            _, welcome_raw = ws.recv_frame()
            welcome = json.loads(welcome_raw.decode("utf-8"))
            assert welcome["type"] == "connected"

            ws.send_json({"type": "ping"})
            _, pong_raw = ws.recv_frame()
            assert json.loads(pong_raw.decode("utf-8"))["type"] == "pong"

            ws.send_bytes(b"\xff\xd8\xff\xe0dummy_jpeg")
            _, bin_ack = ws.recv_frame()
            ack = json.loads(bin_ack.decode("utf-8"))
            assert ack["type"] == "frame_ack" and ack["bytes"] == 14
        finally:
            ws.close()

        # Reusing the same single-use ticket fails with 401
        with pytest.raises(WebSocketProtocolError, match="401"):
            ws_connect_client(f"ws://127.0.0.1:{port}/ws/v1/live-dashcam?ticket={ticket}")
    finally:
        srv.shutdown()
        srv.server_close()


def test_remote_proxy_write_only_secret_private_optin_and_session_wiring(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "m5.sqlite"))
    monkeypatch.delenv("TCA_ALLOW_PRIVATE_REMOTE", raising=False)
    monkeypatch.delenv("TCA_API_TOKEN", raising=False)

    # 1. Private remote LAN IP blocked unless TCA_ALLOW_PRIVATE_REMOTE=1; metadata always blocked
    ok_priv, _, code_priv = security.validate_remote_url("http://192.168.1.50:8100")
    assert not ok_priv and code_priv == 403
    ok_meta, _, code_meta = security.validate_remote_url("http://169.254.169.254/latest")
    assert not ok_meta and code_meta == 403

    monkeypatch.setenv("TCA_ALLOW_PRIVATE_REMOTE", "1")
    ok_priv2, _, code_priv2 = security.validate_remote_url("http://192.168.1.50:8100")
    assert ok_priv2 and code_priv2 == 200
    ok_meta2, _, code_meta2 = security.validate_remote_url("http://169.254.169.254/latest")
    assert not ok_meta2 and code_meta2 == 403

    # 2. Start a mock Remote GPU server and test /api/v1/remote/test + /api/v1/remote/config
    fake_engine = RemoteInferenceEngine(detector_factory=lambda **kw: SimpleNamespace(
        process_frame=lambda f, timestamp=0.0: (f, []),
        latest_tracks=[],
        ego_motion="static",
        ego_speed_kmh=None,
        camera_mode="static",
        device_spec={"device": "cuda:0"},
    ))
    remote_srv, _ = create_remote_inference_server("127.0.0.1", 0, api_token=STRONG_TOKEN, engine=fake_engine)
    r_port = remote_srv.server_address[1]
    threading.Thread(target=remote_srv.serve_forever, daemon=True).start()

    # Create a lightweight dummy CameraSession to verify set_remote_client & configure_tts wiring
    sess = GLOBAL_CAMERA_MANAGER.start_camera(
        "cam_m5_wiring",
        source=str(tmp_path / "missing.mp4"),
        detector_factory=lambda **kw: SimpleNamespace(process_frame=lambda f, timestamp=0.0: (f, [])),
        persist=False,
    )
    try:
        # Test probe
        probe_body, probe_st = routes_platform.handle_v1_post(
            "/api/v1/remote/test",
            {"url": f"http://127.0.0.1:{r_port}", "api_token": STRONG_TOKEN},
        )
        assert probe_st == 200
        assert probe_body["ok"] is True
        assert probe_body["token_configured"] is True
        assert STRONG_TOKEN not in json.dumps(probe_body)

        # Save config -> wires CameraSession.set_remote_client() and never leaks token on GET
        save_body, save_st = routes_platform.handle_v1_post(
            "/api/v1/remote/config",
            {"enabled": True, "url": f"http://127.0.0.1:{r_port}", "api_token": STRONG_TOKEN, "transport": "http"},
        )
        assert save_st == 200
        assert save_body["token_configured"] is True
        assert save_body["token_masked"].startswith("****")
        assert STRONG_TOKEN not in json.dumps(save_body)

        get_body, get_st, _ = routes_platform.handle_v1_get("/api/v1/remote/config", {})
        assert get_st == 200
        assert get_body["token_configured"] is True
        assert STRONG_TOKEN not in json.dumps(get_body)
        assert sess._remote_client is not None

        # Configure TTS on live session
        _tts_body, tts_st = routes_platform.handle_v1_post(
            "/api/v1/live/tts",
            {"enabled": True, "preset": "Alert-Only", "cooldown_override_s": 12.0},
        )
        assert tts_st == 200
        assert sess._tts_scheduler.preset == "Alert-Only"

        # Disable remote cleanly
        routes_platform.handle_v1_post("/api/v1/remote/config", {"enabled": False, "clear_token": True})
        assert sess._remote_client is None
    finally:
        GLOBAL_CAMERA_MANAGER.remove_camera("cam_m5_wiring")
        remote_srv.shutdown()
        remote_srv.server_close()


def test_dashcam_3click_calibration_endpoint_persists_and_validates(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "calib.sqlite"))
    upsert_camera({"id": "cam_dash", "name": "Dashcam", "source_type": "file", "source_uri": "data/raw/videos/a.mp4"})

    body, st = routes_platform.handle_v1_post(
        "/api/v1/cameras/cam_dash/calibrate-dashcam",
        {
            "clicks": [[240, 110], [100, 240], [380, 240]],
            "lane_width_m": 3.5,
            "lookahead_m": 25.0,
            "img_w": 480,
            "img_h": 270,
        },
    )
    assert st == 200
    assert body["ok"] is True
    assert body["persisted"] is True
    assert len(body["homography"]) == 3
    assert np.isfinite(np.asarray(body["homography"])).all()

    cam = get_camera("cam_dash")
    assert cam is not None
    assert cam["calibration"]["mode"] == "dashcam_3click"
    assert cam["calibration"]["lane_width_m"] == 3.5

    # Degenerate clicks (lane width < 20 px) -> 400
    bad_body, bad_st = routes_platform.handle_v1_post(
        "/api/v1/cameras/cam_dash/calibrate-dashcam",
        {"clicks": [[240, 110], [240, 240], [242, 240]], "img_w": 480, "img_h": 270},
    )
    assert bad_st == 400
    assert "error" in bad_body


def test_websocket_cswsh_rejected_without_api_token(monkeypatch):
    monkeypatch.delenv("TCA_API_TOKEN", raising=False)
    monkeypatch.delenv("TCA_CORS_ORIGINS", raising=False)
    srv, port = _start_api_server()
    try:
        # Cross-site Origin must be rejected with 403 even when TCA_API_TOKEN is unset
        with pytest.raises(WebSocketProtocolError, match="403"):
            ws_connect_client(
                f"ws://127.0.0.1:{port}/ws/v1/live-dashcam",
                headers={"Origin": "https://evil.example"},
            )

        # Sec-Fetch-Site: cross-site must also be rejected with 403
        with pytest.raises(WebSocketProtocolError, match="403"):
            ws_connect_client(
                f"ws://127.0.0.1:{port}/ws/v1/live-dashcam",
                headers={"Sec-Fetch-Site": "cross-site"},
            )

        # Non-browser client without Origin still connects cleanly when token is unset
        ws_plain = ws_connect_client(f"ws://127.0.0.1:{port}/ws/v1/live-dashcam")
        try:
            _, welcome_raw = ws_plain.recv_frame()
            assert json.loads(welcome_raw.decode("utf-8"))["type"] == "connected"
        finally:
            ws_plain.close()

        # Same-origin browser WebSocket connects cleanly when token is unset
        ws_same = ws_connect_client(
            f"ws://127.0.0.1:{port}/ws/v1/live-dashcam",
            headers={"Origin": f"http://127.0.0.1:{port}"},
        )
        try:
            _, welcome_raw = ws_same.recv_frame()
            assert json.loads(welcome_raw.decode("utf-8"))["type"] == "connected"
        finally:
            ws_same.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_dashcam_calibration_updates_active_camera_session(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "calib_session.sqlite"))
    monkeypatch.delenv("TCA_API_TOKEN", raising=False)

    sess = GLOBAL_CAMERA_MANAGER.start_camera(
        "cam_dash_active",
        source=str(tmp_path / "missing.mp4"),
        detector_factory=lambda **kw: SimpleNamespace(process_frame=lambda f, timestamp=0.0: (f, [])),
        persist=False,
    )
    recorded_h: list[np.ndarray] = []
    monkeypatch.setattr(sess, "set_homography", recorded_h.append, raising=False)

    srv, port = _start_api_server()
    try:
        payload = json.dumps({
            "clicks": [[240, 110], [100, 240], [380, 240]],
            "lane_width_m": 3.5,
            "lookahead_m": 25.0,
            "img_w": 480,
            "img_h": 270,
        }).encode("utf-8")
        st, _, raw = _http_call(
            port,
            "POST",
            "/api/v1/cameras/cam_dash_active/calibrate-dashcam",
            headers={"Content-Type": "application/json"},
            body=payload,
        )
        assert st == 200
        body = json.loads(raw)
        assert body["ok"] is True
        assert len(recorded_h) == 1
        assert isinstance(recorded_h[0], np.ndarray)
        assert recorded_h[0].shape == (3, 3)
        assert np.allclose(recorded_h[0], np.asarray(body["homography"]))
    finally:
        srv.shutdown()
        srv.server_close()
        GLOBAL_CAMERA_MANAGER.remove_camera("cam_dash_active")

    # Fallback path when a session lacks set_homography(): updates _detector.homography & status
    fallback_det = SimpleNamespace(homography=None, _user_homography=False)
    fallback_sess = SimpleNamespace(
        _lock=threading.Lock(),
        status={},
        _detector=fallback_det,
    )
    monkeypatch.setattr(GLOBAL_CAMERA_MANAGER, "get_session", lambda cid: fallback_sess if cid == "cam_fb" else None)
    fb_body, fb_st = routes_platform.handle_v1_post(
        "/api/v1/cameras/cam_fb/calibrate-dashcam",
        {"clicks": [[240, 110], [100, 240], [380, 240]], "img_w": 480, "img_h": 270},
    )
    assert fb_st == 200
    assert fb_body["ok"] is True
    assert fallback_sess.status["calibration"] == "stored"
    assert fallback_det._user_homography is True
    assert isinstance(fallback_det.homography, np.ndarray)
    assert fallback_det.homography.shape == (3, 3)


def test_compute_post_rate_limiting_covers_expensive_v1_routes(tmp_path, monkeypatch):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "ratelimit.sqlite"))
    monkeypatch.delenv("TCA_API_TOKEN", raising=False)
    limiter = security.SlidingWindowRateLimiter(max_requests=1, window_s=30.0)
    monkeypatch.setattr(api_server, "_COMPUTE_LIMITER", limiter)

    srv, port = _start_api_server()
    try:
        hdrs = {"Content-Type": "application/json"}
        for route in (
            "/api/v1/remote/test",
            "/api/v1/signals/analyze",
            "/api/v1/cameras/cam1/calibrate-dashcam",
            "/api/v1/intersections/int1/analyze",
        ):
            st1, _, _ = _http_call(port, "POST", route, headers=hdrs, body=b"{}")
            assert st1 != 429, f"first request to {route} should not be rate-limited"
            st2, hdrs2, _ = _http_call(port, "POST", route, headers=hdrs, body=b"{}")
            assert st2 == 429, f"second request to {route} must be rate-limited"
            assert int(hdrs2["Retry-After"]) >= 1
    finally:
        srv.shutdown()
        srv.server_close()
