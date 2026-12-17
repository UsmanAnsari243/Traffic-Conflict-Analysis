"""Tests for stdlib RFC 6455 WebSocket, Remote GPU Inference Server, auth, validation, preemption & circuit breaker."""
from __future__ import annotations

import base64
import http.client
import importlib
import json
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.compute.remote_client import (
    CircuitOpenError,
    InvalidRemoteResponseError,
    PreemptedFrameError,
    RemoteInferenceClient,
    validate_frame_infer_response,
)
from traffic_conflict.server.remote_infer import (
    RemoteInferenceEngine,
    create_remote_inference_server,
    validate_api_token,
)
from traffic_conflict.server.ws_stream import (
    OP_TEXT,
    WebSocketError,
    ws_connect_client,
)

TEST_TOKEN = "tca-remote-gpu-secret-token-32bytes-minimum!"


class _StubDetector:
    """Fast stateful per-camera detector stub for remote server integration tests."""

    def __init__(self, **_kwargs: Any) -> None:
        self.homography = np.eye(3, dtype=np.float64)
        self.device_spec = {"device": "cuda:0", "half": True}
        self.ego_speed_kmh = 42.5
        self.ego_motion = "measured"
        self.camera_mode = "moving"
        self.latest_tracks: list[dict[str, Any]] = []
        self._user_homography = True
        self._scale_locked = True
        self.calls = 0

    def process_frame(self, frame: np.ndarray, timestamp: float | None = None):
        self.calls += 1
        self.latest_tracks = [
            {
                "id": 1,
                "cls": "car",
                "conf": 0.91,
                "speed_kmh": 36.0,
                "distance_m": 12.4,
                "x": 0.2,
                "y": 12.4,
                "vx": 0.0,
                "vy": -2.0,
                "heading": 1.57,
                "accel": -0.5,
                "risk": 55.0,
                "level": "medium",
            }
        ]
        conflicts = [
            {
                "id_a": 0,
                "id_b": 1,
                "risk": 55.0,
                "level": "medium",
                "ttc": 2.1,
                "distance": 12.4,
                "closing_speed": 4.2,
            }
        ]
        return frame, conflicts


def _make_jpeg_bytes(w: int = 160, h: int = 120) -> bytes:
    img = np.full((h, w, 3), 75, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (110, 95), (20, 160, 220), -1)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    assert ok
    return buf.tobytes()


@pytest.fixture
def remote_server():
    engine = RemoteInferenceEngine(
        detector_factory=lambda **kw: _StubDetector(**kw),
        max_concurrent_streams=4,
    )
    server, _ = create_remote_inference_server(
        host="127.0.0.1",
        port=0,
        api_token=TEST_TOKEN,
        engine=engine,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", server, engine
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_token_validation_and_ssrf_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="at least 32 bytes"):
        validate_api_token("short-token")
    assert validate_api_token(TEST_TOKEN) == TEST_TOKEN

    # Metadata host always blocked
    with pytest.raises(ValueError, match="Blocked"):
        RemoteInferenceClient("http://169.254.169.254:8100", api_token=TEST_TOKEN)

    # Private LAN IP blocked unless TCA_ALLOW_PRIVATE_REMOTE=1 or allow_private=True
    monkeypatch.delenv("TCA_ALLOW_PRIVATE_REMOTE", raising=False)
    with pytest.raises(ValueError, match="TCA_ALLOW_PRIVATE_REMOTE"):
        RemoteInferenceClient("http://192.168.1.50:8100", api_token=TEST_TOKEN)
    allowed_client = RemoteInferenceClient("http://192.168.1.50:8100", api_token=TEST_TOKEN, allow_private=True)
    assert allowed_client.circuit_state == "closed"


def test_remote_http_auth_capabilities_multipart_and_stateful_sessions(remote_server) -> None:
    base_url, _srv, _eng = remote_server
    import urllib.parse

    parsed = urllib.parse.urlparse(base_url)

    # Unauthenticated / wrong-token requests must be rejected with 401
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=3.0)
    conn.request("GET", "/api/v1/remote/capabilities")
    r_unauth = conn.getresponse()
    r_unauth.read()
    assert r_unauth.status == 401
    conn.request("GET", "/api/v1/remote/capabilities", headers={"Authorization": "Bearer wrong-token"})
    r_wrong = conn.getresponse()
    r_wrong.read()
    assert r_wrong.status == 401
    conn.request("GET", "/health")
    r_health = conn.getresponse()
    r_health.read()
    assert r_health.status == 200
    conn.close()

    client = RemoteInferenceClient(base_url, api_token=TEST_TOKEN, timeout_s=2.0)
    caps = client.capabilities()
    assert caps["service"] == "traffic_conflict_remote_infer"
    assert "jpeg" in caps["supported_codecs"]

    jpeg = _make_jpeg_bytes()
    r1 = client.infer_frame(jpeg, camera_id="cam_a", frame_idx=1, timestamp_s=0.1)
    assert r1["camera_id"] == "cam_a"
    assert r1["frame_idx"] == 1
    assert r1["device"] == "cuda:0"
    assert len(r1["tracks"]) == 1
    assert r1["annotated_jpeg_b64"]

    # Multipart upload also works cleanly
    boundary = "----TCABoundary123"
    meta_json = json.dumps({"camera_id": "cam_b", "frame_idx": 7, "timestamp_s": 0.7}).encode("utf-8")
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="meta"\r\nContent-Type: application/json\r\n\r\n'
    ).encode() + meta_json + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="frame.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'
    ).encode() + jpeg + f"\r\n--{boundary}--\r\n".encode()

    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=3.0)
    conn.request(
        "POST",
        "/api/v1/infer/frame",
        body=body,
        headers={
            "Authorization": f"Bearer {TEST_TOKEN}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
        },
    )
    resp = conn.getresponse()
    assert resp.status == 200
    mp_data = validate_frame_infer_response(resp.read())
    assert mp_data["camera_id"] == "cam_b"
    assert mp_data["frame_idx"] == 7
    conn.close()

    # Oversized Content-Length rejected with 413
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=3.0)
    conn.putrequest("POST", "/api/v1/infer/frame")
    conn.putheader("Authorization", f"Bearer {TEST_TOKEN}")
    conn.putheader("Content-Length", str(11 * 1024 * 1024))
    conn.endheaders()
    assert conn.getresponse().status == 413
    conn.close()


def test_remote_websocket_rfc6455_binary_json_ping_and_auth(remote_server) -> None:
    base_url, _srv, _eng = remote_server
    ws_url = base_url.replace("http://", "ws://") + "/ws/v1/infer?camera_id=ws_cam"

    # Auth required on upgrade
    with pytest.raises(WebSocketError, match="401"):
        ws_connect_client(ws_url, headers={"Authorization": "Bearer invalid"}, timeout=2.0)

    ws = ws_connect_client(ws_url, headers={"Authorization": f"Bearer {TEST_TOKEN}"}, timeout=2.0)
    try:
        jpeg = _make_jpeg_bytes()
        ws.send_ping(b"hb")
        ws.send_bytes(jpeg)
        op, raw = ws.recv_frame()
        assert op == OP_TEXT
        parsed = validate_frame_infer_response(raw)
        assert parsed["camera_id"] == "ws_cam"
        assert parsed["frame_idx"] == 1

        # Client using transport="ws"
        ws_client = RemoteInferenceClient(base_url, api_token=TEST_TOKEN, transport="ws", timeout_s=2.0)
        try:
            r2 = ws_client.infer_frame(jpeg, camera_id="ws_cam2", frame_idx=5, timestamp_s=0.5)
            assert r2["camera_id"] == "ws_cam2"
            assert r2["frame_idx"] == 5
        finally:
            ws_client.close()
    finally:
        ws.close()


def test_response_validation_rejects_bad_magic_nan_and_oversized() -> None:
    jpeg = _make_jpeg_bytes()
    valid = {
        "camera_id": "dashcam_0",
        "frame_idx": 1,
        "timestamp_s": 0.1,
        "device": "cuda:0",
        "inference_ms": 12.5,
        "ego_speed_kmh": 40.0,
        "camera_mode": "moving",
        "tracks": [],
        "conflicts": [],
        "directional_alerts": [],
        "guidance": {},
        "tts_events": [],
        "annotated_jpeg_b64": base64.b64encode(jpeg).decode("ascii"),
    }
    assert validate_frame_infer_response(valid)["frame_idx"] == 1

    # Invalid JPEG magic bytes
    bad_magic = {**valid, "annotated_jpeg_b64": base64.b64encode(b"PNGDATA_NOT_JPEG").decode("ascii")}
    with pytest.raises(InvalidRemoteResponseError, match="JPEG magic"):
        validate_frame_infer_response(bad_magic)

    # Non-finite float
    bad_nan = {**valid, "inference_ms": float("nan")}
    with pytest.raises(InvalidRemoteResponseError):
        validate_frame_infer_response(bad_nan)

    # Oversized raw payload
    with pytest.raises(InvalidRemoteResponseError, match="exceeds"):
        validate_frame_infer_response(b"{}" * 100, max_bytes=50)


def test_circuit_breaker_open_recovery_and_inflight_preemption(remote_server) -> None:
    base_url, _srv, _eng = remote_server
    jpeg = _make_jpeg_bytes()

    # 1. Circuit opens after 3 failures on unreachable port, then recovers when pointed back or probed
    dead_sock = socket.socket()
    dead_sock.bind(("127.0.0.1", 0))
    dead_port = dead_sock.getsockname()[1]
    dead_sock.close()

    client = RemoteInferenceClient(
        f"http://127.0.0.1:{dead_port}",
        api_token=TEST_TOKEN,
        timeout_s=0.3,
        failure_threshold=3,
        recovery_timeout_s=0.2,
    )
    from traffic_conflict.compute.remote_client import RemoteInferenceError

    assert client.circuit_state == "closed"
    for _ in range(3):
        with pytest.raises(RemoteInferenceError):
            client.infer_frame(jpeg)
    assert client.circuit_state == "open"
    with pytest.raises(CircuitOpenError):
        client.infer_frame(jpeg)

    # Wait past recovery_timeout_s -> half_open -> probe fails -> back to open
    time.sleep(0.25)
    assert client.circuit_state == "half_open"
    assert client.is_available() is False
    assert client.circuit_state == "open"

    # Point host/port to live server and wait recovery -> half_open probe succeeds -> closed
    import urllib.parse

    parsed = urllib.parse.urlparse(base_url)
    client._host = str(parsed.hostname)
    client._port = int(parsed.port)
    time.sleep(0.25)
    assert client.is_available() is True
    assert client.circuit_state == "closed"
    resp = client.infer_frame(jpeg, frame_idx=10)
    assert resp["frame_idx"] == 10

    # 2. Bounded max_inflight=2 preemption drops older queued frames
    slow_gate = threading.Event()
    entered = threading.Event()
    entered_count = 0
    cnt_lock = threading.Lock()

    def _slow_http(_env):
        nonlocal entered_count
        with cnt_lock:
            entered_count += 1
            if entered_count >= 2:
                entered.set()
        slow_gate.wait(timeout=2.0)
        return json.dumps({
            "camera_id": "c",
            "frame_idx": 1,
            "timestamp_s": 0.1,
            "device": "cuda:0",
            "inference_ms": 5.0,
            "ego_speed_kmh": None,
            "camera_mode": "static",
            "tracks": [],
            "conflicts": [],
            "directional_alerts": [],
            "guidance": {},
            "tts_events": [],
            "annotated_jpeg_b64": "",
        }).encode("utf-8")

    pre_client = RemoteInferenceClient(base_url, api_token=TEST_TOKEN, max_inflight=2, timeout_s=2.0)
    pre_client._infer_via_http = _slow_http  # type: ignore[method-assign]

    errors: list[Exception] = []
    results: list[dict] = []

    def _worker(idx: int) -> None:
        try:
            results.append(pre_client.infer_frame(jpeg, frame_idx=idx))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=_worker, args=(1,))
    t2 = threading.Thread(target=_worker, args=(2,))
    t1.start()
    t2.start()
    assert entered.wait(timeout=1.5)

    # Frame 3 queues, Frame 4 preempts Frame 3
    t3 = threading.Thread(target=_worker, args=(3,))
    t3.start()
    time.sleep(0.03)
    t4 = threading.Thread(target=_worker, args=(4,))
    t4.start()
    time.sleep(0.05)
    slow_gate.set()

    for t in (t1, t2, t3, t4):
        t.join(timeout=2.0)
    assert any(isinstance(e, PreemptedFrameError) for e in errors)
    assert len(results) == 3


def test_remote_scripts_cli_and_fallback_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from scripts import remote_gpu_server, remote_infer_client

    for mod in (remote_gpu_server, remote_infer_client):
        importlib.reload(mod)
        with pytest.raises(SystemExit) as exc:
            mod.main(["--help"])
        assert exc.value.code == 0
    capsys.readouterr()

    # remote_gpu_server refuses short token
    assert remote_gpu_server.main(["--token", "too-short"]) == 2

    # remote_infer_client falls back cleanly to local CPU when remote is unreachable
    dead_sock = socket.socket()
    dead_sock.bind(("127.0.0.1", 0))
    dead_port = dead_sock.getsockname()[1]
    dead_sock.close()

    class _FakeLocalDetector:
        def __init__(self, **_kw):
            self.latest_tracks = []

        def process_frame(self, frame, timestamp=None):
            return frame, []

    monkeypatch.setattr("traffic_conflict.pipeline.stream.LiveConflictDetector", _FakeLocalDetector)
    rc = remote_infer_client.main([
        "--url", f"http://127.0.0.1:{dead_port}",
        "--token", TEST_TOKEN,
        "--synthetic-frames", "4",
        "--timeout-s", "0.2",
        "--json",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["frames_processed"] == 4
    assert all(r["backend"] == "fallback_local" for r in out["results"])
    assert out["circuit_state"] == "open"


def test_remote_infer_world_frame_ego_state_tts_step_and_guidance_reuse() -> None:
    """Verify full ego_state + world_origin/_last_ego forwarding, empty-alert TTS stepping, and latest_guidance reuse."""

    class _WorldFrameStubDetector:
        def __init__(self, **_kwargs: Any) -> None:
            self.homography = np.eye(3, dtype=np.float64)
            self.device_spec = {"device": "cpu", "half": False}
            self.ego_speed_kmh = 54.0  # 15.0 m/s
            self.ego_motion = "measured"
            self.camera_mode = "moving"
            self._user_homography = True
            self._scale_locked = True
            self.world_origin = (0.0, 5.0)
            self._last_ego = (0.0, 15.0, 0.0)
            self.latest_tracks: list[dict[str, Any]] = []
            self.emit_track = True

        def process_frame(self, frame: np.ndarray, timestamp: float | None = None):
            if self.emit_track:
                self.latest_tracks = [
                    {
                        "id": 7,
                        "cls": "car",
                        "conf": 0.93,
                        "x": 20.0,
                        "y": 5.0,
                        "vx": 0.0,
                        "vy": 0.0,
                        "speed": 0.0,
                        "speed_kmh": 0.0,
                        "distance_m": 20.0,
                        "measurement_validity": "valid",
                        "risk": 80.0,
                        "level": "high",
                        "box": [60, 40, 100, 80],
                    }
                ]
            else:
                self.latest_tracks = []
            return frame, []

    jpeg = _make_jpeg_bytes()
    engine = RemoteInferenceEngine(detector_factory=lambda **kw: _WorldFrameStubDetector(**kw))

    # Frame 1: stationary world-frame car ahead at (20.0, 5.0) while ego moves along +x at 15.0 m/s
    r1 = engine.infer_frame(image_bytes=jpeg, camera_id="world_cam", frame_idx=1, timestamp_s=0.1)
    assert len(r1["directional_alerts"]) == 1
    alert = r1["directional_alerts"][0]
    assert alert["zone"] == "front"
    assert alert["closing_speed_mps"] > 0.0
    assert alert["closing_speed_mps"] == pytest.approx(15.0, abs=0.2)
    assert alert["severity"] == "critical"

    state = engine._sessions["world_cam"]
    assert state.tts_scheduler._step_no == 1

    # Frame 2: empty tracks -> empty directional_alerts -> tts_scheduler._step_no still advances
    state.detector.emit_track = False
    r2 = engine.infer_frame(image_bytes=jpeg, camera_id="world_cam", frame_idx=2, timestamp_s=0.2)
    assert r2["directional_alerts"] == []
    assert state.tts_scheduler._step_no == 2

    # Detector that already populated latest_guidance/alerts/tts_events should be reused directly
    class _PrepopulatedDetector(_WorldFrameStubDetector):
        def process_frame(self, frame: np.ndarray, timestamp: float | None = None):
            self.latest_tracks = []
            self.latest_guidance = {
                "highest_severity": "urgent",
                "action": "slow_down",
                "directional_alerts": [{"track_id": 99, "zone": "left-front", "severity": "urgent"}],
            }
            self.latest_directional_alerts = [{"track_id": 99, "zone": "left-front", "severity": "urgent"}]
            self.latest_tts_events = [{"event_id": "pre_1", "severity": "urgent", "text": "Slow down"}]
            return frame, []

    engine_reuse = RemoteInferenceEngine(detector_factory=lambda **kw: _PrepopulatedDetector(**kw))
    r3 = engine_reuse.infer_frame(image_bytes=jpeg, camera_id="reuse_cam", frame_idx=1, timestamp_s=0.1)
    assert r3["guidance"]["highest_severity"] == "urgent"
    assert r3["directional_alerts"] == [{"track_id": 99, "zone": "left-front", "severity": "urgent"}]
    assert r3["tts_events"] == [{"event_id": "pre_1", "severity": "urgent", "text": "Slow down"}]
