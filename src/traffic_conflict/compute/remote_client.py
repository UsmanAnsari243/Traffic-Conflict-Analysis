"""Thin remote GPU inference client with bounded inflight preemption, strict validation, and circuit breaker."""
from __future__ import annotations

import base64
import http.client
import json
import math
import os
import threading
import time
import urllib.parse
from typing import Any

import cv2
import numpy as np

from ..server.security import classify_address, resolve_stream_host
from ..server.ws_stream import (
    OP_BINARY,
    OP_TEXT,
    WebSocketConnection,
    WebSocketError,
    ws_connect_client,
)

MAX_RESPONSE_BYTES = 12 * 1024 * 1024  # 12 MB
MAX_REQUEST_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
JPEG_MAGIC_PREFIX = b"\xff\xd8\xff"


class RemoteInferenceError(RuntimeError):
    """Base error for remote inference client failures."""


class CircuitOpenError(RemoteInferenceError):
    """Raised when the remote GPU circuit breaker is open."""


class PreemptedFrameError(RemoteInferenceError):
    """Raised when a newer frame preempts an older queued frame under `max_inflight` backpressure."""


class InvalidRemoteResponseError(RemoteInferenceError):
    """Raised when `FrameInferResponse` fails size, schema, numeric, or JPEG magic-byte validation."""


def _allow_private_remote() -> bool:
    return os.environ.get("TCA_ALLOW_PRIVATE_REMOTE", "").strip().lower() in ("1", "true", "yes")


def _validate_remote_base_url(base_url: str, *, allow_private: bool | None = None) -> urllib.parse.ParseResult:
    parsed = urllib.parse.urlparse((base_url or "").strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https", "ws", "wss"):
        raise ValueError(f"Unsupported remote URL scheme: {scheme!r}")
    host = parsed.hostname
    if not host:
        raise ValueError("Remote server URL must include a host")
    _ = parsed.port

    low_host = host.lower().rstrip(".")
    if low_host in ("metadata", "metadata.google.internal"):
        raise ValueError("Blocked metadata host")

    addresses = resolve_stream_host(host)
    kinds = {classify_address(a) for a in addresses}
    if not kinds or "blocked" in kinds:
        raise ValueError("Blocked metadata, link-local, or reserved remote host")
    priv_ok = _allow_private_remote() if allow_private is None else bool(allow_private)
    if "private" in kinds and not priv_ok:
        raise ValueError(
            "Private-network remote GPU host requires TCA_ALLOW_PRIVATE_REMOTE=1 or allow_private=True"
        )
    return parsed


def _assert_finite_structure(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise InvalidRemoteResponseError(f"Non-finite numeric value at {path}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_finite_structure(item, f"{path}[{idx}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_structure(v, f"{path}.{k}")
        return


def validate_frame_infer_response(
    raw_or_dict: bytes | str | dict[str, Any],
    *,
    max_bytes: int = MAX_RESPONSE_BYTES,
) -> dict[str, Any]:
    """Validate `FrameInferResponse` payload size, schema, finite numerics, and JPEG magic bytes."""
    if isinstance(raw_or_dict, (bytes, bytearray)):
        if len(raw_or_dict) > max_bytes:
            raise InvalidRemoteResponseError(
                f"Remote response size {len(raw_or_dict)} exceeds {max_bytes} bytes"
            )
        try:
            payload = json.loads(bytes(raw_or_dict).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise InvalidRemoteResponseError(f"Malformed JSON response: {exc}") from exc
    elif isinstance(raw_or_dict, str):
        raw_b = raw_or_dict.encode("utf-8")
        if len(raw_b) > max_bytes:
            raise InvalidRemoteResponseError(
                f"Remote response size {len(raw_b)} exceeds {max_bytes} bytes"
            )
        try:
            payload = json.loads(raw_or_dict)
        except ValueError as exc:
            raise InvalidRemoteResponseError(f"Malformed JSON response: {exc}") from exc
    elif isinstance(raw_or_dict, dict):
        payload = raw_or_dict
        try:
            encoded_len = len(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        except (TypeError, ValueError) as exc:
            raise InvalidRemoteResponseError(f"Non-JSON-compliant payload: {exc}") from exc
        if encoded_len > max_bytes:
            raise InvalidRemoteResponseError(
                f"Remote response size {encoded_len} exceeds {max_bytes} bytes"
            )
    else:
        raise InvalidRemoteResponseError(f"Unsupported response type: {type(raw_or_dict).__name__}")

    if not isinstance(payload, dict):
        raise InvalidRemoteResponseError("FrameInferResponse must be a JSON object")

    required_str = ("camera_id", "device", "camera_mode")
    for field in required_str:
        if not isinstance(payload.get(field), str):
            raise InvalidRemoteResponseError(f"Field {field!r} must be a string")

    frame_idx = payload.get("frame_idx")
    if isinstance(frame_idx, bool) or not isinstance(frame_idx, int):
        raise InvalidRemoteResponseError("Field 'frame_idx' must be an integer")

    ts = payload.get("timestamp_s")
    if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(float(ts)):
        raise InvalidRemoteResponseError("Field 'timestamp_s' must be a finite number")

    inf_ms = payload.get("inference_ms")
    if (
        isinstance(inf_ms, bool)
        or not isinstance(inf_ms, (int, float))
        or not math.isfinite(float(inf_ms))
        or float(inf_ms) < 0.0
    ):
        raise InvalidRemoteResponseError("Field 'inference_ms' must be a non-negative finite number")

    ego_spd = payload.get("ego_speed_kmh")
    if ego_spd is not None and (
        isinstance(ego_spd, bool) or not isinstance(ego_spd, (int, float)) or not math.isfinite(float(ego_spd))
    ):
        raise InvalidRemoteResponseError("Field 'ego_speed_kmh' must be null or finite number")

    for list_field in ("tracks", "conflicts", "directional_alerts", "tts_events"):
        if not isinstance(payload.get(list_field), list):
            raise InvalidRemoteResponseError(f"Field {list_field!r} must be a list")

    if not isinstance(payload.get("guidance"), dict):
        raise InvalidRemoteResponseError("Field 'guidance' must be a dict")

    _assert_finite_structure(payload)

    jpeg_b64 = payload.get("annotated_jpeg_b64")
    if jpeg_b64 is not None and jpeg_b64 != "":
        if not isinstance(jpeg_b64, str):
            raise InvalidRemoteResponseError("Field 'annotated_jpeg_b64' must be a base64 string")
        try:
            decoded = base64.b64decode(jpeg_b64, validate=True)
        except Exception as exc:
            raise InvalidRemoteResponseError(f"Invalid base64 in annotated_jpeg_b64: {exc}") from exc
        if len(decoded) > max_bytes:
            raise InvalidRemoteResponseError("Decoded annotated_jpeg_b64 exceeds 12 MB limit")
        if not decoded.startswith(JPEG_MAGIC_PREFIX):
            raise InvalidRemoteResponseError("annotated_jpeg_b64 does not start with JPEG magic bytes (\\xff\\xd8\\xff)")

    return payload


def _encode_frame_to_jpeg(frame_or_bytes: np.ndarray | bytes | bytearray, quality: int = 80) -> bytes:
    if isinstance(frame_or_bytes, (bytes, bytearray)):
        raw = bytes(frame_or_bytes)
        if len(raw) > MAX_REQUEST_IMAGE_BYTES:
            raise ValueError(f"Frame payload {len(raw)} bytes exceeds {MAX_REQUEST_IMAGE_BYTES} bytes")
        return raw
    arr = np.asarray(frame_or_bytes)
    if arr.ndim < 2 or arr.size == 0:
        raise ValueError("Input frame array is empty")
    ok, buf = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("Failed to JPEG-encode input frame")
    raw = buf.tobytes()
    if len(raw) > MAX_REQUEST_IMAGE_BYTES:
        raise ValueError(f"Encoded JPEG {len(raw)} bytes exceeds {MAX_REQUEST_IMAGE_BYTES} bytes")
    return raw


class RemoteInferenceClient:
    """Thin HTTP/WebSocket remote GPU client with `max_inflight=2` preemption & circuit breaker."""

    def __init__(
        self,
        base_url: str,
        *,
        api_token: str | None = None,
        timeout_s: float = 1.5,
        max_inflight: int = 2,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 15.0,
        transport: str = "http",
        allow_private: bool | None = None,
    ) -> None:
        self.base_url = (base_url or "").strip().rstrip("/")
        parsed = _validate_remote_base_url(self.base_url, allow_private=allow_private)
        self._scheme = parsed.scheme.lower()
        self._host = str(parsed.hostname)
        self._port = parsed.port or (443 if self._scheme in ("https", "wss") else 80)
        self._base_path = parsed.path.rstrip("/")
        self._transport = str(transport or "http").lower()
        if self._scheme in ("ws", "wss"):
            self._transport = "ws"

        self._token = (api_token if api_token is not None else os.environ.get("TCA_API_TOKEN", "")).strip()
        self.timeout_s = max(0.05, float(timeout_s))
        self.max_inflight = max(1, int(max_inflight))
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_timeout_s = max(0.1, float(recovery_timeout_s))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._inflight = 0
        self._latest_seq = 0

        self._circuit_state = "closed"
        self._consecutive_failures = 0
        self._opened_at = 0.0
        self._last_rtt_ms: float | None = None
        self._last_error: str | None = None

        self._ws_lock = threading.Lock()
        self._ws_conn: WebSocketConnection | None = None

    @property
    def circuit_state(self) -> str:
        with self._lock:
            if (
                self._circuit_state == "open"
                and (time.monotonic() - self._opened_at) >= self.recovery_timeout_s
            ):
                return "half_open"
            return self._circuit_state

    @property
    def last_rtt_ms(self) -> float | None:
        with self._lock:
            return self._last_rtt_ms

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._consecutive_failures

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def reset_circuit(self) -> None:
        with self._lock:
            self._circuit_state = "closed"
            self._consecutive_failures = 0
            self._opened_at = 0.0
            self._last_error = None

    def close(self) -> None:
        with self._ws_lock:
            if self._ws_conn is not None:
                self._ws_conn.close()
                self._ws_conn = None

    def _auth_headers(self) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        if self._token:
            hdrs["Authorization"] = f"Bearer {self._token}"
        return hdrs

    def _http_scheme(self) -> str:
        if self._scheme in ("wss", "https"):
            return "https"
        return "http"

    def _ws_scheme(self) -> str:
        if self._scheme in ("wss", "https"):
            return "wss"
        return "ws"

    def _http_request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, bytes]:
        conn_cls = http.client.HTTPSConnection if self._http_scheme() == "https" else http.client.HTTPConnection
        conn = conn_cls(self._host, self._port, timeout=self.timeout_s)
        full_path = f"{self._base_path}{path}"
        req_headers = self._auth_headers()
        if headers:
            req_headers.update(headers)
        try:
            conn.request(method, full_path, body=body, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
            return int(resp.status), raw
        finally:
            conn.close()

    def _record_success(self, rtt_ms: float) -> None:
        with self._lock:
            self._last_rtt_ms = round(rtt_ms, 2)
            self._consecutive_failures = 0
            self._circuit_state = "closed"
            self._last_error = None

    def _record_failure(self, err: str) -> None:
        with self._lock:
            self._consecutive_failures += 1
            self._last_error = err
            if self._circuit_state == "half_open" or self._consecutive_failures >= self.failure_threshold:
                self._circuit_state = "open"
                self._opened_at = time.monotonic()

    def capabilities(self) -> dict[str, Any]:
        """Query `GET /api/v1/remote/capabilities`."""
        t0 = time.perf_counter()
        try:
            status, raw = self._http_request("GET", "/api/v1/remote/capabilities")
        except OSError as exc:
            raise RemoteInferenceError(f"Capabilities request failed: {exc}") from exc
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        if status != 200:
            raise RemoteInferenceError(f"Capabilities returned HTTP {status}")
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise InvalidRemoteResponseError(f"Malformed capabilities JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise InvalidRemoteResponseError("Capabilities response must be a JSON object")
        self._record_success(rtt_ms)
        return data

    def is_available(self) -> bool:
        """Return True if remote server is usable; probes capabilities when `half_open` recovery window opens."""
        should_probe = False
        with self._lock:
            if self._circuit_state == "closed":
                return True
            if self._circuit_state == "open":
                if (time.monotonic() - self._opened_at) < self.recovery_timeout_s:
                    return False
                self._circuit_state = "half_open"
                should_probe = True
            elif self._circuit_state == "half_open":
                should_probe = True

        if should_probe:
            try:
                self.capabilities()
                return True
            except Exception as exc:  # noqa: BLE001
                self._record_failure(f"Half-open probe failed: {exc}")
                return False
        return False

    def _acquire_slot(self) -> int:
        with self._cond:
            self._latest_seq += 1
            my_seq = self._latest_seq
            while self._inflight >= self.max_inflight:
                if my_seq < self._latest_seq:
                    raise PreemptedFrameError("Newer frame preempted queued frame")
                self._cond.wait(timeout=self.timeout_s)
                if my_seq < self._latest_seq:
                    raise PreemptedFrameError("Newer frame preempted queued frame")
                if self._inflight >= self.max_inflight:
                    raise PreemptedFrameError("Inflight queue saturated")
            self._inflight += 1
            return my_seq

    def _release_slot(self) -> None:
        with self._cond:
            self._inflight = max(0, self._inflight - 1)
            self._cond.notify_all()

    def _infer_via_http(self, envelope: dict[str, Any]) -> bytes:
        body = json.dumps(envelope, separators=(",", ":"), allow_nan=False).encode("utf-8")
        status, raw = self._http_request(
            "POST",
            "/api/v1/infer/frame",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        if status >= 400:
            raise RemoteInferenceError(f"Remote inference HTTP {status}")
        return raw

    def _infer_via_ws(self, envelope: dict[str, Any]) -> bytes:
        msg = json.dumps(envelope, separators=(",", ":"), allow_nan=False)
        with self._ws_lock:
            if self._ws_conn is None or self._ws_conn.closed:
                ws_url = f"{self._ws_scheme()}://{self._host}:{self._port}{self._base_path}/ws/v1/infer"
                self._ws_conn = ws_connect_client(
                    ws_url,
                    headers=self._auth_headers(),
                    timeout=self.timeout_s,
                    max_payload_bytes=MAX_RESPONSE_BYTES,
                )
            conn = self._ws_conn
            try:
                conn.send_text(msg)
                opcode, raw = conn.recv_frame()
                if opcode not in (OP_TEXT, OP_BINARY):
                    raise InvalidRemoteResponseError(f"Unexpected WebSocket opcode {opcode}")
                return raw
            except (WebSocketError, OSError):
                conn.close()
                self._ws_conn = None
                raise

    def infer_frame(
        self,
        frame_bgr_or_jpeg: np.ndarray | bytes | bytearray,
        *,
        camera_id: str = "dashcam_0",
        frame_idx: int = 0,
        timestamp_s: float = 0.0,
        mode: str = "balanced",
        imgsz: int = 640,
        homography: Any = None,
        reset_state: bool = False,
        jpeg_quality: int = 80,
    ) -> dict[str, Any]:
        """Send one frame for remote GPU inference, enforcing circuit breaker and response validation."""
        if not self.is_available():
            raise CircuitOpenError("Remote inference circuit breaker is open")

        jpeg_bytes = _encode_frame_to_jpeg(frame_bgr_or_jpeg, quality=jpeg_quality)
        h_payload = homography.tolist() if isinstance(homography, np.ndarray) else homography
        envelope = {
            "camera_id": str(camera_id),
            "frame_idx": int(frame_idx),
            "timestamp_s": float(timestamp_s),
            "mode": str(mode),
            "imgsz": int(imgsz),
            "homography": h_payload,
            "image_b64": base64.b64encode(jpeg_bytes).decode("ascii"),
            "reset_state": bool(reset_state),
        }

        self._acquire_slot()
        t0 = time.perf_counter()
        try:
            if self._transport == "ws":
                raw = self._infer_via_ws(envelope)
            else:
                raw = self._infer_via_http(envelope)
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            if rtt_ms > (self.timeout_s * 1000.0):
                raise TimeoutError(f"Remote inference exceeded timeout ({rtt_ms:.1f} ms > {self.timeout_s*1000.0:.1f} ms)")
            validated = validate_frame_infer_response(raw, max_bytes=MAX_RESPONSE_BYTES)
            self._record_success(rtt_ms)
            return validated
        except PreemptedFrameError:
            raise
        except Exception as exc:
            self._record_failure(f"{type(exc).__name__}: {exc}")
            if isinstance(exc, RemoteInferenceError):
                raise
            raise RemoteInferenceError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            self._release_slot()
