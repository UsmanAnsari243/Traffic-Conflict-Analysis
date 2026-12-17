"""Remote GPU Inference Server (`ThreadingHTTPServer` + stdlib RFC 6455 WebSocket `/ws/v1/infer`)."""
from __future__ import annotations

import base64
import hmac
import http.server
import json
import logging
import math
import os
import re
import socketserver
import threading
import time
import urllib.parse
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..compute.colab_gpu import detect_gpu_profile
from .security import safe_error_message
from .ws_stream import (
    OP_BINARY,
    OP_TEXT,
    WebSocketError,
    is_websocket_upgrade,
    perform_server_handshake,
)

_LOG = logging.getLogger(__name__)
MAX_INFER_PAYLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_API_TOKEN_BYTES = 32


def validate_api_token(token: str | None = None) -> str:
    """Ensure remote inference API token is configured and >= 32 bytes."""
    resolved = (token if token is not None else os.environ.get("TCA_API_TOKEN", "")).strip()
    if len(resolved.encode("utf-8")) < MIN_API_TOKEN_BYTES:
        raise ValueError(
            f"TCA_API_TOKEN must be at least {MIN_API_TOKEN_BYTES} bytes for remote GPU inference server"
        )
    return resolved


def _verify_auth_headers(headers: Any, expected_token: str) -> bool:
    if headers is None:
        return False
    raw = str(headers.get("Authorization") or headers.get("X-API-Key") or "").strip()
    candidate = raw[7:].strip() if raw.lower().startswith("bearer ") else raw
    if not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected_token.encode("utf-8"))


def _sanitize_camera_id(raw: Any) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw or "dashcam_0").strip())[:64]
    return s or "dashcam_0"


def _parse_homography(raw: Any) -> np.ndarray | None:
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        raise ValueError("homography must be a finite 3x3 matrix")
    return arr


def _parse_multipart_form_data(content_type: str, body: bytes) -> tuple[bytes, dict[str, Any]]:
    """Stdlib-only multipart/form-data parser (Python 3.11-3.14 compatible, zero deprecated `cgi`)."""
    m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, flags=re.IGNORECASE)
    if not m:
        raise ValueError("Missing multipart boundary")
    boundary = (m.group(1) or m.group(2)).encode("latin-1")
    delim = b"--" + boundary
    parts = body.split(delim)

    image_bytes: bytes | None = None
    meta: dict[str, Any] = {}
    for part in parts[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        sep = part.find(b"\r\n\r\n")
        if sep < 0:
            continue
        hdr_bytes = part[:sep]
        payload = part[sep + 4 :]
        hdr_text = hdr_bytes.decode("latin-1", errors="replace")
        name_m = re.search(r'name="([^"]+)"', hdr_text)
        field_name = name_m.group(1) if name_m else ""
        if field_name in ("image", "frame", "file"):
            image_bytes = payload
        elif field_name == "meta":
            parsed = json.loads(payload.decode("utf-8"))
            if isinstance(parsed, dict):
                meta.update(parsed)
        elif field_name in ("camera_id", "frame_idx", "timestamp_s", "mode", "imgsz", "reset_state"):
            val = payload.decode("utf-8", errors="replace").strip()
            if field_name == "frame_idx":
                meta[field_name] = int(val)
            elif field_name == "timestamp_s":
                meta[field_name] = float(val)
            elif field_name == "imgsz":
                meta[field_name] = int(val)
            elif field_name == "reset_state":
                meta[field_name] = val.lower() in ("1", "true", "yes")
            else:
                meta[field_name] = val

    if image_bytes is None or not image_bytes:
        raise ValueError("Multipart request missing 'image' field")
    return image_bytes, meta


def _lazy_m3_guidance_and_tts() -> tuple[Any | None, Any | None]:
    """Optional lazy import of M3 directional guidance + TTS scheduler so M2 runs standalone."""
    guidance_engine = None
    tts_scheduler = None
    try:
        from ..pipeline.guidance import DirectionalGuidanceEngine

        guidance_engine = DirectionalGuidanceEngine()
    except Exception:  # noqa: BLE001
        guidance_engine = None
    try:
        from ..pipeline.tts_scheduler import TTSScheduler

        tts_scheduler = TTSScheduler()
    except Exception:  # noqa: BLE001
        tts_scheduler = None
    return guidance_engine, tts_scheduler


class _CameraInferenceState:
    """Stateful per-camera detector, optional M3 guidance engine, and TTS scheduler."""

    def __init__(
        self,
        camera_id: str,
        detector: Any,
        *,
        guidance_engine: Any = None,
        tts_scheduler: Any = None,
    ) -> None:
        self.camera_id = camera_id
        self.detector = detector
        self.guidance_engine = guidance_engine
        self.tts_scheduler = tts_scheduler
        self.lock = threading.Lock()
        self.frame_counter = 0


class RemoteInferenceEngine:
    """Manages bounded per-`camera_id` stateful GPU/CPU inference sessions and capabilities."""

    def __init__(
        self,
        *,
        weights: str | None = None,
        risk_model_path: str | None = "active",
        default_mode: str = "balanced",
        max_concurrent_streams: int = 8,
        detector_factory: Callable[..., Any] | None = None,
        include_annotated_jpeg: bool = True,
        jpeg_quality: int = 80,
    ) -> None:
        self.weights = weights
        self.risk_model_path = risk_model_path
        self.default_mode = str(default_mode or "balanced")
        self.max_concurrent_streams = max(1, int(max_concurrent_streams))
        self.detector_factory = detector_factory
        self.include_annotated_jpeg = bool(include_annotated_jpeg)
        self.jpeg_quality = int(jpeg_quality)

        self._sessions_lock = threading.Lock()
        self._sessions: OrderedDict[str, _CameraInferenceState] = OrderedDict()

        self._gpu_profile = detect_gpu_profile()
        self._device_label = str(self._gpu_profile.get("device") or "cpu")
        self._cached_active_detector = Path(str(self.weights)).name if self.weights else "yolo26n.pt"
        self._cached_active_risk = (
            Path(str(self.risk_model_path)).name
            if (self.risk_model_path and self.risk_model_path != "active")
            else "active"
        )

    def capabilities(self) -> dict[str, Any]:
        """Return hardware, active model, and codec capabilities."""
        return {
            "service": "traffic_conflict_remote_infer",
            "gpu_name": self._gpu_profile.get("gpu_name") or "CPU",
            "gpu_tier": str(self._gpu_profile.get("tier") or "cpu"),
            "vram_gb": float(self._gpu_profile.get("total_memory_gb") or 0.0),
            "precision": str(self._gpu_profile.get("precision") or "float32"),
            "active_detector": self._cached_active_detector,
            "active_risk_model": self._cached_active_risk,
            "max_concurrent_streams": self.max_concurrent_streams,
            "supported_codecs": ["jpeg", "png", "ws_binary", "ws_json"],
        }

    def _create_detector(
        self,
        *,
        mode: str,
        imgsz: int,
        homography: np.ndarray | None,
    ) -> Any:
        if self.detector_factory is not None:
            return self.detector_factory(
                weights=self.weights,
                model_path=self.risk_model_path,
                mode=mode,
                imgsz=imgsz,
                homography=homography,
            )
        from ..pipeline.stream import LiveConflictDetector

        return LiveConflictDetector(
            weights=self.weights,
            homography=homography,
            model_path=self.risk_model_path,
            imgsz=imgsz,
            mode=mode,
        )

    def _get_or_create_session(
        self,
        camera_id: str,
        *,
        mode: str,
        imgsz: int,
        homography: np.ndarray | None,
        reset_state: bool,
    ) -> _CameraInferenceState:
        with self._sessions_lock:
            if reset_state and camera_id in self._sessions:
                self._sessions.pop(camera_id, None)
            if camera_id in self._sessions:
                state = self._sessions[camera_id]
                self._sessions.move_to_end(camera_id)
                return state
            while len(self._sessions) >= self.max_concurrent_streams:
                self._sessions.popitem(last=False)
            detector = self._create_detector(mode=mode, imgsz=imgsz, homography=homography)
            g_eng, tts = _lazy_m3_guidance_and_tts()
            state = _CameraInferenceState(
                camera_id,
                detector,
                guidance_engine=g_eng,
                tts_scheduler=tts,
            )
            self._sessions[camera_id] = state
            return state

    def infer_frame(
        self,
        *,
        image_bytes: bytes,
        camera_id: str = "dashcam_0",
        frame_idx: int | None = None,
        timestamp_s: float | None = None,
        mode: str | None = None,
        imgsz: int = 640,
        homography: Any = None,
        reset_state: bool = False,
    ) -> dict[str, Any]:
        """Decode image, run stateful per-camera tracking/risk/guidance, and return `FrameInferResponse`."""
        cam_id = _sanitize_camera_id(camera_id)
        h_mat = _parse_homography(homography)
        if not image_bytes:
            raise ValueError("Empty image payload")
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise ValueError("Failed to decode image bytes (expected valid JPEG/PNG)")

        resolved_mode = str(mode or self.default_mode)
        resolved_imgsz = max(160, min(2048, int(imgsz)))
        state = self._get_or_create_session(
            cam_id,
            mode=resolved_mode,
            imgsz=resolved_imgsz,
            homography=h_mat,
            reset_state=bool(reset_state),
        )

        with state.lock:
            if h_mat is not None:
                state.detector.homography = h_mat
            if frame_idx is None:
                state.frame_counter += 1
                f_idx = state.frame_counter
            else:
                f_idx = int(frame_idx)
                state.frame_counter = max(state.frame_counter, f_idx)
            ts = float(timestamp_s) if (timestamp_s is not None and math.isfinite(float(timestamp_s))) else (f_idx / 30.0)

            t0 = time.perf_counter()
            annotated, conflicts = state.detector.process_frame(frame, timestamp=ts)
            inf_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)

            tracks = list(getattr(state.detector, "latest_tracks", []) or [])
            ego_motion = str(getattr(state.detector, "ego_motion", "static"))
            raw_ego_spd = getattr(state.detector, "ego_speed_kmh", None)
            ego_spd: float | None = None
            if ego_motion != "unmeasured" and raw_ego_spd is not None and math.isfinite(float(raw_ego_spd)):
                ego_spd = round(float(raw_ego_spd), 2)
            camera_mode = str(getattr(state.detector, "camera_mode", "static"))

            # Optional M3 directional guidance & TTS scheduling
            directional_alerts: list[dict[str, Any]] = []
            guidance: dict[str, Any] = {}
            tts_events: list[dict[str, Any]] = []
            existing_guidance = getattr(state.detector, "latest_guidance", None)
            if isinstance(existing_guidance, dict) and existing_guidance:
                guidance = dict(existing_guidance)
                directional_alerts = list(
                    getattr(state.detector, "latest_directional_alerts", None)
                    or guidance.get("directional_alerts")
                    or []
                )
                tts_events = list(getattr(state.detector, "latest_tts_events", None) or [])
            else:
                if state.guidance_engine is not None:
                    try:
                        ego_mps = (ego_spd / 3.6) if ego_spd is not None else 0.0
                        raw_origin = getattr(state.detector, "world_origin", (0.0, 0.0))
                        origin_x, origin_y = 0.0, 0.0
                        if raw_origin is not None:
                            try:
                                if len(raw_origin) >= 2:
                                    ox, oy = float(raw_origin[0]), float(raw_origin[1])
                                    if math.isfinite(ox) and math.isfinite(oy):
                                        origin_x, origin_y = ox, oy
                            except (TypeError, IndexError, ValueError):
                                origin_x, origin_y = 0.0, 0.0

                        last_ego = getattr(state.detector, "_last_ego", None)
                        vx_cam, vy_cam = 0.0, ego_mps
                        if last_ego is not None:
                            try:
                                if len(last_ego) >= 3:
                                    lvx, lvy = float(last_ego[1]), float(last_ego[2])
                                    if math.isfinite(lvx) and math.isfinite(lvy):
                                        vx_cam, vy_cam = lvx, lvy
                            except (TypeError, IndexError, ValueError):
                                vx_cam, vy_cam = 0.0, ego_mps

                        if math.hypot(vx_cam, vy_cam) > 0.3:
                            ego_hdg = math.atan2(vy_cam, vx_cam)
                        else:
                            raw_hdg = getattr(state.detector, "ego_heading", 0.5 * math.pi)
                            try:
                                hdg_val = float(raw_hdg)
                                ego_hdg = hdg_val if math.isfinite(hdg_val) else (0.5 * math.pi)
                            except (TypeError, ValueError):
                                ego_hdg = 0.5 * math.pi

                        calibrated = bool(
                            getattr(state.detector, "_user_homography", False)
                            or getattr(state.detector, "_scale_locked", False)
                        )
                        guidance = state.guidance_engine.evaluate(
                            tracks,
                            ego_state={
                                "x": origin_x,
                                "y": origin_y,
                                "vx": vx_cam,
                                "vy": vy_cam,
                                "heading": ego_hdg,
                                "speed_mps": ego_mps,
                                "ego_speed_kmh": ego_spd,
                                "ego_motion": ego_motion,
                            },
                            frame_width=int(frame.shape[1]),
                            frame_height=int(frame.shape[0]),
                            calibrated=calibrated,
                            timestamp_s=ts,
                        )
                        directional_alerts = list(guidance.get("directional_alerts") or [])
                    except Exception as exc:  # noqa: BLE001
                        _LOG.debug("Optional M3 guidance failed: %s", exc)
                if state.tts_scheduler is not None:
                    try:
                        tts_events = list(state.tts_scheduler.step(ts, directional_alerts))
                    except Exception as exc:  # noqa: BLE001
                        _LOG.debug("Optional M3 TTS failed: %s", exc)

            annotated_b64 = ""
            if self.include_annotated_jpeg and annotated is not None and getattr(annotated, "size", 0) > 0:
                ok_enc, jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                if ok_enc:
                    annotated_b64 = base64.b64encode(jpg.tobytes()).decode("ascii")

            dev_spec = getattr(state.detector, "device_spec", None)
            dev_label = str(dev_spec.get("device") if isinstance(dev_spec, dict) else self._device_label)

            return {
                "camera_id": cam_id,
                "frame_idx": f_idx,
                "timestamp_s": round(ts, 4),
                "device": dev_label,
                "inference_ms": round(inf_ms, 2),
                "ego_speed_kmh": ego_spd,
                "camera_mode": camera_mode,
                "tracks": tracks,
                "conflicts": list(conflicts or []),
                "directional_alerts": directional_alerts,
                "guidance": guidance,
                "tts_events": tts_events,
                "annotated_jpeg_b64": annotated_b64,
            }


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_remote_inference_server(
    host: str = "127.0.0.1",
    port: int = 8100,
    *,
    api_token: str | None = None,
    engine: RemoteInferenceEngine | None = None,
) -> tuple[_ThreadingHTTPServer, RemoteInferenceEngine]:
    """Create a configured stdlib HTTP + RFC 6455 WebSocket remote GPU inference server."""
    token = validate_api_token(api_token)
    inf_engine = engine or RemoteInferenceEngine()

    class _RemoteInferHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            _LOG.debug("remote_infer %s - %s", self.client_address[0], fmt % args)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _require_auth(self) -> bool:
            if _verify_auth_headers(self.headers, token):
                return True
            self._send_json(401, {"error": "Unauthorized: valid API token required"})
            return False

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in ("/health", "/api/health"):
                self._send_json(200, {"status": "ok", "service": "traffic_conflict_remote_infer"})
                return

            if path == "/ws/v1/infer" and is_websocket_upgrade(self.headers):
                if not self._require_auth():
                    return
                self._handle_ws_infer(parsed.query)
                return

            if not self._require_auth():
                return

            if path == "/api/v1/remote/capabilities":
                self._send_json(200, inf_engine.capabilities())
                return

            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/v1/infer/frame":
                self._send_json(404, {"error": f"Unknown endpoint: {parsed.path}"})
                return
            if not self._require_auth():
                return

            raw_len = self.headers.get("Content-Length")
            try:
                content_len = int(raw_len) if raw_len is not None else -1
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length"})
                return
            if content_len < 0:
                self.close_connection = True
                self._send_json(411, {"error": "Content-Length required"})
                return
            if content_len > MAX_INFER_PAYLOAD_BYTES:
                self.close_connection = True
                self._send_json(413, {"error": f"Payload exceeds {MAX_INFER_PAYLOAD_BYTES} bytes"})
                return

            body = self.rfile.read(content_len)
            ctype = str(self.headers.get("Content-Type") or "application/json")
            try:
                if "multipart/form-data" in ctype.lower():
                    img_bytes, meta = _parse_multipart_form_data(ctype, body)
                else:
                    meta = json.loads(body.decode("utf-8"))
                    if not isinstance(meta, dict):
                        raise ValueError("JSON body must be an object")
                    b64 = meta.get("image_b64")
                    if not isinstance(b64, str) or not b64:
                        raise ValueError("JSON body requires non-empty 'image_b64'")
                    img_bytes = base64.b64decode(b64, validate=True)

                resp = inf_engine.infer_frame(
                    image_bytes=img_bytes,
                    camera_id=str(meta.get("camera_id") or "dashcam_0"),
                    frame_idx=meta.get("frame_idx"),
                    timestamp_s=meta.get("timestamp_s"),
                    mode=meta.get("mode"),
                    imgsz=int(meta.get("imgsz") or 640),
                    homography=meta.get("homography"),
                    reset_state=bool(meta.get("reset_state", False)),
                )
                self._send_json(200, resp)
            except ValueError as exc:
                self._send_json(400, {"error": safe_error_message(exc, "Invalid inference request")})
            except Exception as exc:  # noqa: BLE001
                _LOG.exception("Remote inference failed")
                self._send_json(500, {"error": safe_error_message(exc, "Inference failure")})

        def _handle_ws_infer(self, query_str: str) -> None:
            qs = urllib.parse.parse_qs(query_str)
            default_cam = _sanitize_camera_id((qs.get("camera_id") or ["dashcam_0"])[0])
            ws = None
            try:
                ws = perform_server_handshake(
                    self.connection,
                    self.headers,
                    max_payload_bytes=MAX_INFER_PAYLOAD_BYTES,
                )
                self.close_connection = True
                while not ws.closed:
                    msg = ws.recv_message()
                    if msg is None:
                        break
                    opcode, payload = msg
                    try:
                        if opcode == OP_BINARY:
                            resp = inf_engine.infer_frame(
                                image_bytes=payload,
                                camera_id=default_cam,
                            )
                        elif opcode == OP_TEXT:
                            meta = json.loads(payload.decode("utf-8"))
                            if not isinstance(meta, dict):
                                raise ValueError("WebSocket JSON payload must be an object")
                            b64 = meta.get("image_b64")
                            if not isinstance(b64, str) or not b64:
                                raise ValueError("WebSocket JSON requires 'image_b64'")
                            img_bytes = base64.b64decode(b64, validate=True)
                            resp = inf_engine.infer_frame(
                                image_bytes=img_bytes,
                                camera_id=str(meta.get("camera_id") or default_cam),
                                frame_idx=meta.get("frame_idx"),
                                timestamp_s=meta.get("timestamp_s"),
                                mode=meta.get("mode"),
                                imgsz=int(meta.get("imgsz") or 640),
                                homography=meta.get("homography"),
                                reset_state=bool(meta.get("reset_state", False)),
                            )
                        else:
                            continue
                        ws.send_json(resp)
                    except ValueError as exc:
                        ws.send_json({"error": safe_error_message(exc, "Invalid frame")})
            except WebSocketError as exc:
                _LOG.debug("WebSocket session ended: %s", exc)
            finally:
                if ws is not None:
                    ws.close()

    server = _ThreadingHTTPServer((host, int(port)), _RemoteInferHandler)
    return server, inf_engine
