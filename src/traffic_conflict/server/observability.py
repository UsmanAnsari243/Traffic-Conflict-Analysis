"""Stdlib-first structured JSON logging, secret redaction, X-Request-ID correlation, and Prometheus metrics."""
from __future__ import annotations

import contextvars
import json
import logging
import os
import re
import threading
import time
import uuid
from datetime import UTC, datetime
from typing import Any

try:
    import prometheus_client as _prom_client  # type: ignore[import-not-found]
except ImportError:
    _prom_client = None

try:
    from pythonjsonlogger import jsonlogger as _py_jsonlogger  # type: ignore[import-not-found]
except ImportError:
    _py_jsonlogger = None

_REQUEST_ID_CTX: contextvars.ContextVar[str] = contextvars.ContextVar("tca_request_id", default="")
_REQ_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

_BEARER_RE = re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+|bearer\s+)([^\s\"',;]+)")
_QUERY_SECRET_RE = re.compile(r"(?i)([?&](?:token|api_key|api_token|ticket|secret|access_token)=)([^&\s\"']+)")
_KV_SECRET_RE = re.compile(
    r"(?i)(\"(?:api_token|token|authorization|x-api-key|secret)\"\s*:\s*\")([^\"]+)(\")"
)
_HEADER_KEY_RE = re.compile(r"(?i)(x-api-key\s*[:=]\s*)([^\s\"',;]+)")


def redact_secrets(text: str | None) -> str:
    """Scrub bearer tokens, API keys, tickets, and configured TCA_API_TOKEN from logs."""
    if not text:
        return ""
    out = str(text)
    out = _BEARER_RE.sub(r"\1[REDACTED]", out)
    out = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", out)
    out = _KV_SECRET_RE.sub(r"\1[REDACTED]\3", out)
    out = _HEADER_KEY_RE.sub(r"\1[REDACTED]", out)
    env_tok = os.environ.get("TCA_API_TOKEN", "").strip()
    if env_tok and len(env_tok) >= 4 and env_tok in out:
        out = out.replace(env_tok, "[REDACTED]")
    return out


def sanitize_request_id(raw: str | None) -> str:
    """Validate incoming X-Request-ID or generate a compact correlation ID."""
    cand = (raw or "").strip()
    if cand and _REQ_ID_RE.match(cand):
        return cand
    return f"req_{uuid.uuid4().hex[:12]}"


def get_request_id() -> str:
    return _REQUEST_ID_CTX.get()


def set_request_id(request_id: str) -> contextvars.Token[str]:
    return _REQUEST_ID_CTX.set(request_id)


def reset_request_id(token: contextvars.Token[str]) -> None:
    _REQUEST_ID_CTX.reset(token)


class JsonLogFormatter(logging.Formatter):
    """Stdlib single-line JSON log formatter with X-Request-ID correlation and token redaction."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds")
        msg = redact_secrets(record.getMessage())
        payload: dict[str, Any] = {
            "ts": ts,
            "level": record.levelname,
            "logger": record.name,
            "msg": msg,
        }
        req_id = getattr(record, "request_id", None) or get_request_id()
        if req_id:
            payload["request_id"] = req_id
        if record.exc_info:
            payload["exc"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class RedactingTextFormatter(logging.Formatter):
    """Standard text formatter that guarantees zero token leakage in plain logs."""

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        req_id = getattr(record, "request_id", None) or get_request_id()
        scrubbed = redact_secrets(rendered)
        if req_id and f"[{req_id}]" not in scrubbed:
            return f"[{req_id}] {scrubbed}"
        return scrubbed


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "request_id", None):
            record.request_id = get_request_id()
        return True


def build_log_formatter(log_format: str | None = None) -> logging.Formatter:
    """Build JSON or text log formatter per TCA_LOG_FORMAT (stdlib-first)."""
    fmt_mode = (log_format if log_format is not None else os.environ.get("TCA_LOG_FORMAT", "text")).strip().lower()
    if fmt_mode == "json":
        if _py_jsonlogger is not None and os.environ.get("TCA_USE_PYTHON_JSON_LOGGER", "").strip() == "1":
            class _SafePyJsonFormatter(_py_jsonlogger.JsonFormatter):
                def format(self, record: logging.LogRecord) -> str:
                    return redact_secrets(super().format(record))

            return _SafePyJsonFormatter("%(asctime)s %(levelname)s %(name)s %(message)s %(request_id)s")
        return JsonLogFormatter()
    return RedactingTextFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")


def configure_logging(level: int = logging.INFO, *, log_format: str | None = None) -> None:
    """Configure root logging with redaction and optional JSON format (TCA_LOG_FORMAT=json)."""
    formatter = build_log_formatter(log_format=log_format)
    root = logging.getLogger()
    root.setLevel(level)
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        handler.addFilter(_RequestIdFilter())
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            handler.setFormatter(formatter)
            if not any(isinstance(f, _RequestIdFilter) for f in handler.filters):
                handler.addFilter(_RequestIdFilter())


def _prom_escape_label(value: Any) -> str:
    s = str(value)
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _normalize_path_group(path: str) -> str:
    if path.startswith("/api/v1/cameras/"):
        tail = path.rsplit("/", 1)[-1]
        return f"/api/v1/cameras/{{id}}/{tail}" if tail in ("telemetry", "stream", "start", "stop", "tts", "calibrate-dashcam") else "/api/v1/cameras/{id}"
    if path.startswith("/api/v1/intersections/"):
        return "/api/v1/intersections/{id}/analyze" if path.endswith("/analyze") else "/api/v1/intersections/{id}"
    if path.startswith("/api/v1/warnings/"):
        return "/api/v1/warnings/{id}"
    if path.startswith("/api/v1/analyses/"):
        return "/api/v1/analyses/{id}"
    if path.startswith("/outputs/"):
        return "/outputs/*"
    if path.startswith("/data/"):
        return "/data/*"
    return path


class MetricsCollector:
    """Thread-safe stdlib-first metrics registry with Prometheus v0.0.4 and JSON exposition."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._start_time = time.monotonic()
        self._http_requests: dict[tuple[str, str, int], int] = {}
        self._http_latency_sum_ms: dict[tuple[str, str], float] = {}
        self._http_latency_count: dict[tuple[str, str], int] = {}
        self._rate_limited_total: int = 0
        self._auth_failures_total: int = 0
        self._ws_connections_active: int = 0
        self._ws_messages_total: int = 0

    def record_http_request(self, method: str, path: str, status: int, duration_ms: float) -> None:
        grp = _normalize_path_group(path)
        m = str(method or "GET").upper()
        st = int(status)
        dur = max(0.0, float(duration_ms))
        with self._lock:
            key = (m, grp, st)
            self._http_requests[key] = self._http_requests.get(key, 0) + 1
            lkey = (m, grp)
            self._http_latency_sum_ms[lkey] = self._http_latency_sum_ms.get(lkey, 0.0) + dur
            self._http_latency_count[lkey] = self._http_latency_count.get(lkey, 0) + 1
            if st == 429:
                self._rate_limited_total += 1
            elif st in (401, 403):
                self._auth_failures_total += 1

    def ws_opened(self) -> None:
        with self._lock:
            self._ws_connections_active += 1

    def ws_closed(self) -> None:
        with self._lock:
            self._ws_connections_active = max(0, self._ws_connections_active - 1)

    def ws_message(self) -> None:
        with self._lock:
            self._ws_messages_total += 1

    def uptime_s(self) -> float:
        return max(0.0, time.monotonic() - self._start_time)

    def snapshot_http(self) -> dict[str, Any]:
        with self._lock:
            total = sum(self._http_requests.values())
            req_items = list(self._http_requests.items())
            lat_sum = dict(self._http_latency_sum_ms)
            lat_cnt = dict(self._http_latency_count)
            return {
                "http_requests_total": total,
                "http_requests_by_route": req_items,
                "http_latency_sum_ms": lat_sum,
                "http_latency_count": lat_cnt,
                "rate_limited_total": self._rate_limited_total,
                "auth_failures_total": self._auth_failures_total,
                "ws_connections_active": self._ws_connections_active,
                "ws_messages_total": self._ws_messages_total,
                "uptime_s": round(self.uptime_s(), 3),
            }


GLOBAL_METRICS = MetricsCollector()


def _aggregate_live_telemetry(camera_statuses: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    statuses = list(camera_statuses or [])
    active_streams = 0
    total_processed = 0
    total_dropped = 0
    total_warnings = 0
    tts_spoken = 0
    tts_suppressed = 0
    tts_preempted = 0
    fps_vals: list[float] = []
    lat_vals: list[float] = []
    queue_depth = 0
    remote_circuit_state = "disabled"
    inference_backend = "local_cpu"
    remote_rtt_ms: float | None = None

    for st in statuses:
        if not isinstance(st, dict):
            continue
        state = str(st.get("state") or st.get("status") or "")
        if state in ("running", "connected", "connecting", "degraded"):
            active_streams += 1
        total_processed += int(st.get("frame") or st.get("processed_frames") or 0)
        total_dropped += int(st.get("dropped_frames") or 0)
        total_warnings += int(st.get("alerts") or len(st.get("active_warnings") or []))
        tts_st = st.get("tts_stats") or {}
        if isinstance(tts_st, dict):
            tts_spoken += int(tts_st.get("spoken_count") or 0)
            tts_suppressed += int(tts_st.get("suppressed_count") or 0)
            tts_preempted += int(tts_st.get("preempted_count") or 0)
        fps = st.get("processing_fps")
        if fps is not None and float(fps) > 0:
            fps_vals.append(float(fps))
        lat = st.get("end_to_end_latency_ms")
        if lat is not None and float(lat) >= 0:
            lat_vals.append(float(lat))
        if st.get("queue_depth") is not None:
            queue_depth += int(st.get("queue_depth") or 0)
        rc_state = str(st.get("remote_circuit_state") or "disabled")
        if rc_state != "disabled":
            remote_circuit_state = rc_state
        if st.get("inference_backend"):
            inference_backend = str(st["inference_backend"])
        if st.get("remote_rtt_ms") is not None:
            remote_rtt_ms = float(st["remote_rtt_ms"])

    lat_sorted = sorted(lat_vals)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * (len(lat_sorted) - 1)))] if lat_sorted else 0.0
    mean_fps = (sum(fps_vals) / len(fps_vals)) if fps_vals else 0.0

    return {
        "active_streams": active_streams,
        "processing_fps": round(mean_fps, 2),
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "processed_frames": total_processed,
        "dropped_frames": total_dropped,
        "queue_depth": queue_depth,
        "active_warnings": total_warnings,
        "tts_spoken_count": tts_spoken,
        "tts_suppressed_count": tts_suppressed,
        "tts_preempted_count": tts_preempted,
        "remote_circuit_state": remote_circuit_state,
        "remote_fallback_state": inference_backend,
        "inference_backend": inference_backend,
        "remote_rtt_ms": remote_rtt_ms,
    }


def collect_json_telemetry(
    *,
    collector: MetricsCollector | None = None,
    camera_statuses: list[dict[str, Any]] | None = None,
    ready: bool = True,
) -> dict[str, Any]:
    """Build structured JSON telemetry payload for GET /api/v1/metrics."""
    mc = collector or GLOBAL_METRICS
    http_snap = mc.snapshot_http()
    live = _aggregate_live_telemetry(camera_statuses)
    return {
        "service": "traffic_conflict_ai",
        "ready": bool(ready),
        "uptime_s": http_snap["uptime_s"],
        "http_requests_total": http_snap["http_requests_total"],
        "rate_limited_total": http_snap["rate_limited_total"],
        "auth_failures_total": http_snap["auth_failures_total"],
        "ws_connections_active": http_snap["ws_connections_active"],
        "ws_messages_total": http_snap["ws_messages_total"],
        **live,
    }


def format_prometheus_text(
    *,
    collector: MetricsCollector | None = None,
    camera_statuses: list[dict[str, Any]] | None = None,
    ready: bool = True,
) -> str:
    """Format Prometheus text exposition v0.0.4 (stdlib-first, zero external deps required)."""
    mc = collector or GLOBAL_METRICS
    http_snap = mc.snapshot_http()
    live = _aggregate_live_telemetry(camera_statuses)

    lines: list[str] = [
        "# HELP tca_process_uptime_seconds Server uptime in seconds.",
        "# TYPE tca_process_uptime_seconds gauge",
        f"tca_process_uptime_seconds {http_snap['uptime_s']:.3f}",
        "# HELP tca_server_ready 1 when risk model and detector weights are available.",
        "# TYPE tca_server_ready gauge",
        f"tca_server_ready {1 if ready else 0}",
        "# HELP tca_http_requests_total Total HTTP requests handled.",
        "# TYPE tca_http_requests_total counter",
    ]
    for (method, route, status), count in sorted(http_snap["http_requests_by_route"]):
        lines.append(
            f'tca_http_requests_total{{method="{_prom_escape_label(method)}",'
            f'route="{_prom_escape_label(route)}",status="{status}"}} {count}'
        )
    lines.extend([
        "# HELP tca_http_request_duration_ms_sum Cumulative HTTP request duration in milliseconds.",
        "# TYPE tca_http_request_duration_ms_sum counter",
    ])
    for (method, route), total_ms in sorted(http_snap["http_latency_sum_ms"].items()):
        lines.append(
            f'tca_http_request_duration_ms_sum{{method="{_prom_escape_label(method)}",'
            f'route="{_prom_escape_label(route)}"}} {total_ms:.3f}'
        )
    lines.extend([
        "# HELP tca_rate_limited_total Total HTTP 429 rate-limited responses.",
        "# TYPE tca_rate_limited_total counter",
        f"tca_rate_limited_total {http_snap['rate_limited_total']}",
        "# HELP tca_auth_failures_total Total HTTP 401/403 authentication or policy refusals.",
        "# TYPE tca_auth_failures_total counter",
        f"tca_auth_failures_total {http_snap['auth_failures_total']}",
        "# HELP tca_ws_connections_active Active WebSocket connections.",
        "# TYPE tca_ws_connections_active gauge",
        f"tca_ws_connections_active {http_snap['ws_connections_active']}",
        "# HELP tca_ws_messages_total Total WebSocket messages processed.",
        "# TYPE tca_ws_messages_total counter",
        f"tca_ws_messages_total {http_snap['ws_messages_total']}",
        "# HELP tca_active_streams Currently active live camera streams.",
        "# TYPE tca_active_streams gauge",
        f"tca_active_streams {live['active_streams']}",
        "# HELP tca_stream_processing_fps Mean live stream processing FPS.",
        "# TYPE tca_stream_processing_fps gauge",
        f"tca_stream_processing_fps {live['processing_fps']:.2f}",
        "# HELP tca_stream_latency_p50_ms Live stream median end-to-end latency in milliseconds.",
        "# TYPE tca_stream_latency_p50_ms gauge",
        f"tca_stream_latency_p50_ms {live['p50_latency_ms']:.2f}",
        "# HELP tca_stream_latency_p95_ms Live stream p95 end-to-end latency in milliseconds.",
        "# TYPE tca_stream_latency_p95_ms gauge",
        f"tca_stream_latency_p95_ms {live['p95_latency_ms']:.2f}",
        "# HELP tca_frames_processed_total Total live frames processed.",
        "# TYPE tca_frames_processed_total counter",
        f"tca_frames_processed_total {live['processed_frames']}",
        "# HELP tca_frames_dropped_total Total stale frames dropped by bounded queues.",
        "# TYPE tca_frames_dropped_total counter",
        f"tca_frames_dropped_total {live['dropped_frames']}",
        "# HELP tca_stream_queue_depth Current bounded capture queue depth.",
        "# TYPE tca_stream_queue_depth gauge",
        f"tca_stream_queue_depth {live['queue_depth']}",
        "# HELP tca_active_warnings Active live traffic conflict warnings.",
        "# TYPE tca_active_warnings gauge",
        f"tca_active_warnings {live['active_warnings']}",
        "# HELP tca_tts_spoken_total Total TTS alerts spoken.",
        "# TYPE tca_tts_spoken_total counter",
        f"tca_tts_spoken_total {live['tts_spoken_count']}",
        "# HELP tca_tts_suppressed_total Total repetitive TTS alerts suppressed.",
        "# TYPE tca_tts_suppressed_total counter",
        f"tca_tts_suppressed_total {live['tts_suppressed_count']}",
        "# HELP tca_tts_preempted_total Total lower-priority TTS utterances preempted.",
        "# TYPE tca_tts_preempted_total counter",
        f"tca_tts_preempted_total {live['tts_preempted_count']}",
        "# HELP tca_remote_circuit_open 1 if remote GPU circuit breaker is currently open.",
        "# TYPE tca_remote_circuit_open gauge",
        f"tca_remote_circuit_open {1 if live['remote_circuit_state'] == 'open' else 0}",
    ])
    if live["remote_rtt_ms"] is not None:
        lines.extend([
            "# HELP tca_remote_rtt_ms Last measured remote GPU server round-trip latency in ms.",
            "# TYPE tca_remote_rtt_ms gauge",
            f"tca_remote_rtt_ms {live['remote_rtt_ms']:.2f}",
        ])
    return "\n".join(lines) + "\n"
