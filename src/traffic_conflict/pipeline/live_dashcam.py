"""Bounded-queue live dashcam streaming pipeline with guidance, TTS, and FPS/latency budgets."""
from __future__ import annotations

import base64
import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from ..compute.hardware import resolve_compute_profile
from ..utils.config import get
from .guidance import DirectionalGuidanceEngine
from .tts_scheduler import TTSScheduler

_LOG = logging.getLogger(__name__)


def _budget_for_mode(mode: str) -> tuple[float, float]:
    key = str(mode or "balanced").lower()
    if key == "fast":
        key = "lightweight"
    elif key in ("accurate", "sota"):
        key = "high_performance"
    defaults = {
        "lightweight": (10.0, 100.0),
        "balanced": (15.0, 67.0),
        "high_performance": (25.0, 40.0),
        "custom": (15.0, 67.0),
    }
    def_fps, def_lat = defaults.get(key, (15.0, 67.0))
    fps_b = float(
        get("live_guidance", "streaming", "budgets", key, "target_fps", default=def_fps)
        or get("detection", "live_dashcam", "fps_budgets", key, default=def_fps)
    )
    lat_b = float(
        get("live_guidance", "streaming", "budgets", key, "max_latency_ms", default=def_lat)
        or get("detection", "live_dashcam", "latency_budgets_ms", key, default=def_lat)
    )
    return fps_b, lat_b


def open_dashcam_capture(source: str | int, *, buffer_size: int | None = None) -> cv2.VideoCapture:
    """Open webcam index, RTSP/HTTP URL, or video file with bounded capture buffering."""
    buf = int(
        buffer_size
        if buffer_size is not None
        else get("live_guidance", "streaming", "capture_buffer_size", default=1)
    )
    src: str | int = int(source) if isinstance(source, str) and source.isdigit() else source
    cap = cv2.VideoCapture(src)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, max(1, buf))
    except Exception as exc:  # noqa: BLE001
        _LOG.debug("CAP_PROP_BUFFERSIZE ignored by capture backend: %s", exc)
    return cap


class LiveDashcamPipeline:
    """Orchestrates bounded-queue frame ingestion, local/remote inference, guidance, and TTS."""

    def __init__(
        self,
        *,
        camera_id: str = "dashcam_0",
        mode: str = "balanced",
        detector: Any | None = None,
        detector_factory: Callable[..., Any] | None = None,
        guidance_engine: DirectionalGuidanceEngine | None = None,
        tts_scheduler: TTSScheduler | None = None,
        remote_client: Any | None = None,
        queue_maxsize: int | None = None,
        fps_budget: float | None = None,
        latency_budget_ms: float | None = None,
        degraded_frame_age_ms: float | None = None,
        degraded_fps_ratio: float | None = None,
    ):
        self.camera_id = str(camera_id)
        self.mode = str(mode or "balanced")
        self._detector = detector
        self._detector_factory = detector_factory
        self.guidance_engine = guidance_engine or DirectionalGuidanceEngine()
        self.tts_scheduler = tts_scheduler or TTSScheduler()
        self.remote_client = remote_client

        q_max = int(
            queue_maxsize
            if queue_maxsize is not None
            else get("live_guidance", "streaming", "queue_maxsize", default=2)
        )
        self.queue_maxsize = max(1, q_max)
        self._frame_q: queue.Queue[tuple[int, float, float, np.ndarray]] = queue.Queue(maxsize=self.queue_maxsize)

        mode_fps, mode_lat = _budget_for_mode(self.mode)
        self.fps_budget = float(fps_budget if fps_budget is not None else mode_fps)
        self.latency_budget_ms = float(latency_budget_ms if latency_budget_ms is not None else mode_lat)
        self.degraded_frame_age_ms = float(
            degraded_frame_age_ms
            if degraded_frame_age_ms is not None
            else get("live_guidance", "streaming", "degraded_frame_age_ms", default=500.0)
        )
        self.degraded_fps_ratio = float(
            degraded_fps_ratio
            if degraded_fps_ratio is not None
            else get("live_guidance", "streaming", "degraded_fps_ratio", default=0.6)
        )

        self._lock = threading.Lock()
        self._latencies_ms: deque[float] = deque(maxlen=120)
        self._proc_times: deque[float] = deque(maxlen=60)
        self._frame_seq = 0
        self.processed_frames = 0
        self.dropped_frames = 0
        self.processing_fps = 0.0
        self.frame_age_ms = 0.0
        self.end_to_end_latency_ms = 0.0
        self.degraded = False
        self.degraded_reason: str | None = None
        self.inference_backend = "local_cpu"
        self.remote_rtt_ms: float | None = None
        self.remote_circuit_state = "disabled" if remote_client is None else str(
            getattr(remote_client, "circuit_state", "closed")
        )
        self.latest_guidance: dict[str, Any] = {
            "highest_severity": "clear",
            "action": "none",
            "instruction": "Clear ahead",
            "recommended_speed_kmh": None,
            "directional_alerts": [],
            "zones": {},
        }
        self.latest_tts_events: list[dict[str, Any]] = []
        self.latest_tracks: list[dict[str, Any]] = []
        self.latest_conflicts: list[dict[str, Any]] = []

    def _ensure_local_detector(self) -> Any:
        if self._detector is not None:
            return self._detector
        if self._detector_factory is not None:
            self._detector = self._detector_factory()
            return self._detector
        from .stream import LiveConflictDetector

        compute = resolve_compute_profile(self.mode)
        self._detector = LiveConflictDetector(
            mode=compute["mode_map"],
            imgsz=compute["imgsz"],
            fps_default=self.fps_budget,
            multiscale=bool(compute["multiscale"]),
            guidance_engine=self.guidance_engine,
            tts_scheduler=self.tts_scheduler,
            enable_guidance=False,
        )
        return self._detector

    def push_frame(
        self,
        frame: np.ndarray,
        timestamp_s: float | None = None,
        *,
        frame_idx: int | None = None,
    ) -> bool:
        """Enqueue a frame into the bounded buffer, evicting the oldest stale frame when full."""
        evicted = False
        with self._lock:
            self._frame_seq += 1
            idx = int(frame_idx if frame_idx is not None else self._frame_seq)
        cap_mono = time.monotonic()
        ts = float(timestamp_s if timestamp_s is not None else (idx / max(self.fps_budget, 1.0)))

        if self._frame_q.full():
            try:
                self._frame_q.get_nowait()
                with self._lock:
                    self.dropped_frames += 1
                evicted = True
            except queue.Empty:
                pass
        try:
            self._frame_q.put_nowait((idx, cap_mono, ts, frame))
        except queue.Full:
            with self._lock:
                self.dropped_frames += 1
            evicted = True
        return not evicted

    def _infer_remote(
        self, frame: np.ndarray, *, frame_idx: int, timestamp_s: float
    ) -> dict[str, Any] | None:
        rc = self.remote_client
        if rc is None:
            self.remote_circuit_state = "disabled"
            self.remote_rtt_ms = None
            return None
        avail_fn = getattr(rc, "is_available", None)
        if callable(avail_fn) and not avail_fn():
            self.remote_circuit_state = str(getattr(rc, "circuit_state", "open"))
            self.remote_rtt_ms = getattr(rc, "last_rtt_ms", None)
            return None
        try:
            resp = rc.infer_frame(
                frame,
                camera_id=self.camera_id,
                frame_idx=frame_idx,
                timestamp_s=timestamp_s,
                mode=self.mode,
            )
            self.remote_circuit_state = str(getattr(rc, "circuit_state", "closed"))
            self.remote_rtt_ms = getattr(rc, "last_rtt_ms", None)
            if isinstance(resp, dict) and not resp.get("fallback"):
                return resp
            return None
        except Exception:  # noqa: BLE001
            self.remote_circuit_state = str(getattr(rc, "circuit_state", "open"))
            self.remote_rtt_ms = getattr(rc, "last_rtt_ms", None)
            return None

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_s: float | None = None,
        *,
        frame_idx: int | None = None,
        captured_mono: float | None = None,
    ) -> dict[str, Any]:
        """Run local or remote inference + directional guidance + anti-annoyance TTS on one frame."""
        t0 = time.perf_counter()
        mono_now = time.monotonic()
        cap_m = mono_now if captured_mono is None else float(captured_mono)
        frame_age_ms = max(0.0, (mono_now - cap_m) * 1000.0)
        idx = int(frame_idx if frame_idx is not None else (self.processed_frames + 1))
        ts = float(timestamp_s if timestamp_s is not None else (idx / max(self.fps_budget, 1.0)))

        h_img, w_img = frame.shape[:2]
        remote_resp = self._infer_remote(frame, frame_idx=idx, timestamp_s=ts)

        annotated = frame
        tracks: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []
        guidance_out: dict[str, Any] | None = None
        tts_events: list[dict[str, Any]] | None = None

        if remote_resp is not None:
            dev_label = str(remote_resp.get("device", "remote"))
            self.inference_backend = "remote_gpu" if "cuda" in dev_label.lower() else "remote"
            tracks = list(remote_resp.get("tracks") or [])
            conflicts = list(remote_resp.get("conflicts") or [])
            b64 = remote_resp.get("annotated_jpeg_b64")
            if isinstance(b64, str) and b64:
                try:
                    raw = base64.b64decode(b64, validate=True)
                    arr = np.frombuffer(raw, dtype=np.uint8)
                    dec = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if dec is not None:
                        annotated = dec
                except Exception as exc:  # noqa: BLE001
                    _LOG.debug("Failed to decode remote annotated JPEG: %s", exc)
            if isinstance(remote_resp.get("guidance"), dict) and remote_resp["guidance"]:
                guidance_out = dict(remote_resp["guidance"])
                if "directional_alerts" not in guidance_out:
                    guidance_out["directional_alerts"] = list(remote_resp.get("directional_alerts") or [])
            if isinstance(remote_resp.get("tts_events"), list):
                tts_events = list(remote_resp["tts_events"])
            ego_state = {
                "ego_speed_kmh": remote_resp.get("ego_speed_kmh"),
                "ego_motion": "measured" if remote_resp.get("ego_speed_kmh") is not None else "static",
            }
            calibrated = True
        else:
            self.inference_backend = "fallback_local" if self.remote_client is not None else "local_cpu"
            det = self._ensure_local_detector()
            annotated, conflicts = det.process_frame(frame, timestamp=ts)
            tracks = list(getattr(det, "latest_tracks", []) or [])
            ego_motion = str(getattr(det, "ego_motion", "static"))
            ego_kmh = getattr(det, "ego_speed_kmh", None)
            vx_vy = getattr(det, "_last_ego", None)
            ego_vx = float(vx_vy[1]) if (vx_vy and len(vx_vy) >= 3) else 0.0
            ego_vy = float(vx_vy[2]) if (vx_vy and len(vx_vy) >= 3) else 0.0
            origin = getattr(det, "world_origin", (0.0, 0.0))
            ego_hdg = math.atan2(ego_vy, ego_vx) if math.hypot(ego_vx, ego_vy) > 0.3 else (0.5 * math.pi)
            ego_state = {
                "x": float(origin[0]) if isinstance(origin, (tuple, list)) else 0.0,
                "y": float(origin[1]) if isinstance(origin, (tuple, list)) else 0.0,
                "vx": ego_vx,
                "vy": ego_vy,
                "heading": ego_hdg,
                "ego_speed_kmh": None if ego_motion == "unmeasured" else ego_kmh,
                "ego_motion": ego_motion,
            }
            calibrated = bool(
                getattr(det, "_user_homography", False)
                or getattr(det, "_scale_locked", False)
                or getattr(det, "is_calibrated", True)
            )
            if isinstance(getattr(det, "latest_guidance", None), dict) and det.latest_guidance:
                guidance_out = dict(det.latest_guidance)
                tts_events = list(getattr(det, "latest_tts_events", []) or [])

        if guidance_out is None:
            guidance_out = self.guidance_engine.evaluate(
                tracks,
                ego_state=ego_state,
                frame_width=w_img,
                frame_height=h_img,
                calibrated=calibrated,
                timestamp_s=ts,
            )
        if tts_events is None:
            tts_events = self.tts_scheduler.step(ts, guidance_out.get("directional_alerts", []))

        proc_ms = (time.perf_counter() - t0) * 1000.0
        total_ms = frame_age_ms + proc_ms
        now_t = time.perf_counter()

        with self._lock:
            self.processed_frames += 1
            self._latencies_ms.append(total_ms)
            self._proc_times.append(now_t)
            if len(self._proc_times) >= 2:
                span = self._proc_times[-1] - self._proc_times[0]
                self.processing_fps = (len(self._proc_times) - 1) / span if span > 1e-4 else (1000.0 / max(proc_ms, 1.0))
            else:
                self.processing_fps = 1000.0 / max(proc_ms, 1.0)
            self.frame_age_ms = round(frame_age_ms, 2)
            self.end_to_end_latency_ms = round(total_ms, 2)

            reasons: list[str] = []
            if frame_age_ms > self.degraded_frame_age_ms:
                reasons.append(f"frame_age_ms {frame_age_ms:.1f} > {self.degraded_frame_age_ms:.1f}")
            if self.processed_frames >= 5 and self.processing_fps < self.degraded_fps_ratio * self.fps_budget:
                reasons.append(
                    f"processing_fps {self.processing_fps:.1f} < {self.degraded_fps_ratio * self.fps_budget:.1f}"
                )
            self.degraded = bool(reasons)
            self.degraded_reason = "; ".join(reasons) if reasons else None
            self.latest_guidance = guidance_out
            self.latest_tts_events = tts_events
            self.latest_tracks = tracks
            self.latest_conflicts = conflicts

        return {
            "frame_idx": idx,
            "timestamp_s": ts,
            "annotated": annotated,
            "tracks": tracks,
            "conflicts": conflicts,
            "guidance": guidance_out,
            "directional_alerts": guidance_out.get("directional_alerts", []),
            "tts_events": tts_events,
            "tts_stats": self.tts_scheduler.stats(),
            "metrics": self.metrics(),
        }

    def process_next(self, timeout_s: float = 0.1) -> dict[str, Any] | None:
        """Pop the next frame from the bounded queue and process it, or return None on timeout."""
        try:
            idx, cap_mono, ts, frame = self._frame_q.get(timeout=timeout_s)
        except queue.Empty:
            return None
        return self.process_frame(frame, timestamp_s=ts, frame_idx=idx, captured_mono=cap_mono)

    def run_source(
        self,
        source: str | int,
        *,
        max_frames: int | None = None,
        pace_fps: float | None = None,
    ) -> dict[str, Any]:
        """Run bounded capture + processing over a video file, RTSP stream, or webcam index."""
        cap = open_dashcam_capture(source)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to open dashcam source: {source!r}")

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        eff_fps = float(pace_fps if pace_fps is not None else (src_fps if 1.0 < src_fps <= 240.0 else self.fps_budget))
        cap_done = threading.Event()
        frames_read = 0

        def _capture() -> None:
            nonlocal frames_read
            try:
                while max_frames is None or frames_read < max_frames:
                    ok, frame = cap.read()
                    if not ok or frame is None or frame.size == 0:
                        break
                    frames_read += 1
                    ts = (frames_read - 1) / max(eff_fps, 1.0)
                    self.push_frame(frame, timestamp_s=ts, frame_idx=frames_read)
                    if pace_fps is not None and pace_fps > 0:
                        time.sleep(1.0 / pace_fps)
            finally:
                cap.release()
                cap_done.set()

        t_cap = threading.Thread(target=_capture, name=f"dashcam-cap-{self.camera_id}", daemon=True)
        t_cap.start()
        results: list[dict[str, Any]] = []
        while not cap_done.is_set() or not self._frame_q.empty():
            res = self.process_next(timeout_s=0.05)
            if res is not None:
                res.pop("annotated", None)
                results.append(res)
        t_cap.join(timeout=2.0)

        return {
            "frames_read": frames_read,
            "processed_frames": self.processed_frames,
            "dropped_frames": self.dropped_frames,
            "metrics": self.metrics(),
            "tts_stats": self.tts_scheduler.stats(),
            "last_guidance": self.latest_guidance,
            "results": results,
        }

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            lats = sorted(self._latencies_ms)
            p50 = float(np.percentile(lats, 50)) if lats else 0.0
            p95 = float(np.percentile(lats, 95)) if lats else 0.0
            return {
                "camera_id": self.camera_id,
                "mode": self.mode,
                "fps_budget": self.fps_budget,
                "latency_budget_ms": self.latency_budget_ms,
                "processing_fps": round(self.processing_fps, 2),
                "p50_latency_ms": round(p50, 2),
                "p95_latency_ms": round(p95, 2),
                "end_to_end_latency_ms": self.end_to_end_latency_ms,
                "frame_age_ms": self.frame_age_ms,
                "processed_frames": self.processed_frames,
                "dropped_frames": self.dropped_frames,
                "queue_depth": self._frame_q.qsize(),
                "queue_maxsize": self.queue_maxsize,
                "degraded": self.degraded,
                "degraded_reason": self.degraded_reason,
                "inference_backend": self.inference_backend,
                "remote_rtt_ms": self.remote_rtt_ms,
                "remote_circuit_state": self.remote_circuit_state,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            m = self.metrics()
            m.update({
                "guidance": dict(self.latest_guidance),
                "directional_alerts": list(self.latest_guidance.get("directional_alerts", [])),
                "tts_events": list(self.latest_tts_events),
                "tts_stats": self.tts_scheduler.stats(),
                "tracks": list(self.latest_tracks[:15]),
                "recent_conflicts": list(self.latest_conflicts[:15]),
            })
            return m
