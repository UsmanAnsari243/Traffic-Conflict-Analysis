"""Independent Multi-Camera Stream Lifecycle, Bounded-Queue Frame Dropping, & Telemetry Manager."""
from __future__ import annotations

import base64
import inspect
import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..compute.hardware import resolve_compute_profile
from ..server.security import validate_stream_url
from ..server.stream_relay import open_capture
from ..storage.db import (
    get_camera,
    list_cameras,
    update_camera_Runtime_state,
)
from ..tracking.tracker import resolve_profile_spec
from ..trajectory.calibration import DriftMonitor, fit_homography
from ..trajectory.motion import EGO_TRACK_ID
from ..trajectory.predictor import predict_pair_interaction
from ..utils.config import default_video_setting
from .guidance import DirectionalGuidanceEngine
from .stream import LiveConflictDetector
from .tts_scheduler import TTSScheduler
from .warnings import WarningLifecycleEngine

_LOG = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]


LIVE_STATES = frozenset({"connecting", "connected", "running", "reconnecting", "degraded", "paused"})


def as_offline(camera: dict[str, Any]) -> dict[str, Any]:
    """A stored camera row with no session cannot be running (the server may have restarted)."""
    return {**camera, "status": "stopped"} if camera.get("status") in LIVE_STATES else camera


def _shown_source(source: str | int) -> str:
    """Hide the server's directory layout; stream URLs and device numbers pass through."""
    text = str(source)
    p = Path(text)
    if "://" in text or not p.is_absolute():
        return text
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return p.name


def live_source_lost(cap_src: str | int, frames_read: int, frame_count: int) -> str | None:
    """Why a failed read means the source is gone, or None for a video file that reached its end.

    frames_read counts the current pass, so a looping file is checked on every pass: a decoder can keep
    replaying what it had buffered from a file that has since been cut.
    """
    if not isinstance(cap_src, str) or cap_src.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return "The live source stopped delivering frames."
    if not frames_read:
        return "The video file can no longer be read."
    if frames_read < 0.95 * frame_count:      # container frame counts are approximate
        return "The video stopped before its end; the file may have been changed or removed."
    return None


class CameraSession:
    """Isolated processing worker for a single camera/stream with bounded stale-frame dropping."""

    def __init__(
        self,
        camera_id: str,
        *,
        source: str | int,
        name: str = "",
        source_type: str = "file",
        intersection_id: str = "",
        mode: str = "balanced",
        tracker: str | None = None,
        loop_file: bool = False,
        max_frames: int | None = None,
        allow_private_network: bool | None = None,
        detector_factory: Callable[..., Any] | None = None,
        remote_client: Any | None = None,
        tts_preset: str = "Balanced",
        tts_enabled: bool = True,
        persist: bool = True,
    ):
        self.camera_id = str(camera_id)
        self.name = str(name or camera_id)
        self.source = source
        self.source_type = source_type
        self.intersection_id = str(intersection_id or "")
        self.mode = mode
        self.tracker = tracker
        self.loop_file = bool(loop_file)
        self.max_frames = None if max_frames is None else max(1, int(max_frames))
        if allow_private_network is None:
            try:
                db_cam = get_camera(self.camera_id)
                self.allow_private_network = bool(db_cam and db_cam.get("allow_private_network"))
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("get_camera failed for %s: %s", self.camera_id, exc)
                self.allow_private_network = False
        else:
            self.allow_private_network = bool(allow_private_network)
        self._detector_factory = detector_factory
        self._remote_client = remote_client
        self._detector: Any | None = None
        self._pending_homography: np.ndarray | None = None
        self._guidance_engine = DirectionalGuidanceEngine()
        self._tts_scheduler = TTSScheduler(preset=tts_preset, enabled=tts_enabled)
        self.stopped_by_request = False
        self.ephemeral = not persist         # an ad-hoc view: never written to or listed in the camera registry
        self._removed = self.ephemeral
        self._persist_lock = threading.Lock()
        self._source_fps: float = 0.0

        self._stop_event = threading.Event()
        self._detector_ready = threading.Event()
        self._lost: str | None = None     # why the source stopped, if it did not simply end
        self._pause_event = threading.Event()
        self._frame_q: queue.Queue[tuple[Any, ...]] = queue.Queue(maxsize=2)
        self._lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._frame_seq = 0
        self._frame_cond = threading.Condition(self._lock)

        self._cap_thread: threading.Thread | None = None
        self._proc_thread: threading.Thread | None = None
        self._drift: DriftMonitor | None = None
        self._warning_engine = WarningLifecycleEngine(
            camera_id=self.camera_id,
            intersection_id=self.intersection_id,
            persist_to_db=True,
        )

        self.status: dict[str, Any] = {
            "camera_id": self.camera_id,
            "name": self.name,
            "intersection_id": self.intersection_id,
            "state": "configured",
            "source": _shown_source(source),
            "mode": mode,
            "device": "cpu",
            "capture_fps": 0.0,
            "processing_fps": 0.0,
            "frame": 0,
            "dropped_frames": 0,
            "queue_depth": 0,
            "frame_age_ms": 0.0,
            "decode_ms": 0.0,
            "detect_track_ms": 0.0,
            "risk_ms": 0.0,
            "end_to_end_latency_ms": 0.0,
            "vehicles": 0,
            "alerts": 0,
            "ego_speed_kmh": None,
            "camera_mode": "static",
            "degraded": False,
            "degraded_reason": None,
            "calibration_drift": False,
            "tracks": [],
            "active_warnings": [],
            "recent_conflicts": [],
            "directional_alerts": [],
            "guidance": {
                "highest_severity": "clear",
                "action": "none",
                "instruction": "Clear ahead",
                "recommended_speed_kmh": None,
                "zones": {},
            },
            "tts_events": [],
            "tts_stats": self._tts_scheduler.stats(),
            "inference_backend": "remote" if remote_client is not None else "local_cpu",
            "remote_rtt_ms": None,
            "remote_circuit_state": (
                str(getattr(remote_client, "circuit_state", "closed")) if remote_client is not None else "disabled"
            ),
            "error_history": deque(maxlen=10),
            "error": None,
        }

    def start(self) -> None:
        if self._proc_thread is not None and self._proc_thread.is_alive():
            return
        self._stop_event.clear()
        self._detector_ready.clear()
        self._pause_event.clear()
        self._set_state("connecting")
        self._cap_thread = threading.Thread(target=self._capture_loop, name=f"cam-cap-{self.camera_id}", daemon=True)
        self._proc_thread = threading.Thread(target=self._process_loop, name=f"cam-proc-{self.camera_id}", daemon=True)
        self._cap_thread.start()
        self._proc_thread.start()

    def is_alive(self) -> bool:
        return self._proc_thread is not None and self._proc_thread.is_alive()

    def pause(self) -> None:
        self._pause_event.set()
        self._set_state("paused")

    def resume(self) -> None:
        self._pause_event.clear()
        if not self._stop_event.is_set():
            self._set_state("running")

    def stop(self) -> None:
        self._stop_event.set()
        self._detector_ready.set()
        self._pause_event.clear()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._cap_thread is not None and self._cap_thread.is_alive():
            self._cap_thread.join(timeout=2.0)
        if self._proc_thread is not None and self._proc_thread.is_alive():
            self._proc_thread.join(timeout=2.0)
        self._set_state("stopped")

    def _set_state(self, state: str, error: str | None = None) -> None:
        with self._lock:
            if state == "running" and self.status.get("state") == "failed":
                return
            self.status["state"] = state
            if error is not None:
                self.status["error"] = error
                self.status["error_history"].append({"ts": round(time.time(), 1), "error": error})
        with self._persist_lock:
            if not self._removed:      # a slow worker must not re-create a deleted camera
                self._persist_state(state)

    def forget(self) -> None:
        """Stop writing this session to the database."""
        with self._persist_lock:
            self._removed = True

    def _persist_state(self, state: str) -> None:
        try:
            update_camera_Runtime_state(
                self.camera_id,
                status=state,
                health=self.snapshot(include_lists=False),
                fallback_fields={
                    "name": self.name,
                    "source_type": self.source_type,
                    "source_uri": str(self.source),
                    "intersection_id": self.intersection_id,
                    "profile": self.mode,
                    "allow_private_network": self.allow_private_network,
                },
            )
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("camera state persistence failed for %s: %s", self.camera_id, exc)

    def _enqueue_latest(
        self,
        idx: int,
        captured_ts: float,
        frame: np.ndarray,
        media_ts: float | None = None,
        prev_frame: np.ndarray | None = None,
        prev_dt: float | None = None,
    ) -> None:
        """Bounded queue evicting stale frames rather than delaying live warnings."""
        if self._frame_q.full():
            try:
                self._frame_q.get_nowait()
                with self._lock:
                    self.status["dropped_frames"] = int(self.status["dropped_frames"]) + 1
            except queue.Empty:
                pass
        try:
            if prev_frame is not None and prev_dt is not None:
                item: tuple[Any, ...] = (
                    idx,
                    captured_ts,
                    float(media_ts) if media_ts is not None else None,
                    frame,
                    prev_frame,
                    float(prev_dt),
                )
            elif media_ts is not None:
                item = (idx, captured_ts, float(media_ts), frame)
            else:
                item = (idx, captured_ts, frame)
            self._frame_q.put_nowait(item)
        except queue.Full:
            pass

    def _capture_loop(self) -> None:
        backoff_s = 0.5
        src_str = str(self.source)
        is_stream_url = isinstance(self.source, str) and src_str.lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))
        is_file = isinstance(self.source, str) and not is_stream_url
        frame_idx = 0
        last_t = time.perf_counter()
        first_cap_ts: float | None = None
        last_media_ts: float = 0.0
        loop_time_offset: float = 0.0
        last_raw_pos_s: float = -1.0
        pass_start = 0          # frame count when the current pass through a file began
        due = 0.0               # wall-clock time at which the next file frame is due
        prev_cap_frame: np.ndarray | None = None
        prev_cap_media_ts: float | None = None

        def under_cap() -> bool:
            return self.max_frames is None or frame_idx < self.max_frames

        while not self._stop_event.is_set() and under_cap():
            prev_cap_frame = None
            prev_cap_media_ts = None
            if is_stream_url:
                reg_set = {src_str.strip()} if self.allow_private_network else set()
                ok_url, url_err, _ = validate_stream_url(
                    src_str,
                    registered_sources=reg_set,
                    allow_registered_private=self.allow_private_network,
                    allow_private=self.allow_private_network,
                )
                if not ok_url:
                    self._set_state("failed", f"Blocked stream URL on connect/reconnect: {url_err}")
                    break

            cap = open_capture(self.source, marked=self.allow_private_network)
            if not cap.isOpened():
                cap.release()
                if is_file:
                    self._set_state("failed", f"Unable to open video source: {_shown_source(self.source)}")
                    break
                why = getattr(cap, "refused", "") or "Connection failed"
                self._set_state("reconnecting", f"{why}; retrying in {backoff_s:.1f}s")
                self._stop_event.wait(backoff_s)
                backoff_s = min(15.0, backoff_s * 2.0)
                continue

            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if np.isfinite(raw_fps) and 1.0 < raw_fps <= 240.0:
                self._source_fps = raw_fps
            self._set_state("connected")
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if is_file and self._proc_thread is not None and self._proc_thread.is_alive():
                while not self._stop_event.is_set() and not self._detector_ready.wait(timeout=0.05):
                    pass
            try:
                while not self._stop_event.is_set() and under_cap():
                    if self._pause_event.is_set():
                        self._stop_event.wait(0.1)
                        continue
                    t_dec0 = time.perf_counter()
                    ok, frame = cap.read()
                    dec_ms = (time.perf_counter() - t_dec0) * 1000.0
                    if (not ok or frame is None or frame.size == 0):
                        if is_file:
                            self._lost = live_source_lost(self.source, frame_idx - pass_start, frame_count)
                            if self._lost is None and self.loop_file:
                                step_dt = 1.0 / (self._source_fps if self._source_fps > 1.0 else float(default_video_setting("fps", 30.0)))
                                loop_time_offset = last_media_ts + step_dt
                                last_raw_pos_s = -1.0
                                pass_start = frame_idx
                                prev_cap_frame = None
                                prev_cap_media_ts = None
                                if cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                                    continue
                                self._lost = "This video cannot be rewound, so it cannot loop."
                            break
                        self._set_state("reconnecting", "Stream frame read failed; reconnecting")
                        break

                    backoff_s = 0.5
                    frame_idx += 1
                    now = time.perf_counter()
                    cap_mono = time.monotonic()
                    if first_cap_ts is None:
                        first_cap_ts = cap_mono
                    dt = max(1e-3, now - last_t)
                    last_t = now

                    step_dt = 1.0 / (self._source_fps if self._source_fps > 1.0 else max(1.0 / dt, 15.0))
                    raw_pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    raw_pos_s = raw_pos_msec / 1000.0 if (np.isfinite(raw_pos_msec) and raw_pos_msec > 0.0) else -1.0
                    if is_file:
                        if raw_pos_s >= 0.0:
                            if last_raw_pos_s >= 0.0 and raw_pos_s + 1e-4 < last_raw_pos_s:
                                loop_time_offset = last_media_ts + step_dt
                            cand_ts = loop_time_offset + raw_pos_s
                            last_raw_pos_s = raw_pos_s
                        elif self._source_fps > 1.0:
                            cand_ts = (frame_idx - 1) / self._source_fps
                        else:
                            cand_ts = cap_mono - first_cap_ts
                    else:
                        cand_ts = cap_mono - first_cap_ts

                    if frame_idx > 1 and cand_ts <= last_media_ts:
                        media_ts = last_media_ts + step_dt
                    else:
                        media_ts = max(0.0, cand_ts)
                    if is_file:
                        # decoding is far faster than playback; unpaced, the 2-frame queue drops most frames
                        due += media_ts - last_media_ts
                        wait_s = due - time.perf_counter()
                        if wait_s > 0:
                            self._stop_event.wait(wait_s)
                        elif wait_s < -1.0:          # first frame, or after a pause or stall
                            due = time.perf_counter()
                    last_media_ts = media_ts

                    pair_prev_frame: np.ndarray | None = None
                    pair_prev_dt: float | None = None
                    if prev_cap_frame is not None and prev_cap_media_ts is not None:
                        cand_pair_dt = float(media_ts - prev_cap_media_ts)
                        if 1e-4 < cand_pair_dt <= 0.5:
                            pair_prev_frame = prev_cap_frame
                            pair_prev_dt = cand_pair_dt

                    with self._lock:
                        self.status["capture_fps"] = round(self._source_fps if (is_file and self._source_fps > 1.0) else (1.0 / dt), 1)
                        self.status["decode_ms"] = round(dec_ms, 2)
                    self._enqueue_latest(
                        frame_idx,
                        cap_mono,
                        frame,
                        media_ts=media_ts,
                        prev_frame=pair_prev_frame,
                        prev_dt=pair_prev_dt,
                    )
                    prev_cap_frame = frame
                    prev_cap_media_ts = media_ts
            finally:
                cap.release()

            if is_file:
                break
            if not self._stop_event.is_set():
                self._stop_event.wait(backoff_s)
                backoff_s = min(15.0, backoff_s * 2.0)

        if not self._stop_event.is_set():
            self._stop_event.set()
            with self._frame_cond:
                self._frame_cond.notify_all()

    def _calibration(self) -> dict[str, np.ndarray]:
        """The camera's stored road calibration as a detector argument; {} leaves the geometry assumed."""
        stored = (get_camera(self.camera_id) or {}).get("calibration") or {}
        with self._lock:
            self.status["calibration"] = "assumed"
        if not stored:
            return {}
        try:
            H = fit_homography(stored["pixel_pts"], stored["world_pts"])
        except (KeyError, TypeError, ValueError, cv2.error) as exc:
            with self._lock:
                self.status["degraded"] = True
                self.status["degraded_reason"] = f"The stored calibration could not be used ({exc}); road geometry is assumed."
            return {}
        with self._lock:
            self.status["calibration"] = "stored"
        return {"homography": H}

    def _init_detector(self) -> Any:
        compute = resolve_compute_profile(self.mode)
        spec = resolve_profile_spec(compute["mode_map"])
        if compute["degraded"]:
            with self._lock:
                self.status["degraded"] = True
                self.status["degraded_reason"] = "; ".join(compute["degraded_reasons"])
        if self._detector_factory is not None:
            return self._detector_factory(weights=spec["weights"], mode=spec["profile"], tracker=self.tracker or spec["tracker"],
                                          imgsz=compute["imgsz"], **self._calibration())
        detector = LiveConflictDetector(
            **self._calibration(),
            weights=spec["weights"],
            model_path="active",
            conf=spec["conf"],
            fps_default=float(compute["target_fps"]),
            tracker=self.tracker or spec["tracker"],
            imgsz=compute["imgsz"],
            mode=spec["profile"],
            multiscale=bool(compute["multiscale"]),
            guidance_engine=self._guidance_engine,
            tts_scheduler=self._tts_scheduler,
            enable_guidance=False,
        )
        sha = getattr(detector.ml_scorer, "sha256", None)
        with self._lock:
            self.status["risk_model"] = sha if isinstance(sha, str) else None
        return detector

    def _process_loop(self) -> None:
        try:
            self._process_frames()
        except Exception as exc:  # noqa: BLE001
            self._set_state("failed", f"Processing stopped: {type(exc).__name__}: {exc}")
        finally:
            self._stop_event.set()
            self._warning_engine.close(reason="stream_stopped")
            with self._frame_cond:
                self.status["active_warnings"] = []
                self.status["alerts"] = 0
                self._frame_cond.notify_all()

    def _process_frames(self) -> None:
        compute = resolve_compute_profile(self.mode)
        detector: Any | None = None
        if self._remote_client is None:
            try:
                detector = self._init_detector()
                with self._lock:
                    self._detector = detector
            except Exception as exc:  # noqa: BLE001
                self._set_state("failed", f"Detector initialization failed: {exc}")
                self._stop_event.set()
                return
            finally:
                self._detector_ready.set()
        else:
            self._detector_ready.set()

        try:
            self._process_frame_loop(compute, detector)
        finally:
            with self._lock:
                self._detector = None

    def _process_frame_loop(self, compute: dict[str, Any], detector: Any | None) -> None:

        if not self._stop_event.is_set():
            self._set_state("running")
        stride = max(1, int(compute.get("frame_stride", 1)))
        fps_est = float(
            self._source_fps
            if self._source_fps > 1.0
            else (getattr(detector, "current_fps", None) or float(default_video_setting("fps", 30.0)))
        )
        prev_proc_ts: float | None = None
        next_drift_frame = 150

        def _check_prev_pair(det_obj: Any) -> bool:
            if det_obj is None:
                return False
            pf = getattr(det_obj, "process_frame", None)
            pf_target = getattr(pf, "side_effect", None) if callable(getattr(pf, "side_effect", None)) else pf
            try:
                pf_params = inspect.signature(pf_target).parameters
                return (
                    ("prev_frame" in pf_params and "prev_dt" in pf_params)
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in pf_params.values())
                )
            except (TypeError, ValueError):
                return False

        accepts_prev_pair = _check_prev_pair(detector)

        while not self._stop_event.is_set() or not self._frame_q.empty():
            try:
                q_item = self._frame_q.get(timeout=0.25)
            except queue.Empty:
                continue

            prev_frame: np.ndarray | None = None
            prev_dt: float | None = None
            if len(q_item) >= 6:
                f_idx, cap_ts, media_ts, frame, prev_frame, prev_dt = q_item[:6]
            elif len(q_item) == 5:
                f_idx, cap_ts, media_ts, frame, prev_frame = q_item
            elif len(q_item) == 4:
                f_idx, cap_ts, media_ts, frame = q_item
            else:
                f_idx, cap_ts, frame = q_item
                media_ts = None

            if f_idx % stride != 0:
                continue
            if self._drift is None:
                self._drift = DriftMonitor(frame)
                next_drift_frame = ((f_idx // 150) + 1) * 150

            t0 = time.perf_counter()
            frame_age_ms = max(0.0, (time.monotonic() - cap_ts) * 1000.0)
            if self._source_fps > 1.0:
                fps_est = self._source_fps
            if media_ts is not None and np.isfinite(media_ts):
                ts = float(media_ts)
            else:
                ts = f_idx / max(fps_est, 1.0)
            if prev_proc_ts is not None:
                if ts <= prev_proc_ts:
                    ts = prev_proc_ts + (stride / max(fps_est, 1.0))
                dt_media = ts - prev_proc_ts
                if 1e-3 < dt_media < 1.0:
                    inst_fps = stride / dt_media
                    if 1.0 < inst_fps <= 240.0:
                        fps_est = self._source_fps if self._source_fps > 1.0 else (0.85 * fps_est + 0.15 * inst_fps)
            prev_proc_ts = ts

            rc = self._remote_client
            remote_resp: dict[str, Any] | None = None
            remote_rtt_ms: float | None = None
            remote_circuit_state = "disabled"
            if rc is not None:
                avail_fn = getattr(rc, "is_available", None)
                rc_ok = avail_fn() if callable(avail_fn) else (getattr(rc, "circuit_state", "closed") != "open")
                if rc_ok:
                    try:
                        cand = rc.infer_frame(
                            frame,
                            camera_id=self.camera_id,
                            frame_idx=f_idx,
                            timestamp_s=ts,
                            mode=self.mode,
                            imgsz=int(compute.get("imgsz", 640)),
                        )
                        if isinstance(cand, dict) and not cand.get("fallback"):
                            remote_resp = cand
                    except Exception as exc:  # noqa: BLE001
                        _LOG.debug("Remote inference failed for %s, falling back to local: %s", self.camera_id, exc)
                remote_rtt_ms = getattr(rc, "last_rtt_ms", None)
                remote_circuit_state = str(getattr(rc, "circuit_state", "open"))

            annotated = frame
            conflicts: list[dict[str, Any]] = []
            remote_jpg_bytes: bytes | None = None
            guidance_out: dict[str, Any] | None = None
            tts_events: list[dict[str, Any]] | None = None

            if remote_resp is not None:
                dev_name = str(remote_resp.get("device", "remote"))
                inference_backend = "remote_gpu" if "cuda" in dev_name.lower() else "remote"
                tracks_list = [t for t in (remote_resp.get("tracks") or []) if isinstance(t, dict)]
                conflicts = [c for c in (remote_resp.get("conflicts") or []) if isinstance(c, dict)]
                ego_motion = "measured" if remote_resp.get("ego_speed_kmh") is not None else "static"
                raw_ego_spd = remote_resp.get("ego_speed_kmh")
                cam_mode = str(remote_resp.get("camera_mode", "static"))
                ego_origin_ok = True
                ego_x, ego_y = 0.0, 0.0
                ego_state_ok = ego_motion != "unmeasured"
                b64_jpg = remote_resp.get("annotated_jpeg_b64")
                if isinstance(b64_jpg, str) and b64_jpg:
                    try:
                        remote_jpg_bytes = base64.b64decode(b64_jpg, validate=True)
                    except Exception:  # noqa: BLE001
                        remote_jpg_bytes = None
                if isinstance(remote_resp.get("guidance"), dict) and remote_resp["guidance"]:
                    guidance_out = dict(remote_resp["guidance"])
                    if "directional_alerts" not in guidance_out:
                        guidance_out["directional_alerts"] = list(remote_resp.get("directional_alerts") or [])
                ml_error = None
                calibrated = True
                ego_vx, ego_vy = 0.0, (float(raw_ego_spd) / 3.6 if raw_ego_spd is not None else 0.0)
            else:
                if detector is None:
                    try:
                        detector = self._init_detector()
                        with self._lock:
                            self._detector = detector
                        accepts_prev_pair = _check_prev_pair(detector)
                    except Exception as exc:  # noqa: BLE001
                        self._set_state("failed", f"Local fallback detector failed: {exc}")
                        break
                inference_backend = "fallback_local" if rc is not None else "local_cpu"
                try:
                    if hasattr(detector, "fps"):
                        detector.fps = fps_est
                except Exception as exc:  # noqa: BLE001
                    _LOG.debug("updating detector.fps failed: %s", exc)
                with self._lock:
                    pending_h = self._pending_homography
                if pending_h is not None:
                    detector.homography = pending_h
                    detector._user_homography = True
                try:
                    if accepts_prev_pair and prev_frame is not None and prev_dt is not None:
                        annotated, conflicts = detector.process_frame(
                            frame, timestamp=ts, prev_frame=prev_frame, prev_dt=prev_dt,
                        )
                    else:
                        annotated, conflicts = detector.process_frame(frame, timestamp=ts)
                except Exception as exc:  # noqa: BLE001
                    if self.status["error"] != f"Frame error: {exc}":      # not once per frame
                        self._set_state("degraded", f"Frame error: {exc}")
                    continue

                cam_mode = str(getattr(detector, "camera_mode", "static"))
                if cam_mode == "moving":
                    if self._drift is not None:
                        self._drift.flag = False
                        self._drift._hits = 0
                    with self._lock:
                        self.status["calibration_drift"] = False
                    if f_idx >= next_drift_frame:
                        next_drift_frame = ((f_idx // 150) + 1) * 150
                elif f_idx >= next_drift_frame and self._drift is not None:
                    raw_boxes = getattr(detector, "latest_boxes", None)
                    if raw_boxes is None:
                        raw_tracks = getattr(detector, "latest_tracks", [])
                        if isinstance(raw_tracks, list):
                            raw_boxes = [
                                t for t in raw_tracks
                                if isinstance(t, dict) and (all(k in t for k in ("x1", "y1", "x2", "y2")) or "box" in t)
                            ]
                    try:
                        chk_params = inspect.signature(self._drift.check).parameters
                        accepts_drift_kw = (
                            ("boxes" in chk_params and "camera_mode" in chk_params)
                            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in chk_params.values())
                        )
                    except (TypeError, ValueError):
                        accepts_drift_kw = False
                    if accepts_drift_kw:
                        drifted = self._drift.check(frame, boxes=raw_boxes, camera_mode=cam_mode)
                    else:
                        drifted = self._drift.check(frame)
                    next_drift_frame = ((f_idx // 150) + 1) * 150
                    with self._lock:
                        self.status["calibration_drift"] = drifted

                ml_error = getattr(detector, "ml_error", None)
                tracks_list = getattr(detector, "latest_tracks", [])
                ego_motion = str(getattr(detector, "ego_motion", ""))
                raw_ego_spd = getattr(detector, "ego_speed_kmh", None)
                calibrated = bool(
                    getattr(detector, "_user_homography", False)
                    or getattr(detector, "_scale_locked", False)
                    or (self.status.get("calibration") == "stored")
                )
                vx_vy_last = getattr(detector, "_last_ego", None)
                ego_vx = float(vx_vy_last[1]) if (vx_vy_last and len(vx_vy_last) >= 3) else 0.0
                ego_vy = float(vx_vy_last[2]) if (vx_vy_last and len(vx_vy_last) >= 3) else 0.0
                if isinstance(getattr(detector, "latest_guidance", None), dict) and detector.latest_guidance:
                    guidance_out = dict(detector.latest_guidance)
                    if "directional_alerts" not in guidance_out:
                        guidance_out["directional_alerts"] = list(getattr(detector, "latest_directional_alerts", []) or [])
                    if getattr(detector, "tts_scheduler", None) is self._tts_scheduler and getattr(detector, "enable_guidance", False):
                        tts_events = list(getattr(detector, "latest_tts_events", []) or [])

            if ml_error:
                with self._lock:
                    self.status["degraded"], self.status["degraded_reason"] = True, ml_error

            t_det = time.perf_counter()
            # Enrich interactions with short-horizon trajectory prediction + lifecycle state
            enriched: list[dict[str, Any]] = []
            track_map = {int(t["id"]): t for t in tracks_list if isinstance(t, dict) and "id" in t}
            ego_spd_mps = (
                float(raw_ego_spd) / 3.6
                if raw_ego_spd is not None and np.isfinite(float(raw_ego_spd))
                else 0.0
            )
            if remote_resp is None:
                _missing = object()
                origin_raw = getattr(detector, "world_origin", _missing)
                ego_origin_ok = False
                ego_x, ego_y = 0.0, 0.0
                if origin_raw is _missing:
                    if (
                        ego_motion != "unmeasured"
                        and cam_mode == "moving"
                        and raw_ego_spd is not None
                        and np.isfinite(float(raw_ego_spd))
                    ):
                        ego_x, ego_y = 0.0, 0.0
                        ego_origin_ok = True
                elif isinstance(origin_raw, (tuple, list)) and len(origin_raw) >= 2:
                    try:
                        if origin_raw[0] is not None and origin_raw[1] is not None:
                            cx_o, cy_o = float(origin_raw[0]), float(origin_raw[1])
                            if np.isfinite(cx_o) and np.isfinite(cy_o):
                                ego_x, ego_y = cx_o, cy_o
                                ego_origin_ok = True
                    except (TypeError, ValueError):
                        ego_origin_ok = False
                ego_state_ok = ego_origin_ok and ego_motion != "unmeasured"

            for c in conflicts:
                id_a, id_b = int(c["id_a"]), int(c["id_b"])
                ta = track_map.get(id_a, {})
                tb = track_map.get(id_b, {})
                if ego_state_ok and id_a in (EGO_TRACK_ID, -1) and "x" not in ta:
                    ta = {"cls": "ego_vehicle", "x": ego_x, "y": ego_y, "vx": 0.0, "vy": ego_spd_mps, "speed": ego_spd_mps}
                if ego_state_ok and id_b in (EGO_TRACK_ID, -1) and "x" not in tb:
                    tb = {"cls": "ego_vehicle", "x": ego_x, "y": ego_y, "vx": 0.0, "vy": ego_spd_mps, "speed": ego_spd_mps}
                pred = None
                if "x" in ta and "y" in ta and "x" in tb and "y" in tb:
                    pred = predict_pair_interaction(ta, tb, horizon_s=2.0)
                enriched.append({
                    **c,
                    "confidence": float(c["confidence"]) if c.get("confidence") is not None else None,
                    "uncertainty_m": float(c["uncertainty_m"]) if c.get("uncertainty_m") is not None else None,
                    "cls_a": ta.get("cls", "ego_vehicle" if id_a in (EGO_TRACK_ID, -1) else "car"),
                    "cls_b": tb.get("cls", "ego_vehicle" if id_b in (EGO_TRACK_ID, -1) else "car"),
                    "prediction": pred,
                })

            warn_res = self._warning_engine.step(
                ts, enriched, frame_idx=f_idx, visible_ids={*track_map, EGO_TRACK_ID, -1}
            )
            if guidance_out is None:
                dict_tracks = [t for t in tracks_list if isinstance(t, dict)]
                h_frm, w_frm = frame.shape[:2]
                ego_hdg = math.atan2(ego_vy, ego_vx) if math.hypot(ego_vx, ego_vy) > 0.3 else (0.5 * math.pi)
                guidance_out = self._guidance_engine.evaluate(
                    dict_tracks,
                    ego_state={
                        "x": ego_x,
                        "y": ego_y,
                        "vx": ego_vx,
                        "vy": ego_vy,
                        "heading": ego_hdg,
                        "ego_speed_kmh": None if ego_motion == "unmeasured" else raw_ego_spd,
                        "ego_motion": ego_motion or "static",
                    },
                    frame_width=w_frm,
                    frame_height=h_frm,
                    calibrated=calibrated,
                    timestamp_s=ts,
                )
            if tts_events is None:
                tts_events = self._tts_scheduler.step(ts, guidance_out.get("directional_alerts", []))
            tts_stats = self._tts_scheduler.stats()
            t_risk = time.perf_counter()

            if remote_jpg_bytes is not None:
                ok_enc, jpg_bytes = True, remote_jpg_bytes
            else:
                ok_enc, jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                jpg_bytes = jpg.tobytes() if ok_enc else b""
            proc_ms = (t_det - t0) * 1000.0
            risk_ms = (t_risk - t_det) * 1000.0
            total_ms = frame_age_ms + proc_ms + risk_ms
            proc_fps = 1000.0 / max(proc_ms + risk_ms, 1.0)

            with self._lock:
                if ok_enc and jpg_bytes:
                    self._latest_jpeg = jpg_bytes
                    self._frame_seq += 1
                    self._frame_cond.notify_all()
                recent_new = [
                    {
                        "frame": f_idx,
                        "id_a": int(c["id_a"]),
                        "id_b": int(c["id_b"]),
                        "risk": round(float(c["risk"]), 1),
                        "level": str(c["level"]),
                        "ttc": round(float(c["ttc"]), 2) if np.isfinite(float(c.get("ttc", float("inf")))) else None,
                        "distance": round(float(c.get("distance", 0.0)), 2),
                        "delta_v_kmh": round(float(c.get("delta_v_kmh", 0.0)), 1),
                        "vru_involved": bool(c.get("vru_involved", False)),
                    }
                    for c in conflicts[:10]
                ]
                prev_recent = self.status.get("recent_conflicts", [])
                next_state = self.status["state"]
                if next_state != "failed":
                    next_state = "degraded" if (compute["degraded"] or frame_age_ms > 500.0) else "running"
                self.status.update({
                    "state": next_state,
                    "processing_fps": round(proc_fps, 1),
                    "frame": f_idx,
                    "queue_depth": int(self._frame_q.qsize()),
                    "frame_age_ms": round(frame_age_ms, 1),
                    "detect_track_ms": round(proc_ms, 1),
                    "risk_ms": round(risk_ms, 1),
                    "end_to_end_latency_ms": round(total_ms, 1),
                    "vehicles": len(tracks_list),
                    "alerts": len(warn_res["active_warnings"]),
                    "ego_speed_kmh": (None if ego_motion == "unmeasured" else raw_ego_spd),
                    "ego_motion": str(ego_motion or "static"),
                    "camera_mode": str(cam_mode),
                    "tracks": tracks_list[:15],
                    "active_warnings": warn_res["active_warnings"],
                    "recent_conflicts": (recent_new + prev_recent)[:15] if recent_new else prev_recent,
                    "directional_alerts": list(guidance_out.get("directional_alerts", []))[:20],
                    "guidance": {k: v for k, v in guidance_out.items() if k != "directional_alerts"},
                    "tts_events": list(tts_events)[:10],
                    "tts_stats": tts_stats,
                    "inference_backend": inference_backend,
                    "remote_rtt_ms": round(float(remote_rtt_ms), 2) if remote_rtt_ms is not None else None,
                    "remote_circuit_state": remote_circuit_state,
                })

        # reported here, after the queued frames, so their status updates cannot hide the failure
        if self._lost:
            self._set_state("failed", self._lost)
        elif self.status["state"] not in ("failed", "stopped"):
            self._set_state("stopped")

    def wait_next_jpeg(self, last_seq: int, timeout_s: float = 2.0) -> tuple[int, bytes | None]:
        with self._frame_cond:
            # also wait while there is no frame yet: returning at once makes the viewer spin and starves processing
            # a finished capture still has queued frames to process, so wait while processing is alive
            if (self._frame_seq == last_seq or self._latest_jpeg is None) and (not self._stop_event.is_set() or self.is_alive()):
                self._frame_cond.wait(timeout=timeout_s)
            return self._frame_seq, self._latest_jpeg

    def set_remote_client(self, remote_client: Any | None) -> None:
        with self._lock:
            self._remote_client = remote_client
            self.status["remote_circuit_state"] = (
                str(getattr(remote_client, "circuit_state", "closed")) if remote_client is not None else "disabled"
            )

    def set_homography(self, homography: Any) -> None:
        with self._lock:
            self.status["calibration"] = "stored"
            self._pending_homography = homography
            if self._detector is not None and homography is not None:
                self._detector.homography = homography
                self._detector._user_homography = True

    def configure_tts(
        self,
        *,
        enabled: bool | None = None,
        preset: str | None = None,
        cooldown_override_s: float | None = None,
    ) -> dict[str, Any]:
        if enabled is not None:
            self._tts_scheduler.set_enabled(enabled)
        if preset is not None or cooldown_override_s is not None:
            self._tts_scheduler.set_preset(
                preset or self._tts_scheduler.preset,
                cooldown_override_s=cooldown_override_s,
            )
        with self._lock:
            det = self._detector
        det_tts = getattr(det, "tts_scheduler", None) if det is not None else None
        if det_tts is not None and det_tts is not self._tts_scheduler:
            if enabled is not None and hasattr(det_tts, "set_enabled"):
                det_tts.set_enabled(enabled)
            if (preset is not None or cooldown_override_s is not None) and hasattr(det_tts, "set_preset"):
                det_tts.set_preset(
                    preset or getattr(det_tts, "preset", self._tts_scheduler.preset),
                    cooldown_override_s=cooldown_override_s,
                )
        stats = self._tts_scheduler.stats()
        with self._lock:
            self.status["tts_stats"] = stats
        return stats

    def acknowledge_warning(self, warning_id: str, new_state: str = "acknowledged") -> dict[str, Any] | None:
        return self._warning_engine.acknowledge(warning_id, new_state=new_state)

    def snapshot(self, include_lists: bool = True) -> dict[str, Any]:
        with self._lock:
            out = {k: v for k, v in self.status.items() if k != "error_history"}
            out["error_history"] = list(self.status["error_history"])
            out["queue_depth"] = int(self._frame_q.qsize())
            if not include_lists:
                out.pop("tracks", None)
                out.pop("active_warnings", None)
                out.pop("recent_conflicts", None)
                out.pop("directional_alerts", None)
                out.pop("tts_events", None)
            return out


class CameraLimitError(RuntimeError):
    """Starting another camera would exceed the compute profile's worker limit."""


class CameraManager:
    """Registry and lifecycle orchestrator for multiple isolated simultaneous cameras."""

    def __init__(self):
        self._lock = threading.Lock()
        self._sessions: dict[str, CameraSession] = {}
        self._start_locks: dict[str, threading.RLock] = {}
        self._admission = threading.Lock()     # the limit check and registration are one step

    def _start_lock(self, camera_id: str) -> threading.RLock:
        with self._lock:
            return self._start_locks.setdefault(camera_id, threading.RLock())

    def get_or_start(self, camera_id: str, **kwargs: Any) -> CameraSession:
        """Return the camera's session, starting one only if it has none or it ended by itself."""
        with self._start_lock(camera_id):
            sess = self.get_session(camera_id)
            if sess is not None and (sess.is_alive() or sess.stopped_by_request):
                return sess
            return self.start_camera(camera_id, **kwargs)

    def start_camera(
        self,
        camera_id: str,
        *,
        source: str | int,
        name: str = "",
        source_type: str = "file",
        intersection_id: str = "",
        mode: str = "balanced",
        tracker: str | None = None,
        loop_file: bool = False,
        max_frames: int | None = None,
        allow_private_network: bool | None = None,
        detector_factory: Callable[..., Any] | None = None,
        remote_client: Any | None = None,
        tts_preset: str = "Balanced",
        tts_enabled: bool = True,
        persist: bool = True,
    ) -> CameraSession:
        with self._start_lock(camera_id), self._admission:
            limit = int(resolve_compute_profile(mode).get("max_workers", 2))
            with self._lock:
                others = sum(1 for cid, other in self._sessions.items() if cid != camera_id and other.is_alive())
                old = self._sessions.get(camera_id)
            if others >= limit:
                raise CameraLimitError(f"The {mode} profile runs at most {limit} cameras at once; stop one first.")
            if old is not None:
                old.stop()                      # joins threads, so never under the manager lock
            sess = CameraSession(
                camera_id,
                source=source,
                name=name,
                source_type=source_type,
                intersection_id=intersection_id,
                mode=mode,
                tracker=tracker,
                loop_file=loop_file,
                max_frames=max_frames,
                allow_private_network=allow_private_network,
                detector_factory=detector_factory,
                remote_client=remote_client,
                tts_preset=tts_preset,
                tts_enabled=tts_enabled,
                persist=persist,
            )
            with self._lock:
                self._sessions[camera_id] = sess
            sess.start()
            return sess

    def stop_camera(self, camera_id: str) -> bool:
        with self._lock:
            sess = self._sessions.get(camera_id)
        if sess is None:
            return False
        sess.stopped_by_request = True
        sess.stop()
        return True

    def remove_camera(self, camera_id: str) -> None:
        """Stop and forget a session, so a deleted camera does not linger in listings."""
        with self._start_lock(camera_id):
            sess = self.get_session(camera_id)
            if sess is not None:
                sess.forget()
            self.stop_camera(camera_id)
            with self._lock:
                self._sessions.pop(camera_id, None)

    def stop_all(self) -> None:
        with self._lock:
            items = list(self._sessions.values())
        for sess in items:
            sess.stop()

    def get_session(self, camera_id: str) -> CameraSession | None:
        with self._lock:
            return self._sessions.get(camera_id)

    def list_statuses(self) -> list[dict[str, Any]]:
        db_cams = {c["id"]: as_offline(c) for c in list_cameras()}
        with self._lock:
            for cid, sess in self._sessions.items():
                if sess.ephemeral:
                    continue
                snap = sess.snapshot()
                if cid in db_cams:
                    db_cams[cid].update(snap)
                else:
                    db_cams[cid] = snap
        return list(db_cams.values())


GLOBAL_CAMERA_MANAGER = CameraManager()
