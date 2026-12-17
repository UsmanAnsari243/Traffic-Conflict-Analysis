"""Real-time SOTA streaming conflict detection for live webcam, RTSP, or video files.

Runs single-pass or multi-scale Horizon-ROI YOLO detection + BoT-SORT/ByteTrack tracking,
live optical-flow camera odometry, confidence-weighted category voting, metric auto-scaling,
2D surrogate safety risk scoring, and renders a live HUD with per-object category, speed & distance.
"""
from __future__ import annotations

import collections
import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

from ..detection.preprocess import is_ego_mount_box
from ..metrics.pairs import UNMEASURABLE_PAIR_STATES, build_pairs
from ..models.trust import UntrustedModel, verify_weights
from ..risk.evt import enrich_safety_indicators
from ..risk.features import add_features
from ..risk.scorer import (
    MLScorer,
    kinematic_adjust,
    risk_tier,
    rule_score,
    tier_thresholds,
)
from ..tracking.tracker import (
    VEHICLE_CLASSES,
    VRU_CLASSES,
    MultiScaleTrafficDetector,
    configured_traffic_classes,
    deduplicate_overlapping_tracks,
    fuse_rider_tracks,
    get_device_spec,
    normalize_class_name,
    require_local_weights,
    resolve_model_class_ids,
    resolve_profile_spec,
    resolve_weights,
)
from ..trajectory.calibration import (
    default_homography,
    derotate_points,
    estimate_frame_roll,
    homography_horizon_y,
)
from ..trajectory.motion import (
    EGO_TRACK_ID,
    MAX_SPEED_MPS,
    SCALE_LIMITS,
    VEHICLE_WIDTH_M,
    _grid_road_features,
    is_ego_box,
)
from ..utils.config import default_path, default_video_setting, get
from .guidance import DirectionalGuidanceEngine
from .tts_scheduler import TTSScheduler

_LOG = logging.getLogger(__name__)

# BGR color palette
COLORS = {
    "not_evaluated": (170, 170, 170),  # Grey: nothing to compare against
    "safe": (80, 200, 100),       # Green
    "low": (0, 220, 255),         # Yellow/Amber
    "medium": (0, 150, 255),      # Orange
    "high": (50, 50, 240),        # Crimson Red
}


VELOCITY_WINDOW_S = 0.45    # history used for a road user's velocity
EGO_HOLD_S = 1.0            # how long the last measured camera velocity is reused when a frame gives none


def velocity_window(history, now: float) -> list:
    """Samples of the last VELOCITY_WINDOW_S, and never fewer than 4 when that many exist."""
    samples = list(history)
    recent = [p for p in samples if now - p["t"] <= VELOCITY_WINDOW_S + 1e-6]
    return recent if len(recent) >= 4 else samples[-4:]


class LiveConflictDetector:
    """Stream processor that ingests frames sequentially and outputs live risk analytics."""

    def __init__(
        self,
        weights: str | None = None,
        homography: np.ndarray | None = None,
        model_path: str | None = "active",
        conf: float | None = None,
        history_len: int = 30,
        fps_default: float | None = None,
        tracker: str | None = None,
        imgsz: int | None = None,
        prefer_exported: bool | None = None,
        mode: str | None = None,
        multiscale: bool | None = None,
        auto_scale: bool = True,
        guidance_engine: DirectionalGuidanceEngine | None = None,
        tts_scheduler: TTSScheduler | None = None,
        enable_guidance: bool = True,
    ):
        spec = resolve_profile_spec(mode) if mode is not None else None
        self.mode = spec["profile"] if spec else "custom"
        self.conf = float(conf if conf is not None else (spec["conf"] if spec else 0.20))
        self.history_len = history_len
        resolved_fps = float(fps_default if fps_default is not None else default_video_setting("fps", 30.0))
        self.fps = resolved_fps
        self.homography = homography
        self._user_homography = homography is not None
        self.auto_scale = bool(auto_scale) and (homography is None)
        self._metric_scale = 1.0
        self._scale_samples: list[tuple[int, str, float]] = []
        self._scale_locked = False
        self.imgsz = int(imgsz if imgsz is not None else (spec["imgsz"] if spec else 640))
        self.multiscale = bool(multiscale if multiscale is not None else (spec["multiscale"] if spec else False))
        self._filter_ego_mount = bool(get("detection", "filter_ego_mount", default=True))

        if tracker is None:
            if spec is not None:
                self.tracker = spec["tracker"]
            else:
                trk = str(get("tracking", "tracker", default="botsort"))
                self.tracker = trk if trk.endswith(".yaml") else f"{trk}.yaml"
        else:
            self.tracker = tracker if str(tracker).endswith(".yaml") else f"{tracker}.yaml"

        if weights is not None:
            resolved_weights = resolve_weights(weights, prefer_exported=prefer_exported, prefer_finetuned=False)
        elif spec is not None:
            resolved_weights = resolve_weights(spec["weights"], prefer_exported=prefer_exported, prefer_finetuned=False)
        else:
            det_dir = default_path("models_detector", "models/detector")
            resolved_weights = resolve_weights(
                str(det_dir / "yolo26n.pt") if det_dir is not None else "models/detector/yolo26n.pt",
                prefer_exported=prefer_exported,
            )

        self.device_spec = get_device_spec(resolved_weights)

        if YOLO is None:
            raise ImportError("ultralytics is required for LiveConflictDetector. Install with: pip install ultralytics")
        try:
            require_local_weights(resolved_weights)
            verify_weights(resolved_weights)
            self.detector = YOLO(resolved_weights)
        except UntrustedModel:
            raise                                   # never swap in another detector for a tampered one
        except Exception:  # noqa: BLE001
            fallback_w = resolve_weights("yolo26n.pt", prefer_exported=prefer_exported, prefer_finetuned=False)
            require_local_weights(fallback_w)
            self.device_spec = get_device_spec(fallback_w)
            verify_weights(fallback_w)
            self.detector = YOLO(fallback_w)

        self._target_cls_ids, self._id_to_name = resolve_model_class_ids(self.detector)
        self._ms_detector: MultiScaleTrafficDetector | None = None
        if self.multiscale:
            try:
                self._ms_detector = MultiScaleTrafficDetector(
                    self.detector,
                    tracker_cfg=self.tracker,
                    conf=self.conf,
                    imgsz=self.imgsz,
                    multiscale=True,
                    device_spec=self.device_spec,
                    filter_ego_mount=False,
                )
            except Exception:  # noqa: BLE001
                self._ms_detector = None
                self.multiscale = False

        # Load ML Scorer if present
        self.ml_scorer = None
        self.ml_error: str | None = None
        if model_path and (model_path == "active" or Path(model_path).exists()):
            try:
                self.ml_scorer = MLScorer.load(model_path)
            except Exception as exc:  # noqa: BLE001
                self._note_ml_failure(exc)

        # Per-track rolling kinematic & category voting state
        self.tracks_history: dict[int, collections.deque] = collections.defaultdict(
            lambda: collections.deque(maxlen=self.history_len)
        )
        self._cls_votes: dict[int, dict[str, float]] = collections.defaultdict(dict)
        self._recent_frames: collections.deque[list[dict[str, Any]]] = collections.deque(maxlen=5)
        self._ego_masks: collections.deque[tuple[int, int, int, int]] = collections.deque(maxlen=32)
        self._confirmed_ego_ids: set[int] = set()

        # Rolling live optical-flow camera odometry state
        self._prev_gray_small: np.ndarray | None = None
        self._prev_odo_ts: float | None = None
        self._pose_a = 0.0
        self._pose_tx = 0.0
        self._pose_ty = 0.0
        self.ego_speed_kmh: float | None = None
        self.ego_motion = "static"
        self._last_ego: tuple[float, float, float] | None = None
        self.world_origin = (0.0, 0.0)
        self.camera_mode = "static"
        self.latest_tracks: list[dict[str, Any]] = []
        self.latest_boxes: list[tuple[float, float, float, float]] = []
        self.enable_guidance = bool(enable_guidance)
        self.guidance_engine = guidance_engine or DirectionalGuidanceEngine()
        self.tts_scheduler = tts_scheduler or TTSScheduler()
        self.latest_guidance: dict[str, Any] = {}
        self.latest_directional_alerts: list[dict[str, Any]] = []
        self.latest_tts_events: list[dict[str, Any]] = []
        self.latest_tts_stats: dict[str, Any] = self.tts_scheduler.stats()

        self.last_time = time.time()
        self.frame_count = 0
        self.current_fps = resolved_fps

    def pixel_to_world(self, px: float, py: float) -> tuple[float, float]:
        """Convert image pixel coordinate to ground-plane world coordinate (metres)."""
        if self.homography is None:
            w, h = getattr(self, "_frame_size", (1280, 720))
            self.homography = default_homography(w, h)
        pt = np.array([[[px, py]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.homography)[0][0]
        return float(transformed[0]), float(transformed[1])

    def _vote_track_class(self, tid: int, raw_cls: str, conf: float, box: tuple[float, float, float, float]) -> str:
        """Confidence-weighted rolling vote stabilizes vehicle categories across frames."""
        canon = normalize_class_name(raw_cls) or str(raw_cls).lower()
        bw = max(1.0, box[2] - box[0])
        bh = max(1.0, box[3] - box[1])
        w_vote = (max(float(conf), 0.05) ** 2) * float(np.sqrt(min(bw * bh, 250_000.0)))
        if not hasattr(self, "_cls_votes"):
            self._cls_votes = collections.defaultdict(dict)
        votes = self._cls_votes[tid]
        # Decay slowly so genuine late clear views can correct blurry distant labels
        for k in list(votes.keys()):
            votes[k] *= 0.94
        votes[canon] = votes.get(canon, 0.0) + w_vote
        return max(votes.items(), key=lambda kv: kv[1])[0]

    def _maybe_calibrate_scale(self, dets: list[dict[str, Any]], w: int, h: int) -> None:
        """Update metric scale once from reliable non-oblique mid-field vehicle boxes."""
        if not getattr(self, "auto_scale", False) or getattr(self, "_scale_locked", False):
            return
        if self.homography is None:
            return
        v_h = homography_horizon_y(self.homography, w)
        min_y2 = 0.42 * h
        if v_h is not None and 0.0 < v_h < 0.70 * h:
            min_y2 = max(0.18 * h, float(v_h) + 0.06 * h)

        for d in dets:
            cls_s = str(d["cls"]).lower()
            w_m = VEHICLE_WIDTH_M.get(cls_s)
            if w_m is None or cls_s == "person":
                continue
            x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
            bw, bh = x2 - x1, y2 - y1
            if x1 <= 4 or x2 >= w - 4 or y2 >= h - 4 or y2 <= min_y2:
                continue
            if bw < max(18.0, 0.024 * w) or bw > 0.35 * w:
                continue
            ar = bh / max(bw, 1.0)
            if not (0.68 <= ar <= 1.65):
                continue
            pa = self.pixel_to_world(x1, y2)
            pb = self.pixel_to_world(x2, y2)
            span = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
            if span > 0.2:
                self._scale_samples.append((int(d["track_id"]), cls_s, float(w_m / span)))

        distinct_tracks = {s[0] for s in self._scale_samples}
        if len(distinct_tracks) >= 3 or len(self._scale_samples) >= 24:
            vals = np.array([s[2] for s in self._scale_samples], dtype=float)
            s_med = float(np.clip(np.median(vals), *SCALE_LIMITS))
            if abs(s_med - 1.0) > 0.05:
                self.homography = np.diag([s_med, s_med, 1.0]) @ self.homography
                self._metric_scale = s_med
            self._scale_locked = True

    def _update_live_odometry(
        self,
        frame: np.ndarray,
        timestamp: float,
        all_boxes: list[tuple[float, float, float, float]],
        *,
        prev_frame: np.ndarray | None = None,
        prev_dt: float | None = None,
    ) -> tuple[float, float, float] | None:
        """Estimate live moving-camera host velocity via sparse optical flow outside vehicle/cockpit boxes.

        None means it could not be measured, which is not the same as standing still."""
        if self.homography is None or getattr(frame, "size", 0) == 0:
            return None
        h, w = frame.shape[:2]
        flow_scale = min(1.0, 480.0 / max(w, 1))
        fw = max(64, round(w * flow_scale))
        fh = max(64, round(h * flow_scale))
        fx, fy = fw / float(w), fh / float(h)
        small = cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_AREA) if (w != fw or h != fh) else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        prev_gray = getattr(self, "_prev_gray_small", None)
        prev_ts = getattr(self, "_prev_odo_ts", None)
        self._prev_gray_small = gray
        self._prev_odo_ts = timestamp

        try:
            prev_dt_val = float(prev_dt)
        except (TypeError, ValueError):
            prev_dt_val = None

        use_pair = (
            prev_frame is not None
            and prev_dt_val is not None
            and np.isfinite(prev_dt_val)
            and 1e-4 < prev_dt_val <= 0.5
            and getattr(prev_frame, "shape", None) == frame.shape
            and getattr(prev_frame, "dtype", None) == frame.dtype
            and getattr(prev_frame, "size", 0) > 0
        )
        if use_pair:
            small_prev = cv2.resize(prev_frame, (fw, fh), interpolation=cv2.INTER_AREA) if (w != fw or h != fh) else prev_frame
            ref_gray = cv2.cvtColor(small_prev, cv2.COLOR_BGR2GRAY)
            dt = prev_dt_val
        else:
            if prev_gray is None or prev_ts is None:
                return None
            dt = float(timestamp - prev_ts)
            if dt <= 1e-4 or dt > 0.5:
                return None
            ref_gray = prev_gray

        mask = np.full((fh, fw), 255, np.uint8)
        for bx1, by1, bx2, by2 in all_boxes:
            mask[
                max(0, int(by1 * fy) - 4):min(fh, int(by2 * fy) + 4),
                max(0, int(bx1 * fx) - 4):min(fw, int(bx2 * fx) + 4),
            ] = 0
        for ex1, ey1, ex2, ey2 in getattr(self, "_ego_masks", ()):
            y_top = max(int(0.65 * fh), int(ey1 * fy) - 6)
            y_bot = min(fh, int(ey2 * fy) + 6)
            if y_bot > y_top:
                mask[
                    y_top:y_bot,
                    max(0, int(ex1 * fx) - 6):min(fw, int(ex2 * fx) + 6),
                ] = 0

        v_h = homography_horizon_y(self.homography, w)
        r0 = 0.36
        if v_h is not None and 0.0 < v_h < 0.70 * h:
            r0 = max(0.20, min(0.75, float(v_h / h) + 0.04))
        ry0, ry1 = int(r0 * fh), int(0.90 * fh)
        rx0, rx1 = int(0.05 * fw), int(0.95 * fw)
        road_mask = np.zeros_like(mask)
        road_mask[ry0:ry1, rx0:rx1] = 255
        road_mask = cv2.bitwise_and(mask, road_mask)

        pts_g = cv2.goodFeaturesToTrack(gray, maxCorners=260, qualityLevel=0.005, minDistance=6, mask=road_mask)
        pts_grid = _grid_road_features(gray, mask, ry0, ry1, rx0, rx1, min_dist=4)
        if pts_g is not None and len(pts_g) and len(pts_grid):
            pts = np.vstack([pts_g.reshape(-1, 2), pts_grid.reshape(-1, 2)]).reshape(-1, 1, 2)
        elif len(pts_grid):
            pts = pts_grid
        else:
            pts = pts_g
        if pts is None or len(pts) < 8:
            return None
        if use_pair:
            # Corner points in `gray` (outside current `all_boxes`) tracked back to `ref_gray`
            p_prev, st1, _ = cv2.calcOpticalFlowPyrLK(gray, ref_gray, pts, None, winSize=(19, 19), maxLevel=4)
            p_back, st0, _ = cv2.calcOpticalFlowPyrLK(ref_gray, gray, p_prev, None, winSize=(19, 19), maxLevel=4)
            fb_err = np.hypot(*(pts.reshape(-1, 2) - p_back.reshape(-1, 2)).T)
            good = (st1.ravel() == 1) & (st0.ravel() == 1) & (fb_err <= 1.5)
            if int(good.sum()) < 8:
                return None
            a_f = p_prev.reshape(-1, 2)[good]
            b_f = pts.reshape(-1, 2)[good]
        else:
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(ref_gray, gray, pts, None, winSize=(19, 19), maxLevel=4)
            p0_back, st0, _ = cv2.calcOpticalFlowPyrLK(gray, ref_gray, p1, None, winSize=(19, 19), maxLevel=4)
            fb_err = np.hypot(*(pts.reshape(-1, 2) - p0_back.reshape(-1, 2)).T)
            good = (st1.ravel() == 1) & (st0.ravel() == 1) & (fb_err <= 1.5)
            if int(good.sum()) < 8:
                return None
            a_f = pts.reshape(-1, 2)[good]
            b_f = p1.reshape(-1, 2)[good]
        a_px = a_f / np.array([fx, fy], dtype=np.float32)
        b_px = b_f / np.array([fx, fy], dtype=np.float32)

        vp_y_flow = float(v_h) * fy if (v_h is not None and 0.0 < v_h < 0.70 * h) else None
        roll_now = estimate_frame_roll(gray, vp_y=vp_y_flow)
        prev_roll_attr = getattr(self, "_prev_odo_roll", None)
        if use_pair or prev_roll_attr is None:
            roll_prev = estimate_frame_roll(ref_gray, vp_y=vp_y_flow)
        else:
            roll_prev = float(prev_roll_attr)
        max_roll_jump = min(0.04, max(0.02, 0.5 * dt)) if (use_pair or dt <= 0.15) else 0.08
        if abs(roll_now - roll_prev) > max_roll_jump:
            self._prev_odo_roll = 0.0
            a_w, b_w = a_px, b_px
        else:
            self._prev_odo_roll = roll_now
            cx_f, cy_f = 0.5 * w, 0.5 * h
            a_w = derotate_points(a_px, cx_f, cy_f, roll_prev) if abs(roll_prev) > 0.025 else a_px
            b_w = derotate_points(b_px, cx_f, cy_f, roll_now) if abs(roll_now) > 0.025 else b_px

        ga = cv2.perspectiveTransform(a_w.reshape(-1, 1, 2).astype(np.float32), self.homography).reshape(-1, 2)
        gb = cv2.perspectiveTransform(b_w.reshape(-1, 1, 2).astype(np.float32), self.homography).reshape(-1, 2)
        fin = np.isfinite(ga).all(1) & np.isfinite(gb).all(1)
        if int(fin.sum()) < 8:
            return None
        ga, gb, a_px_fin, b_px_fin = ga[fin], gb[fin], a_px[fin], b_px[fin]

        dy_w = ga[:, 1] - gb[:, 1]
        dx_w = ga[:, 0] - gb[:, 0]
        disp_px = np.hypot(*(b_px_fin - a_px_fin).T)
        mov_cand = (
            (dy_w >= 2.2 * dt)
            & (dy_w <= MAX_SPEED_MPS * dt)
            & (np.abs(dx_w) <= np.maximum(1.2, 0.85 * dy_w))
            & (disp_px >= 0.65 / max(flow_scale, 0.5))
        )
        n_left = int((mov_cand & (a_px_fin[:, 0] < 0.45 * w)).sum())
        n_right = int((mov_cand & (a_px_fin[:, 0] > 0.55 * w)).sum())
        if int(mov_cand.sum()) >= 8 and n_left >= 2 and n_right >= 2:
            ga, gb = ga[mov_cand], gb[mov_cand]

        M, inl = cv2.estimateAffinePartial2D(
            ga.astype(np.float32), gb.astype(np.float32),
            method=cv2.RANSAC, ransacReprojThreshold=0.5, maxIters=300,
        )
        if M is None or inl is None or int(inl.sum()) < 6:
            return None
        angle = float(np.arctan2(M[1, 0], M[0, 0]))
        c_a, s_a = np.cos(angle), np.sin(angle)
        inl_m = inl.ravel() == 1
        t_vec = np.median(gb[inl_m] - ga[inl_m] @ np.array([[c_a, -s_a], [s_a, c_a]]).T, axis=0)
        step_speed = float(np.hypot(*t_vec)) / dt
        if step_speed > MAX_SPEED_MPS or abs(angle) > 0.25:
            return None

        # Camera forward world velocity = -R^T * t_vec / dt
        vx_cam = -float(c_a * t_vec[0] + s_a * t_vec[1]) / dt
        vy_cam = -float(-s_a * t_vec[0] + c_a * t_vec[1]) / dt
        spd_kmh = float(np.hypot(vx_cam, vy_cam)) * 3.6
        if spd_kmh > 3.6:
            self.camera_mode = "moving"
            self.ego_speed_kmh = spd_kmh if self.ego_speed_kmh is None else (0.75 * self.ego_speed_kmh + 0.25 * spd_kmh)
        elif self.ego_speed_kmh is None:
            self.camera_mode = "static"
        else:
            self.ego_speed_kmh = 0.85 * self.ego_speed_kmh
        return float(vx_cam), float(vy_cam), float(step_speed)

    def _ego_velocity(self, measured: tuple[float, float, float] | None, timestamp: float) -> tuple[float, float, str]:
        """Camera velocity to use for this frame, and whether it was measured, held, unmeasured or static."""
        if measured is not None:
            self._last_ego = (timestamp, measured[0], measured[1])
            return measured[0], measured[1], "measured"
        if self.camera_mode != "moving":
            return 0.0, 0.0, "static"
        last = getattr(self, "_last_ego", None)
        if last is not None and timestamp - last[0] <= EGO_HOLD_S:
            return last[1], last[2], "held"
        return 0.0, 0.0, "unmeasured"

    def _world_origin(self, w: int, h: int) -> tuple[float, float]:
        ox, oy = self.pixel_to_world(w * 0.5, h * 0.95)
        if np.isfinite(ox) and np.isfinite(oy):
            return ox, oy
        return 0.0, 0.0

    def _note_ml_failure(self, exc: Exception) -> None:
        """Say once that live risk is coming from the rule score instead of the trained model."""
        if getattr(self, "ml_error", None) is None:
            _LOG.warning("ML risk scorer failed, using the rule score: %s: %s", type(exc).__name__, exc)
        why = str(exc) if isinstance(exc, UntrustedModel) else f"ML scorer unavailable ({type(exc).__name__})"
        self.ml_error = f"{why}; using the rule score"

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float | None = None,
        *,
        prev_frame: np.ndarray | None = None,
        prev_dt: float | None = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Process a single frame: detect, track, compute kinematics & TTC, render HUD."""
        self.frame_count += 1
        h_img, w_img = frame.shape[:2]
        if not hasattr(self, "_frame_size"):
            self._frame_size = (w_img, h_img)
        if self.homography is None:
            self.homography = default_homography(w_img, h_img)

        t_now = time.time()
        dt = t_now - self.last_time
        if dt > 0:
            self.current_fps = 0.9 * self.current_fps + 0.1 * (1.0 / dt)
        self.last_time = t_now

        if timestamp is None:
            timestamp = self.frame_count / max(self.fps, 1.0)

        # 1. Run SOTA Multi-Scale or Single-Pass YOLO + BoT-SORT/ByteTrack
        frame_dets: list[dict[str, Any]] = []
        raw_boxes_all: list[tuple[float, float, float, float]] = []

        if getattr(self, "_ms_detector", None) is not None and self.multiscale:
            raw_dets = self._ms_detector.detect_and_track(frame)
            for d in raw_dets:
                x1, y1, x2, y2 = float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"])
                raw_boxes_all.append((x1, y1, x2, y2))
                frame_dets.append({"scene_id": "live", "frame": self.frame_count, **d})
        else:
            tracker_name = getattr(self, "tracker", "botsort.yaml")
            imgsz_val = int(getattr(self, "imgsz", 640))
            dev_spec = getattr(self, "device_spec", get_device_spec())
            default_cls_ids = [
                cid for cid, cname in VEHICLE_CLASSES.items() if cname in configured_traffic_classes()
            ] or list(VEHICLE_CLASSES)
            cls_ids = getattr(self, "_target_cls_ids", default_cls_ids)
            id_to_name = getattr(self, "_id_to_name", VEHICLE_CLASSES)
            results = self.detector.track(
                source=frame,
                persist=True,
                conf=self.conf,
                imgsz=imgsz_val,
                classes=cls_ids,
                tracker=tracker_name,
                device=dev_spec["device"],
                half=dev_spec["half"],
                verbose=False,
            )[0]

            if results.boxes is not None and results.boxes.id is not None:
                ids = results.boxes.id.int().tolist()
                xyxy = results.boxes.xyxy.tolist()
                classes = results.boxes.cls.int().tolist()
                raw_confs = getattr(results.boxes, "conf", None)
                confs = raw_confs.tolist() if raw_confs is not None else []
                if not isinstance(confs, list) or len(confs) != len(ids):
                    confs = [1.0] * len(ids)

                for tid, (x1, y1, x2, y2), c, cf in zip(ids, xyxy, classes, confs):
                    raw_boxes_all.append((float(x1), float(y1), float(x2), float(y2)))
                    c_name = id_to_name.get(int(c), normalize_class_name(VEHICLE_CLASSES.get(int(c), "car")) or "car")
                    frame_dets.append({
                        "scene_id": "live",
                        "frame": self.frame_count,
                        "track_id": int(tid),
                        "cls": c_name,
                        "conf": float(cf),
                        "x1": float(x1),
                        "y1": float(y1),
                        "x2": float(x2),
                        "y2": float(y2),
                    })

        self.latest_boxes = list(raw_boxes_all)

        if not hasattr(self, "_recent_frames"):
            self._recent_frames = collections.deque(maxlen=5)
        self._recent_frames.append(frame_dets)

        kept_dets = frame_dets
        if len(frame_dets) >= 2 and len(self._recent_frames) >= 3:
            win_rows = [row for fr_rows in self._recent_frames for row in fr_rows]
            win_df = pd.DataFrame(win_rows)
            if not win_df.empty and win_df["track_id"].nunique() >= 2:
                win_df = deduplicate_overlapping_tracks(win_df, min_shared=3)
                win_df = fuse_rider_tracks(win_df, min_shared=3)
                cur_df = win_df[win_df["frame"] == self.frame_count]
                kept_dets = cur_df.to_dict("records")
                kept_ids = {int(d["track_id"]) for d in kept_dets}
                for dropped_tid in ({int(d["track_id"]) for d in frame_dets} - kept_ids):
                    self.tracks_history.pop(dropped_tid, None)

        # Auto-calibrate metric scale once from reliable vehicle widths & track live odometry
        self._maybe_calibrate_scale(kept_dets, w_img, h_img)
        vx_cam, vy_cam, self.ego_motion = self._ego_velocity(
            self._update_live_odometry(frame, timestamp, raw_boxes_all, prev_frame=prev_frame, prev_dt=prev_dt),
            timestamp,
        )
        ego_known = self.ego_motion != "unmeasured"
        origin_x, origin_y = self.world_origin = self._world_origin(w_img, h_img)

        v_h = homography_horizon_y(self.homography, w_img) if self.homography is not None else None
        min_v_clamp = (max(0.08, min(0.65, float(v_h / h_img) + 0.02)) * h_img) if (v_h is not None and 0 < v_h < 0.7 * h_img) else (0.35 * h_img)

        roll_now = float(getattr(self, "_prev_odo_roll", 0.0))
        is_moving_now = self.camera_mode != "static"
        moving_fast = is_moving_now and (self.ego_speed_kmh or 0.0) > 12.0
        active_vehicles: dict[int, dict[str, Any]] = {}
        for det in kept_dets:
            tid = int(det["track_id"])
            x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
            cx = (x1 + x2) / 2.0
            uv_pt = np.array([[cx, y2]], dtype=float)
            if abs(roll_now) > 0.025:
                uv_pt = derotate_points(uv_pt, 0.5 * w_img, 0.5 * h_img, roll_now)
            bottom_y = max(float(uv_pt[0, 1]), min_v_clamp)
            gx, gy = self.pixel_to_world(float(uv_pt[0, 0]), bottom_y)
            dist_m = float(np.hypot(gx - origin_x, gy - origin_y)) if (np.isfinite(gx) and np.isfinite(gy)) else 0.0

            cls_stable = self._vote_track_class(tid, str(det["cls"]), float(det.get("conf", 0.5)), (x1, y1, x2, y2))

            filter_ego = getattr(self, "_filter_ego_mount", True)
            confirmed_ego_ids = getattr(self, "_confirmed_ego_ids", None)
            if (
                filter_ego
                and confirmed_ego_ids is not None
                and tid in confirmed_ego_ids
                and (
                    is_ego_mount_box(x1, y1, x2, y2, w_img, h_img, cls_stable)
                    or (is_moving_now and is_ego_box(x1, y1, x2, y2, w_img, h_img))
                )
            ):
                if not hasattr(self, "_ego_masks"):
                    self._ego_masks = collections.deque(maxlen=32)
                self._ego_masks.append((float(x1), float(y1), float(x2), float(y2)))
                self.tracks_history.pop(tid, None)
                continue

            hist = self.tracks_history[tid]
            prev_heading = hist[-1].get("heading") if hist else None
            hist.append({
                "t": timestamp,
                "px": cx,
                "py": y2,
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "gx": gx,
                "gy": gy,
                "heading": prev_heading,
            })
            if filter_ego and len(hist) >= 4:
                x1_arr = np.array([p.get("x1", p["px"]) for p in hist], dtype=float)
                y1_arr = np.array([p.get("y1", p["py"]) for p in hist], dtype=float)
                x2_arr = np.array([p.get("x2", p["px"]) for p in hist], dtype=float)
                y2_arr = np.array([p.get("y2", p["py"]) for p in hist], dtype=float)
                cx_arr = np.array([p["px"] for p in hist], dtype=float)
                med_x1, med_y1, med_x2, med_y2 = (
                    float(np.median(x1_arr)),
                    float(np.median(y1_arr)),
                    float(np.median(x2_arr)),
                    float(np.median(y2_arr)),
                )
                cx_iqr = float(np.percentile(cx_arr, 85) - np.percentile(cx_arr, 15))
                y2_std = float(np.std(y2_arr))
                is_glued = cx_iqr < 0.14 * w_img and y2_std < 0.06 * h_img
                ego_mount_match = is_glued and (
                    is_ego_mount_box(med_x1, med_y1, med_x2, med_y2, w_img, h_img, cls_stable)
                    or (is_moving_now and is_ego_box(med_x1, med_y1, med_x2, med_y2, w_img, h_img))
                )
                cockpit_match = (
                    is_moving_now
                    and y2_std < 0.025 * h_img
                    and med_y2 >= 0.84 * h_img
                    and (med_x2 - med_x1) >= 0.25 * w_img
                    and (
                        cx_iqr < 0.12 * w_img
                        or (cls_stable in ("motorcycle", "bicycle") and (med_x2 - med_x1) >= 0.42 * w_img)
                    )
                )
                if ego_mount_match or cockpit_match:
                    if not hasattr(self, "_ego_masks"):
                        self._ego_masks = collections.deque(maxlen=32)
                    if not hasattr(self, "_confirmed_ego_ids"):
                        self._confirmed_ego_ids = set()
                    self._confirmed_ego_ids.add(tid)
                    self._ego_masks.append((med_x1, med_y1, med_x2, med_y2))
                    self.tracks_history.pop(tid, None)
                    continue
            if moving_fast and len(hist) >= 10:
                px_arr = np.array([p["px"] for p in hist], dtype=float)
                py_arr = np.array([p["py"] for p in hist], dtype=float)
                in_cockpit = (y2 >= 0.68 * h_img) or (abs(cx - 0.5 * w_img) >= 0.25 * w_img and y2 >= 0.46 * h_img)
                if in_cockpit and np.ptp(px_arr) < 0.045 * w_img and np.ptp(py_arr) < 0.05 * h_img:
                    self.tracks_history.pop(tid, None)
                    continue

            # Recency-weighted velocity in camera frame + camera ground motion for true world speed
            vx_rel, vy_rel, accel = 0.0, 0.0, 0.0
            recent = velocity_window(hist, timestamp)
            win_k = len(recent)
            if win_k >= 3:
                ts = np.array([p["t"] for p in recent], dtype=float)
                xs = np.array([p["gx"] for p in recent], dtype=float)
                ys = np.array([p["gy"] for p in recent], dtype=float)
                if ts[-1] - ts[0] > 0.04:
                    wts = np.linspace(0.4, 1.0, len(ts))
                    wt_sum = float(wts.sum())
                    t_m = float(np.dot(wts, ts) / wt_sum)
                    x_m = float(np.dot(wts, xs) / wt_sum)
                    y_m = float(np.dot(wts, ys) / wt_sum)
                    dt_c = ts - t_m
                    denom = float(np.dot(wts * dt_c, dt_c))
                    if denom > 1e-9:
                        vx_rel = float(np.dot(wts * dt_c, xs - x_m) / denom)
                        vy_rel = float(np.dot(wts * dt_c, ys - y_m) / denom)
                prev_vs = [(p["t"], p["vx"], p["vy"]) for p in recent[:-1] if p.get("vx") is not None]
                if prev_vs:
                    t_p, vx_p, vy_p = prev_vs[0]
                    dt_acc = timestamp - t_p
                    if dt_acc > 0.08:
                        ax_e = (vx_rel + vx_cam - vx_p) / dt_acc
                        ay_e = (vy_rel + vy_cam - vy_p) / dt_acc
                        sp_now = float(np.hypot(vx_rel + vx_cam, vy_rel + vy_cam))
                        if sp_now > 0.3:
                            accel = float(np.clip(((vx_rel + vx_cam) * ax_e + (vy_rel + vy_cam) * ay_e) / sp_now, -12.0, 8.0))

            vx = vx_rel + vx_cam
            vy = vy_rel + vy_cam
            speed = float(np.hypot(vx, vy))
            if speed > MAX_SPEED_MPS:
                scale_v = MAX_SPEED_MPS / speed
                vx *= scale_v
                vy *= scale_v
                speed = MAX_SPEED_MPS

            if speed > 0.5:
                heading = float(np.arctan2(vy, vx))
            elif prev_heading is not None:
                heading = float(prev_heading)
            else:
                heading = 0.0
            hist[-1]["vx"] = vx if win_k >= 3 else None
            hist[-1]["vy"] = vy if win_k >= 3 else None
            hist[-1]["speed"] = speed if win_k >= 3 else None
            hist[-1]["heading"] = heading

            det_conf = float(det.get("conf", 0.5))
            near_horizon = bool(float(y2) <= min_v_clamp * 1.12 or dist_m > 42.0)
            base_sigma = 0.35 if getattr(self, "_user_homography", False) else 0.75
            pos_sigma_m = round(float(np.clip(base_sigma * (1.0 + (dist_m / 25.0) ** 1.35) * (1.35 if near_horizon else 1.0), 0.20, 6.0)), 3)
            vel_sigma_mps = round(float(np.clip(pos_sigma_m * (1.2 if win_k < 4 else 0.75), 0.15, 5.0)), 3)
            meas_conf = round(float(np.clip(det_conf * (0.92 if not near_horizon else 0.65) * (1.0 / (1.0 + 0.15 * pos_sigma_m)), 0.25, 0.99)), 3)
            if not (np.isfinite(gx) and np.isfinite(gy)) or dist_m > 160.0:
                meas_validity = "out_of_range"
            elif near_horizon and pos_sigma_m > 3.2:
                meas_validity = "geometrically_inconsistent"
            else:
                meas_validity = "valid"

            active_vehicles[tid] = {
                "accel": accel,
                "box": (int(x1), int(y1), int(x2), int(y2)),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "class": cls_stable,
                "conf": det_conf,
                "vru": cls_stable in VRU_CLASSES,
                "gx": gx,
                "gy": gy,
                "vx": vx,
                "vy": vy,
                "speed": speed,
                "distance_m": round(min(dist_m, 250.0), 1),
                "heading": heading,
                "pos_sigma_m": pos_sigma_m,
                "vel_sigma_mps": vel_sigma_mps,
                "measurement_confidence": meas_conf,
                "pos_confidence": meas_conf,
                "vel_confidence": meas_conf,
                "measurement_validity": meas_validity,
                "near_horizon": near_horizon,
                "parked": bool(ego_known and speed < 0.35),
                "risk_level": "safe",
                "max_risk": 0.0,
                "assessed": False,
            }

        # Clean stale tracks
        active_ids = set(active_vehicles.keys())
        stale_ids = [tid for tid in self.tracks_history if tid not in active_ids]
        for tid in stale_ids:
            if len(self.tracks_history[tid]) and (timestamp - self.tracks_history[tid][-1]["t"] > 2.0):
                del self.tracks_history[tid]
                self._cls_votes.pop(tid, None)

        # 2. Pairwise conflict analysis (including host ego vehicle when moving!)
        conflicts: list[dict[str, Any]] = []
        rows = [
            {
                "scene_id": "live", "frame": self.frame_count, "t": timestamp, "track_id": tid,
                "cls": v["class"], "x": v["gx"], "y": v["gy"], "vx": v["vx"], "vy": v["vy"],
                "speed": v["speed"], "accel": v["accel"], "heading": v["heading"],
                "x1": v["x1"], "y1": v["y1"], "x2": v["x2"], "y2": v["y2"],
                "pos_sigma_m": v["pos_sigma_m"], "vel_sigma_mps": v["vel_sigma_mps"],
                "measurement_confidence": v["measurement_confidence"],
                "pos_confidence": v["pos_confidence"], "vel_confidence": v["vel_confidence"],
                "measurement_validity": v["measurement_validity"],
                "near_horizon": v["near_horizon"], "parked": v["parked"],
            }
            for tid, v in active_vehicles.items()
        ]
        if ego_known and self.camera_mode == "moving" and self.ego_speed_kmh and self.ego_speed_kmh > 5.0 and len(rows) >= 1:
            ego_spd_mps = float(self.ego_speed_kmh) / 3.6
            ego_hdg = float(np.arctan2(vy_cam, vx_cam)) if np.hypot(vx_cam, vy_cam) > 0.5 else (0.5 * np.pi)
            rows.append({
                "scene_id": "live", "frame": self.frame_count, "t": timestamp, "track_id": EGO_TRACK_ID,
                "cls": "ego_vehicle", "x": origin_x, "y": origin_y,
                "vx": vx_cam, "vy": vy_cam, "speed": ego_spd_mps, "accel": 0.0, "heading": ego_hdg,
                "x1": 0.35 * w_img, "y1": 0.85 * h_img, "x2": 0.65 * w_img, "y2": float(h_img),
                "pos_sigma_m": 0.25, "vel_sigma_mps": 0.30,
                "measurement_confidence": 0.90,
                "pos_confidence": 0.90, "vel_confidence": 0.90,
                "measurement_validity": "valid",
                "near_horizon": False, "parked": False,
            })

        pairs = add_features(build_pairs(pd.DataFrame(rows))) if len(rows) >= 2 else pd.DataFrame()
        if len(pairs):
            pairs = enrich_safety_indicators(pairs)
            risk = rule_score(pairs).to_numpy()
            if self.ml_scorer is not None:
                try:
                    risk = self.ml_scorer.score(pairs)
                except Exception as exc:  # noqa: BLE001
                    self._note_ml_failure(exc)
            pairs["risk"] = kinematic_adjust(pairs, risk)
            invalid_gate_vals = {
                "opposing_carriageway_separated",
                "horizon_compressed",
                "out_of_range",
                "geometrically_inconsistent",
                "parked_non_collision",
            }
            for p in pairs.itertuples():
                id_a, id_b, r = int(p.track_id_a), int(p.track_id_b), float(p.risk)
                p_val = str(getattr(p, "pair_validity", "valid"))
                if p_val in invalid_gate_vals:
                    r = min(r, tier_thresholds()["low"] - 1.0)     # below every tier, as in the offline scorer
                level = risk_tier(r)
                is_vru = bool(getattr(p, "vru_involved", False))
                if level != "safe":
                    conflicts.append({
                        "id_a": id_a,
                        "id_b": id_b,
                        "risk": r,
                        "level": level,
                        "ttc": float(p.ttc_2d),
                        "distance": float(p.distance),
                        "closing_speed": float(p.closing_speed),
                        "psd": float(getattr(p, "psd", 99.0)),
                        "delta_v_kmh": float(getattr(p, "delta_v_kmh", 0.0)),
                        "vru_involved": is_vru,
                        "confidence": float(p.pair_confidence) if getattr(p, "pair_confidence", None) is not None else None,
                        "uncertainty_m": float(p.distance_sigma_m) if getattr(p, "distance_sigma_m", None) is not None else None,
                        "validity": p_val,
                    })
                for tid in (id_a, id_b):
                    if tid in active_vehicles and p_val not in UNMEASURABLE_PAIR_STATES:
                        active_vehicles[tid]["assessed"] = True
                    if tid in active_vehicles and r > active_vehicles[tid]["max_risk"]:
                        active_vehicles[tid]["max_risk"] = r
                        active_vehicles[tid]["risk_level"] = level

        for v in active_vehicles.values():
            if not v["assessed"]:
                v["risk_level"] = "not_evaluated"

        self.latest_tracks = sorted(
            [
                {
                    "id": int(tid),
                    "cls": v["class"],
                    "conf": round(float(v.get("conf", 0.5)), 2),
                    "speed_kmh": round(float(v["speed"]) * 3.6, 1),
                    "distance_m": float(v["distance_m"]),
                    "x": round(float(v["gx"]), 2),
                    "y": round(float(v["gy"]), 2),
                    "vx": round(float(v["vx"]), 2),
                    "vy": round(float(v["vy"]), 2),
                    "heading": round(float(v["heading"]), 3),
                    "accel": round(float(v["accel"]), 2),
                    "risk": round(float(v["max_risk"]), 1) if v["assessed"] else None,
                    "level": str(v["risk_level"]),
                    "measurement_validity": str(v["measurement_validity"]),
                    "box": list(v["box"]),
                }
                for tid, v in active_vehicles.items()
            ],
            key=lambda x: (-(x["risk"] or 0.0), x["distance_m"]),
        )

        # 2b. Directional guidance & anti-annoyance TTS telemetry (R3)
        if getattr(self, "enable_guidance", True):
            if not hasattr(self, "guidance_engine") or self.guidance_engine is None:
                self.guidance_engine = DirectionalGuidanceEngine()
            if not hasattr(self, "tts_scheduler") or self.tts_scheduler is None:
                self.tts_scheduler = TTSScheduler()
            calibrated = bool(getattr(self, "_user_homography", False) or getattr(self, "_scale_locked", False))
            fwd_x, fwd_y = self.pixel_to_world(0.5 * w_img, 0.50 * h_img)
            if np.isfinite(fwd_x) and np.isfinite(fwd_y) and np.hypot(fwd_x - origin_x, fwd_y - origin_y) > 0.5:
                ego_hdg_g = float(np.arctan2(fwd_y - origin_y, fwd_x - origin_x))
            elif np.hypot(vx_cam, vy_cam) > 0.5:
                ego_hdg_g = float(np.arctan2(vy_cam, vx_cam))
            else:
                ego_hdg_g = 0.5 * np.pi
            ego_state_g = {
                "x": origin_x,
                "y": origin_y,
                "vx": vx_cam,
                "vy": vy_cam,
                "heading": ego_hdg_g,
                "ego_speed_kmh": None if self.ego_motion == "unmeasured" else self.ego_speed_kmh,
                "ego_motion": self.ego_motion,
            }
            g_out = self.guidance_engine.evaluate(
                self.latest_tracks,
                ego_state=ego_state_g,
                frame_width=w_img,
                frame_height=h_img,
                calibrated=calibrated,
                timestamp_s=float(timestamp),
            )
            zone_by_tid = {int(a["track_id"]): a["zone"] for a in g_out.get("directional_alerts", []) if "track_id" in a}
            for tr in self.latest_tracks:
                tr["zone"] = zone_by_tid.get(int(tr["id"]), "front")
            self.latest_guidance = g_out
            self.latest_directional_alerts = list(g_out.get("directional_alerts", []))
            self.latest_tts_events = self.tts_scheduler.step(float(timestamp), self.latest_directional_alerts)
            self.latest_tts_stats = self.tts_scheduler.stats()

        # 3. Render HUD and Overlays on frame
        annotated = self._render_hud(frame.copy(), active_vehicles, conflicts)
        return annotated, conflicts

    def _render_hud(
        self,
        img: np.ndarray,
        vehicles: dict[int, dict[str, Any]],
        conflicts: list[dict[str, Any]],
    ) -> np.ndarray:
        """Render trajectory tails, boxes with category/speed/distance, and telemetry bar."""
        _h, w = img.shape[:2]

        # Draw trajectory tails
        for tid, v in vehicles.items():
            hist = self.tracks_history[tid]
            if len(hist) >= 2:
                pts = np.array([[int(p["px"]), int(p["py"])] for p in hist], dtype=np.int32)
                color = COLORS.get(v["risk_level"], COLORS["safe"])
                cv2.polylines(img, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

        # Draw bounding boxes and vehicle labels (category + speed + distance)
        font_scale = 0.44 if w < 900 else 0.50
        for tid, v in vehicles.items():
            x1, y1, x2, y2 = v["box"]
            color = COLORS.get(v["risk_level"], COLORS["safe"])
            thick = 3 if v["risk_level"] in ("high", "medium") else 2
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)

            speed_kmh = v["speed"] * 3.6
            vru_tag = " [VRU]" if v.get("vru", v["class"] in VRU_CLASSES) else ""
            dist_val = float(v.get("distance_m", 0.0))
            dist_str = f" | {dist_val:.1f}m" if dist_val > 0 else ""
            spd_str = "PARKED" if speed_kmh < 2.0 else f"{speed_kmh:.0f} km/h"
            label = f"#{tid} {v['class'].title()}{vru_tag} | {spd_str}{dist_str}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)

            cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (min(w, x1 + tw + 8), y1), color, -1)
            cv2.putText(
                img,
                label,
                (x1 + 4, max(th + 2, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )

        # Top Telemetry Header
        header_h = 44
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, header_h), (25, 27, 29), -1)
        cv2.addWeighted(overlay, 0.88, img, 0.12, 0, img)

        title = "LIVE TRAFFIC MONITOR"
        t_scale = 0.56 if w < 900 else 0.65
        cv2.putText(img, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, t_scale, (235, 230, 215), 2, cv2.LINE_AA)

        ego_str = f"EGO: {self.ego_speed_kmh:.0f} km/h  |  " if (self.ego_speed_kmh and self.ego_speed_kmh > 3.6) else ""
        telemetry = f"{ego_str}FPS: {self.current_fps:.1f}  |  USERS: {len(vehicles)}  |  ALERTS: {len(conflicts)}"
        r_scale = 0.45 if w < 900 else 0.50
        (tw, _), _ = cv2.getTextSize(telemetry, cv2.FONT_HERSHEY_SIMPLEX, r_scale, 1)
        cv2.putText(img, telemetry, (w - tw - 14, 28), cv2.FONT_HERSHEY_SIMPLEX, r_scale, (205, 205, 205), 1, cv2.LINE_AA)

        # Active Conflict Warning Banners
        if conflicts:
            conflicts_sorted = sorted(conflicts, key=lambda c: c["risk"], reverse=True)
            top = conflicts_sorted[0]
            ttc_str = f"{top['ttc']:.1f}s" if np.isfinite(top["ttc"]) else ">10s"
            vru_prefix = "[VRU] " if top.get("vru_involved") else ""
            dv_val = float(top.get("delta_v_kmh", 0.0))
            psd_val = float(top.get("psd", 99.0))
            psd_str = f" | PSD: {psd_val:.2f}" if psd_val < 90.0 else ""
            a_lbl = "HOST" if top["id_a"] == EGO_TRACK_ID else f"#{top['id_a']}"
            b_lbl = "HOST" if top["id_b"] == EGO_TRACK_ID else f"#{top['id_b']}"
            alert_text = (
                f"! {vru_prefix}WARNING: {a_lbl} & {b_lbl}  |  "
                f"RISK: {top['risk']:.0f}% ({top['level'].upper()})  |  "
                f"TTC: {ttc_str}  |  GAP: {top['distance']:.1f}m{psd_str}  |  dV: {dv_val:.0f}km/h"
            )

            banner_y = header_h + 36
            banner_color = COLORS.get(top["level"], COLORS["high"])
            cv2.rectangle(img, (12, header_h + 8), (w - 12, banner_y), (35, 20, 20), -1)
            cv2.rectangle(img, (12, header_h + 8), (w - 12, banner_y), banner_color, 2)
            font_scale_b = 0.48 if w < 900 else 0.56
            cv2.putText(
                img,
                alert_text,
                (20, banner_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale_b,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return img
