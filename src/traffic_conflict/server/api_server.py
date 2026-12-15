"""Unified Web & API Server for Traffic Conflict Analysis.

Serves the frontend static interface, provides video upload endpoints,
and runs the end-to-end AI conflict analysis pipeline asynchronously.
"""
from __future__ import annotations

import concurrent.futures
import functools
import itertools
import hashlib
import http.server
import json
import logging
import math
import os
import re
import shutil
import socketserver
import sys
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.analytics.history import record_audit_history
from traffic_conflict.analytics.intersection import diagnose_intersection
from traffic_conflict.analytics.traffic_stats import compute_traffic_analytics
from traffic_conflict.classification.conflict_types import classify, classify_subtype
from traffic_conflict.explainability.explainer import RiskExplainer, _kinematic_override_reason, full_contributions
from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.pipeline.camera_manager import live_source_lost as _live_source_lost
from traffic_conflict.pipeline.run_pipeline import analyse
from traffic_conflict.pipeline.stream import LiveConflictDetector
from traffic_conflict.risk.evt import enrich_safety_indicators, evt_safety_summary
from traffic_conflict.risk.features import FEATURES, add_features, ensure_feature_columns
from traffic_conflict.models.trust import UntrustedModel, verify_weights
from traffic_conflict.risk.scorer import resolve_risk_model
from traffic_conflict.risk.scorer import MLScorer, kinematic_adjust, model_metadata_mismatch, risk_tier, rule_components, rule_score, tier_thresholds
from traffic_conflict.server.assessment import NOT_EVALUATED, assess, assessment_of, without_unassessed_scores
from traffic_conflict.server.routes_platform import handle_v1_delete, handle_v1_get, handle_v1_post
from traffic_conflict.server.security import (
    SlidingWindowRateLimiter,
    allowed_cors_origin,
    cross_site_request,
    host_allowed,
    check_bearer_auth,
    default_bind_host,
    safe_error_message,
    validate_stream_url,
)
from traffic_conflict.server.studio_bridge import (
    compute_calibration_diagnostics,
    convert_video_report_to_studio_dashboard,
)
from traffic_conflict.storage.db import fail_interrupted_jobs
from traffic_conflict.storage.db import get_job as db_get_job
from traffic_conflict.storage.db import get_report as db_get_report
from traffic_conflict.storage.retention import StillRunning, apply_policy, delete_analysis
from traffic_conflict.server.stream_relay import open_capture
from traffic_conflict.storage.db import save_report as db_save_report
from traffic_conflict.storage.db import upsert_job as db_upsert_job
from traffic_conflict.tracking.tracker import get_device_spec, require_local_weights, resolve_profile_spec, resolve_weights, track_video
from traffic_conflict.trajectory.calibration import (
    auto_estimate_homography,
    default_homography,
    fit_homography,
    load_homography,
    pixels_to_metres,
    reprojection_error_m,
)
from traffic_conflict.trajectory.motion import EGO_TRACK_ID, detect_active_area, filter_ego_tracks, tracks_to_trajectories
from traffic_conflict.utils.config import get
from traffic_conflict.utils.io import TRAJ_COLUMNS
from traffic_conflict.utils.visualization import render_video

MAX_UPLOAD_BYTES = 500 * 1024 * 1024
MAX_JSON_BODY_BYTES = 10 * 1024 * 1024
MAX_MEMORY_JOBS = 50
STALE_PART_AGE_S = 3600.0
MAX_WORKERS = max(1, int(os.environ.get("TCA_MAX_WORKERS", "2")))

# In-memory store for background job progress + cached ML/YOLO/SHAP singletons
JOBS: dict[str, dict[str, Any]] = {}
REPORTS: dict[str, dict[str, Any]] = {}
_STATE_LOCK = threading.Lock()
_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="tca-worker")
_SCORER_LOCK = threading.Lock()
_CACHED_SCORER: tuple[tuple, MLScorer, RiskExplainer] | None = None
_YOLO_LOCK = threading.Lock()
_CACHED_YOLO: dict[str, Any] = {}
_YOLO_IN_USE: set[str] = set()
_YOLO_THREAD_LOCAL = threading.local()
_LOG = logging.getLogger("traffic_conflict.server")
_RATE_LIMITER = SlidingWindowRateLimiter(max_requests=45, window_s=60.0)
# The Studio loads nothing from another origin.
_CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "font-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
        "object-src 'none'; base-uri 'self'; frame-ancestors 'self'")
_COMPUTE_LIMITER = SlidingWindowRateLimiter(max_requests=240, window_s=60.0)   # sliders call /api/predict often
_COMPUTE_POSTS = {"/api/predict", "/api/calibrate-preview", "/api/reanalyze-analytics",
                  "/api/v1/models/register", "/api/v1/compute/colab-bundle"}

_LIVE_LOCK = threading.Lock()
_LIVE_STOP_EVENT = threading.Event()
_LIVE_GEN = 0
_LIVE_STATE: dict[str, Any] = {
    "running": False,
    "source": None,
    "mode": "fast",
    "tracker": "bytetrack.yaml",
    "device": "cpu",
    "fps": 0.0,
    "frame": 0,
    "vehicles": 0,
    "alerts": 0,
    "ego_speed_kmh": None,
    "camera_mode": "static",
    "tracks": [],
    "recent_conflicts": [],
    "error": None,
}

UPLOAD_DIR = "data/raw/videos"
WEIGHTS = "models/detector/yolo26n.pt"
WEIGHTS_PRECISION = "models/detector/yolo26s.pt"
SERVE_ROOTS = ("outputs", "data")      # the only repo folders served besides frontend/
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm")   # all that data/ may serve

FEATURE_LABELS = {
    "ttc_capped": "Short Time-to-Collision (TTC)",
    "closing_speed": "High Closing Velocity",
    "distance": "Insufficient Gap",
    "max_decel": "Hard Braking",
    "lateral_closing": "Lateral Cut-in Motion",
    "rel_speed": "Large Speed Difference",
    "heading_diff": "Conflicting Headings",
    "speed_max": "High Approach Speed",
    "abs_lat": "Lateral Offset",
    "density": "Traffic Density",
    "in_zone": "Junction / Merge Zone",
    "ttc_obb_capped": "Oriented Bounding-Box TTC",
    "drac": "Required Deceleration (DRAC)",
    "psd": "Stopping Distance Margin (PSD)",
    "vru_involved": "Vulnerable Road User Involvement",
    "dttc_dt": "TTC Closure Rate",
    "accel_min": "Peak Braking Intensity",
    "closing_trend": "Closure Acceleration",
}


class _UploadTooLargeError(Exception):
    """Raised when a streamed upload exceeds MAX_UPLOAD_BYTES."""


def _store_job(job_id: str, data: dict[str, Any]) -> None:
    with _STATE_LOCK:
        JOBS[job_id] = data
        while len(JOBS) > MAX_MEMORY_JOBS:
            victim = next(
                (k for k, v in JOBS.items() if k != job_id and v.get("status") != "processing"),
                next((k for k in JOBS if k != job_id), None),
            )
            if victim is None:
                break
            JOBS.pop(victim, None)
    try:
        db_upsert_job(job_id, data)
    except Exception:
        pass


def _update_job(job_id: str, **fields: Any) -> None:
    with _STATE_LOCK:
        cur = JOBS.get(job_id)
        if cur is None:
            JOBS[job_id] = {"job_id": job_id, **fields}
        else:
            cur.update(fields)
        snap = dict(JOBS[job_id])
    try:
        if fields.get("status") in ("completed", "failed") or int(fields.get("progress", 0)) in (5, 14, 58, 70, 76, 100):
            db_upsert_job(job_id, snap)
    except Exception:
        pass


def _cache_report(job_id: str, report: dict[str, Any]) -> None:
    with _STATE_LOCK:
        REPORTS[job_id] = report
        while len(REPORTS) > MAX_MEMORY_JOBS:
            oldest = next((k for k in REPORTS if k != job_id), None)
            if oldest is None:
                break
            REPORTS.pop(oldest, None)


def _store_report(job_id: str, report: dict[str, Any]) -> None:
    _cache_report(job_id, report)
    try:
        db_save_report(report)
    except Exception:
        pass


def _prune_raw_uploads() -> None:
    """Remove partial uploads left behind by interrupted requests (older than 1 h).

    Finished videos are never deleted here: the folder may hold files the app did not create.
    """
    upload_dir = ROOT / UPLOAD_DIR
    if not upload_dir.is_dir():
        return
    now = time.time()
    for p in upload_dir.glob(".tmp_*.part"):
        try:
            if p.is_file() and (now - p.stat().st_mtime) > STALE_PART_AGE_S:
                p.unlink(missing_ok=True)
        except OSError:
            pass


def _forget(job_id: str) -> None:
    with _STATE_LOCK:
        JOBS.pop(job_id, None)
        REPORTS.pop(job_id, None)


def _apply_retention() -> None:
    """Run the configured retention policy, which is off unless an environment variable switches it on."""
    try:
        removed = apply_policy(ROOT)
        if any(removed.values()):
            _LOG.info("retention policy removed %s", removed)
            with _STATE_LOCK:
                JOBS.clear()
                REPORTS.clear()
    except Exception:
        _LOG.exception("retention sweep failed")


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 of a file using a bounded 1 MB streaming buffer."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _new_job_id(prefix: str = "video") -> str:
    """Unique even for two uploads in the same second."""
    return f"{prefix}_{int(time.time())}_{uuid.uuid4().hex[:6]}"


def _analysis_job_id(requested: str) -> str:
    """Reuse the requested id only while it has no finished report, so results are never overwritten."""
    job_id = "".join(c for c in requested if c.isalnum() or c in "_-")
    if not job_id or _get_report(job_id) is not None:
        return _new_job_id("job")
    return job_id


def _safe_child(base: Path, rel: str) -> Path | None:
    """base / rel, or None if rel escapes base (path traversal) or is empty."""
    if not rel:
        return None
    try:
        base_r = base.resolve()
        cand = (base_r / rel).resolve()
        cand.relative_to(base_r)
    except (ValueError, OSError):
        return None
    return cand


def run_pipeline_worker(
    job_id: str,
    video_path: str,
    calib_path: str | None = None,
    mode: str = "fast",
    tripwires: list[dict] | None = None,
    speed_limit_kmh: float = 50.0,
    camera_id: str = "",
    intersection_id: str = "",
):
    """Background worker that runs the full 8-stage video analysis pipeline."""
    t_start = time.time()
    try:
        _store_job(job_id, {
            "status": "processing",
            "progress": 8,
            "step": "Inspecting video stream metadata...",
            "stage": "ingest",
            "elapsed_s": 0.0,
            "job_id": job_id,
            "camera_id": str(camera_id or ""),
            "intersection_id": str(intersection_id or ""),
            "video_filename": Path(video_path).name,
            "video_path": _public_path(video_path),
            "mode": str(mode or "balanced"),
        })

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        cap.release()

        warnings: list[str] = []
        model_p, _ = resolve_risk_model(default=ROOT / "models/risk/gbm.joblib")
        if not model_p.exists():
            raise FileNotFoundError(f"Risk model {model_p.name} is missing (models are not in git). "
                                    "Train it first: python scripts/train_risk.py --label label_ssm")
        mismatch = model_metadata_mismatch(model_p)
        if mismatch:
            warnings.append(mismatch)

        # 1. Run SOTA Multi-Scale Detection & Tracking via shared profile spec
        spec = resolve_profile_spec(str(mode or "balanced").lower())
        profile = spec["profile"]
        det_weights = spec["weights"]
        det_name = spec["model_label"]
        trk_algo = spec["tracker_label"]
        trk_cfg = spec["tracker"]
        imgsz = int(spec["imgsz"])
        multiscale = bool(spec["multiscale"])
        conf_thr = float(spec["conf"])
        vid_stride = max(1, int(fps // 30.0)) if (profile == "fast" and fps > 55.0) else 1

        _update_job(
            job_id,
            progress=14,
            stage="detect",
            step=f"Loading {det_name} + {trk_algo} ({w}x{h} @ {fps:.0f} fps, {imgsz}px{' horizon-zoom' if multiscale else ''})...",
            elapsed_s=round(time.time() - t_start, 1),
        )

        def on_detect_progress(cur_f: int, tot_f: int):
            frac = min(1.0, cur_f / max(tot_f, 1))
            _update_job(
                job_id,
                progress=15 + int(frac * 40),
                step=f"Detecting & tracking road users [{det_name}+{trk_algo}] (frame {cur_f} / {tot_f})...",
                elapsed_s=round(time.time() - t_start, 1),
            )

        detector = f"{det_name}+{trk_algo} ({profile})"
        try:
            yolo_model = _get_yolo(det_weights)
            tracks, _ = track_video(
                video_path, scene_id=job_id, weights=det_weights, conf=conf_thr, tracker=trk_cfg,
                imgsz=imgsz, vid_stride=vid_stride, model=yolo_model,
                densify=True, progress_cb=on_detect_progress, multiscale=multiscale,
            )
        except Exception as exc:
            # a failed detector must fail the job: an empty result would be rated SAFE
            raise RuntimeError(f"YOLO detection failed ({type(exc).__name__}: {exc}).") from exc

        if tracks.empty:
            _note_no_road_users(warnings)

        # 2. Camera Homography & Trajectory Smoothing
        _update_job(
            job_id,
            progress=58,
            stage="project",
            step="Projecting camera pixels to ground-plane metres...",
            elapsed_s=round(time.time() - t_start, 1),
        )

        active_area = None
        zone = None
        has_calib = bool(calib_path and Path(calib_path).exists())
        auto_calibrated = False
        if has_calib:
            H = load_homography(calib_path)       # calibrated on full-frame pixels: keep them
            try:
                calib_data = json.loads(Path(calib_path).read_text(encoding="utf-8"))
                zone = calib_data.get("zone_world")
                if zone is None and isinstance(calib_data.get("zone_pts"), list) and len(calib_data["zone_pts"]) >= 3:
                    zone = np.round(pixels_to_metres(H, calib_data["zone_pts"]), 3).tolist()
                if not tripwires and isinstance(calib_data.get("tripwires"), list):
                    tripwires = calib_data.get("tripwires")
            except Exception:
                zone = None
        else:
            # black bars (common in re-shared clips) are not part of the road view
            active_area = detect_active_area(video_path)
            aw, ah = (active_area[2] - active_area[0], active_area[3] - active_area[1]) if active_area else (w, h)
            calib_tracks = tracks
            if active_area is not None and not tracks.empty:
                calib_tracks = tracks.copy()
                calib_tracks[["x1", "x2"]] = (calib_tracks[["x1", "x2"]] - active_area[0]).clip(0, aw)
                calib_tracks[["y1", "y2"]] = (calib_tracks[["y1", "y2"]] - active_area[1]).clip(0, ah)
            calib_tracks_clean, _ = filter_ego_tracks(calib_tracks, aw, ah) if not calib_tracks.empty else (calib_tracks, set())
            H = auto_estimate_homography(video_path, calib_tracks_clean, aw, ah, active_area=active_area)
            H_def = default_homography(aw, ah)
            auto_calibrated = bool(H is not None and H_def is not None and not np.allclose(H, H_def, atol=1e-4))
            if auto_calibrated:
                warnings.append("No camera calibration supplied: vanishing-point pinhole perspective auto-calibration "
                                "applied, assuming a lens focal length of 0.78 x image width (distances and "
                                "speeds are approximate).")
            else:
                warnings.append("No camera calibration supplied: a generic road perspective was assumed, so "
                                "distances and speeds are approximate.")

        calibration_mode = ("manual_4pt_homography" if has_calib
                            else "auto_vp_pinhole" if auto_calibrated else "default_perspective")
        motion_info: dict[str, Any] = {"calibration_mode": calibration_mode}
        traj = tracks_to_trajectories(
            tracks, H, fps, video_path=video_path, frame_dims=(w, h), info=motion_info,
            active_area=active_area, auto_scale=(not has_calib and not auto_calibrated),
        )
        motion_info["auto_calibrated"] = auto_calibrated
        warnings.extend(motion_info.get("warnings", []))
        if traj.empty:
            traj = pd.DataFrame(columns=TRAJ_COLUMNS)
            warnings.append("No vehicle was tracked long enough (>= 0.5 s) inside the analysable road area.")
        traj["scene_id"] = job_id
        if not zone and not traj.empty:
            warnings.append("No conflict zone was drawn, so it is inferred from crossing paths. The risk model was "
                            "trained on simulated junctions, where the zone was the junction outline and traffic "
                            "density was usually far higher than in a video, so read its scores with care.")

        # 3. Risk Scoring, TreeSHAP & Counterfactuals (cached scorer & explainer)
        _update_job(
            job_id,
            progress=70,
            stage="score",
            step="Computing calibrated ML risk, SHAP causes & counterfactuals...",
            elapsed_s=round(time.time() - t_start, 1),
        )

        out_dir = ROOT / "outputs" / job_id
        out_dir.mkdir(parents=True, exist_ok=True)

        scorer = _get_scorer()
        explainer = _get_explainer()
        pairs, events = analyse(
            traj, str(model_p), str(out_dir), zone=zone,
            event_threshold=tier_thresholds()["medium"],
            n_counterfactuals=3, compute_min_cut=False,
            scorer=scorer, explainer=explainer,
        )

        # 4. Render Annotated Video with Multi-Vehicle Risk & Speed HUD
        _update_job(
            job_id,
            progress=76,
            stage="render",
            step="Encoding annotated HD H.264 video with risk HUD...",
            elapsed_s=round(time.time() - t_start, 1),
        )

        def on_render_progress(cur_f: int, tot_f: int):
            frac = min(1.0, cur_f / max(tot_f, 1))
            _update_job(
                job_id,
                progress=76 + int(frac * 20),
                step=f"Rendering annotated HUD video (frame {cur_f} / {tot_f})...",
                elapsed_s=round(time.time() - t_start, 1),
            )

        annotated_mp4 = out_dir / "annotated.mp4"
        try:
            render_video(
                video_path, tracks, events, str(annotated_mp4),
                traj=traj, pairs=pairs, max_width=1280, progress_cb=on_render_progress, H=H,
            )
        except Exception as exc:
            _LOG.exception("unhandled error")
            warnings.append(f"Annotated video rendering failed ({safe_error_message(exc, type(exc).__name__)}); showing the original footage.")
            shutil.copyfile(video_path, annotated_mp4)

        # 5. Build & Persist Final Report (before flagging completion, so /api/report never 404s or loses state)
        cf_path = out_dir / "counterfactuals.csv"
        cf = pd.read_csv(cf_path) if cf_path.exists() else pd.DataFrame()
        report = _build_report_dict(
            job_id, video_path, events, pairs, traj, fps,
            counterfactuals=cf, warnings=warnings, motion_info=motion_info,
            detector=detector, zone=zone, tripwires=tripwires, speed_limit_kmh=speed_limit_kmh,
            camera_id=camera_id, intersection_id=intersection_id,
        )
        report["analysis_seconds"] = round(time.time() - t_start, 2)
        report.update(_risk_model_used(scorer))
        (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        _store_report(job_id, report)
        _update_job(
            job_id,
            progress=100,
            stage="done",
            step="Analysis completed!",
            elapsed_s=report["analysis_seconds"],
            warnings=warnings,
            report_path=f"outputs/{job_id}/report.json",
            status="completed",
        )

    except Exception as exc:
        _LOG.exception("unhandled error")
        _store_job(job_id, {
            "status": "failed",
            "progress": 100,
            "stage": "failed",
            "step": f"Error during analysis: {safe_error_message(exc, 'see the server log')}",
            "elapsed_s": round(time.time() - t_start, 1),
            "error": safe_error_message(exc, "Analysis failed; see the server log"),
        })
    finally:
        _prune_raw_uploads()
        _apply_retention()


def _label(tid: int) -> str:
    return "Host Vehicle" if tid == EGO_TRACK_ID else f"#{tid}"


def _get_report(job_id: str) -> dict[str, Any] | None:
    found = _stored_report(job_id)
    return None if found is None else without_unassessed_scores(found)


def _stored_report(job_id: str) -> dict[str, Any] | None:
    safe_id = "".join(c for c in str(job_id) if c.isalnum() or c in "_-")
    with _STATE_LOCK:
        for key in (job_id, safe_id):       # aliases resolve to the sanitised key and add no entry
            if key in REPORTS:
                return REPORTS[key]
    if not safe_id:
        return None
    try:
        db_rep = db_get_report(safe_id)
        if db_rep is not None:
            _cache_report(safe_id, db_rep)
            return db_rep
    except Exception:
        pass
    cand = _safe_child(ROOT / "outputs", f"{safe_id}/report.json")
    if cand is not None and cand.is_file():
        try:
            rep = json.loads(cand.read_text(encoding="utf-8"))
            _store_report(job_id, rep)
            return rep
        except (OSError, ValueError):
            return None
    return None


def _get_scorer() -> MLScorer | None:
    global _CACHED_SCORER
    model_p, expected = resolve_risk_model(default=ROOT / "models/risk/gbm.joblib")
    if not model_p.is_file():
        return None
    key = (str(model_p), expected, model_p.stat().st_mtime_ns)     # changes on activation or a changed file
    with _SCORER_LOCK:
        if _CACHED_SCORER is None or _CACHED_SCORER[0] != key:
            sc = MLScorer.load(model_p, expected_sha256=expected)
            ex = RiskExplainer(sc.model)
            _CACHED_SCORER = (key, sc, ex)
        return _CACHED_SCORER[1]


def _risk_model_used(scorer) -> dict[str, Any]:
    """Which model file produced the scores, for reports and predictions."""
    sha = getattr(scorer, "sha256", None)
    return {"risk_model": {"file": scorer.path.name, "sha256": sha}} if isinstance(sha, str) else {}


def _get_explainer() -> RiskExplainer | None:
    _get_scorer()
    with _SCORER_LOCK:
        return _CACHED_SCORER[2] if _CACHED_SCORER is not None else None


def _get_yolo(weights_path: str, claim: bool = True):
    """Return a thread-isolated YOLO instance so concurrent workers never mutate shared predictor state."""
    key = str(Path(weights_path).resolve())
    tl_cache: dict[str, Any] | None = getattr(_YOLO_THREAD_LOCAL, "models", None)
    if tl_cache is None:
        tl_cache = {}
        _YOLO_THREAD_LOCAL.models = tl_cache
    if key in tl_cache:
        return tl_cache[key]
    if not claim:                       # prewarm: cache the model without binding it to this thread
        with _YOLO_LOCK:
            if key in _CACHED_YOLO:
                return _CACHED_YOLO[key]
        from ultralytics import YOLO

        require_local_weights(weights_path)
        verify_weights(weights_path)
        model = YOLO(weights_path)
        with _YOLO_LOCK:
            return _CACHED_YOLO.setdefault(key, model)

    with _YOLO_LOCK:
        # First thread claiming a prewarmed/cached model binds it to its own thread-local cache
        if key in _CACHED_YOLO and key not in _YOLO_IN_USE:
            model = _CACHED_YOLO[key]
            _YOLO_IN_USE.add(key)
            tl_cache[key] = model
            return model

    from ultralytics import YOLO

    require_local_weights(weights_path)
    verify_weights(weights_path)
    model = YOLO(weights_path)
    tl_cache[key] = model
    with _YOLO_LOCK:
        if key not in _CACHED_YOLO:
            _CACHED_YOLO[key] = model
            _YOLO_IN_USE.add(key)
    return model


def _audit_counts(rep: dict[str, Any]) -> dict[str, int | None]:
    """Road users and events by tier for the audit list; None where the report does not say."""
    events = rep.get("events")
    judged = isinstance(events, list) and rep.get("overall_rating") != "NOT EVALUATED"
    tiers = [str(e.get("risk_level", "")).upper() for e in events] if judged else []
    return {
        "vehicles_analyzed": rep.get("vehicles_analyzed"),
        "high_risk_conflicts": tiers.count("HIGH") if judged else None,
        "medium_risk_conflicts": tiers.count("MEDIUM") if judged else None,
    }


def _list_recent_jobs(limit: int = 12) -> list[dict[str, Any]]:
    """Collect active in-memory jobs plus disk-persisted video audit reports from outputs/*/report.json."""
    items: dict[str, dict[str, Any]] = {}
    out_root = ROOT / "outputs"
    if out_root.is_dir():
        for rep_file in sorted(out_root.glob("*/report.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                rep = without_unassessed_scores(json.loads(rep_file.read_text(encoding="utf-8")))
                jid = str(rep.get("job_id") or rep_file.parent.name)
                items[jid] = {
                    "job_id": jid,
                    "status": "completed",
                    "video_filename": rep.get("video_filename", jid),
                    "accident_probability": rep.get("accident_probability"),
                    "overall_rating": rep.get("overall_rating"),
                    "assessment": assessment_of(rep),
                    "total_conflicts": rep.get("total_conflicts", 0),
                    **_audit_counts(rep),
                    "video_duration_s": rep.get("video_duration_s", 0.0),
                    "analysis_seconds": rep.get("analysis_seconds"),
                    "mtime": rep_file.stat().st_mtime,
                }
            except (OSError, ValueError):
                continue
            if len(items) >= limit:
                break
    with _STATE_LOCK:
        jobs_snap = list(JOBS.items())
    for jid, st in jobs_snap:
        if jid not in items:
            items[jid] = {
                "job_id": jid,
                "status": st.get("status", "processing"),
                "progress": st.get("progress", 0),
                "step": st.get("step", ""),
                "mtime": time.time(),
            }
    return sorted(items.values(), key=lambda x: x.get("mtime", 0), reverse=True)[:limit]


def _predict_sandbox(payload: dict[str, Any]) -> dict[str, Any]:
    """Run real pairwise feature extraction, MLScorer / rule_score, and TreeSHAP for the Model Sandbox."""
    dist = float(np.clip(payload.get("dist", 10.0), 1.0, 120.0))
    s1 = float(np.clip(payload.get("v1", 50.0), 0.0, 200.0)) / 3.6
    s2 = float(np.clip(payload.get("v2", 50.0), 0.0, 200.0)) / 3.6
    angle_deg = float(np.clip(payload.get("angleDeg", 0.0), 0.0, 180.0))
    decel = float(np.clip(payload.get("decel", 0.0), 0.0, 12.0))
    in_zone = bool(payload.get("inZone", False))
    density_key = str(payload.get("density", "med"))
    density_val = {"low": 8.0, "med": 35.0, "high": 75.0}.get(density_key, 35.0)
    cls1 = str(payload.get("cls1") or "car")
    cls2 = str(payload.get("cls2") or "car")

    rad = np.deg2rad(angle_deg)
    lat_override = payload.get("latOffset")
    if lat_override is not None:
        lat = float(lat_override)
        x2 = float(np.sqrt(max(dist**2 - lat**2, 0.25)))
        y2 = lat
        vx2 = s2 * np.cos(rad)
        vy2 = -s2 * np.sin(rad) if lat >= 0 else s2 * np.sin(rad)
    elif angle_deg < 45.0:
        lat = 2.2 if angle_deg > 20.0 else 0.0
        x2 = float(np.sqrt(max(dist**2 - lat**2, 0.25)))
        y2 = lat
        vx2 = s2 * np.cos(rad)
        vy2 = -s2 * np.sin(rad)
    elif angle_deg <= 135.0:
        # Place Vehicle 2 on a converging intersection approach from -Y toward +Y
        x2 = dist * float(np.cos(rad * 0.5))
        y2 = -dist * float(np.sin(rad * 0.5))
        vx2 = s2 * float(np.cos(rad))
        vy2 = s2 * float(np.sin(rad))
    else:
        x2 = dist
        y2 = 0.0
        vx2 = s2 * float(np.cos(rad))
        vy2 = s2 * float(np.sin(rad))

    heading2 = float(np.arctan2(vy2, vx2)) if s2 > 0.1 else float(rad)
    traj = pd.DataFrame([
        {
            "scene_id": "sandbox", "frame": 0, "t": 0.0, "track_id": 1, "cls": cls1,
            "x": 0.0, "y": 0.0, "vx": s1, "vy": 0.0, "speed": s1, "accel": -decel, "heading": 0.0,
        },
        {
            "scene_id": "sandbox", "frame": 0, "t": 0.0, "track_id": 2, "cls": cls2,
            "x": x2, "y": y2, "vx": vx2, "vy": vy2, "speed": s2, "accel": 0.0, "heading": heading2,
        },
    ])
    pairs = build_pairs(traj, max_dist=150.0)
    zone_poly = [(-100.0, -100.0), (100.0, -100.0), (100.0, 100.0), (-100.0, 100.0)] if in_zone else None
    feats = enrich_safety_indicators(add_features(pairs, zone_polygon=zone_poly))
    feats["density"] = density_val

    scorer = _get_scorer()
    explainer = _get_explainer()
    if scorer is not None:
        raw_ml = scorer.score(feats)
        raw_model_score = float(raw_ml[0])
        risk_val = float(kinematic_adjust(feats, raw_ml)[0])
        contrib_df, _ = full_contributions(scorer.model, feats, explainer=explainer)
        contrib = contrib_df.iloc[0]
        raw_factors = {FEATURE_LABELS.get(k, k): round(float(v), 3) for k, v in contrib.items()}
        model_source = "ml_gbm"
    else:
        raw_rule = rule_score(feats)
        raw_model_score = float(raw_rule.iloc[0])
        risk_val = float(kinematic_adjust(feats, raw_rule)[0])
        rc = rule_components(feats).iloc[0]
        rc_map = {"ttc": "ttc_capped", "closing": "closing_speed", "distance": "distance",
                  "braking": "max_decel", "lateral": "lateral_closing"}
        raw_factors = {FEATURE_LABELS.get(rc_map[k], k): round(float(v * 100), 1) for k, v in rc.items()}
        model_source = "rule_fallback"

    feats["risk"] = risk_val
    th = tier_thresholds()
    level = risk_tier(risk_val)
    ctype = str(classify(feats, risk_col="risk", risk_threshold=th["low"]).iloc[0])
    type_pretty = {
        "safe": "Safe / Free flow",
        "rear_end": "Rear-end",
        "unsafe_lane_merge": "Unsafe lane merge",
        "crossing": "Crossing / Intersection",
        "head_on": "Head-on",
        "vru_crossing": "VRU Crossing",
        "vru_side_conflict": "VRU Side Conflict",
        "vru_right_hook": "VRU Right Hook",
        "vru_merge": "VRU Merge",
        "vru_rear_end": "VRU Rear-end",
        "vru_head_on": "VRU Head-on",
    }.get(ctype, ctype.replace("_", " ").title())

    row = feats.iloc[0]
    ttc_val = float(row["ttc"])
    t2d_val = float(row["ttc_2d"])
    t_obb_val = float(row["ttc_obb"]) if "ttc_obb" in row else np.inf
    mttc_val = float(row["mttc"]) if "mttc" in row else np.inf
    psd_val = float(row["psd"]) if "psd" in row else 99.0
    dv_val = float(row["delta_v_kmh"]) if "delta_v_kmh" in row else 0.0

    cp_m = float(get("risk", "video_gate", "close_pass_m", default=4.0))
    cp_s = float(get("risk", "video_gate", "close_pass_s", default=1.5))
    cp_v = float(get("risk", "video_gate", "close_pass_closing_mps", default=8.0))
    close_pass_hit = bool(
        float(row["miss_distance"]) < cp_m
        and float(row.get("t_closest", np.inf)) < cp_s
        and float(row["closing_speed"]) > cp_v
        and risk_val >= th["medium"]
    )
    kinematic_override = bool(abs(risk_val - raw_model_score) >= 1.5)

    return {
        **_risk_model_used(scorer),
        "riskScore": round(risk_val, 1),
        "rawModelScore": round(raw_model_score, 1),
        "kinematicOverride": kinematic_override,
        "level": level,
        "conflictType": type_pretty,
        "densityPairs": density_val,
        "ttc": round(ttc_val, 2) if np.isfinite(ttc_val) else None,
        "ttc2d": round(t2d_val, 2) if np.isfinite(t2d_val) else None,
        "ttcObb": round(t_obb_val, 2) if np.isfinite(t_obb_val) else None,
        "mttc": round(mttc_val, 2) if np.isfinite(mttc_val) else None,
        "drac": round(float(row["drac"]), 2),
        "psd": round(psd_val, 2) if np.isfinite(psd_val) else 99.0,
        "deltaV": round(dv_val, 1) if np.isfinite(dv_val) else 0.0,
        "missDistance": round(float(row["miss_distance"]), 2),
        "closingSpeed": round(float(row["closing_speed"]) * 3.6, 1),
        "closingSpeedMs": round(float(row["closing_speed"]), 2),
        "factors": raw_factors,
        "modelSource": model_source,
    }


def _primary_factors(events: pd.DataFrame, top_k: int = 3) -> list[dict[str, str]]:
    """Share of the positive SHAP attribution per feature, summed over the events (real model output)."""
    if events is None or not len(events) or "factors" not in events.columns:
        return []
    total: dict[str, float] = {}
    for fac in events["factors"]:
        if isinstance(fac, str):
            try:
                fac = json.loads(fac.replace("'", '"'))
            except ValueError:
                continue
        if not isinstance(fac, dict):
            continue
        for k, v in fac.items():
            if float(v) > 0:
                total[k] = total.get(k, 0.0) + float(v)
    s = sum(total.values())
    if s <= 0:
        return []
    ranked = sorted(total.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [{"factor": FEATURE_LABELS.get(k, k), "feature": k,
             "impact": f"{100 * v / s:.0f}% of SHAP risk attribution"} for k, v in ranked]


def _interventions(cf: pd.DataFrame | None, events: pd.DataFrame) -> list[dict[str, Any]]:
    """Counterfactual results for the riskiest event (slow down 20% / delay 1 s), as computed by the model."""
    if cf is None or not len(cf) or not len(events):
        return []
    top = str(events.sort_values("risk_peak", ascending=False).iloc[0].event_id)
    rows = cf[cf.event_id.astype(str) == top]
    names = {"slow_down": "Slow down by 20% from 2 s before", "delay": "Arrive 1 s later (yield)"}
    out = []
    for r in rows.itertuples():
        sec_created = bool(getattr(r, "secondary_risk_created", False))
        raw_max_sec = getattr(r, "max_secondary_risk", 0.0)
        try:
            max_sec = round(float(raw_max_sec), 1) if (raw_max_sec is not None and pd.notna(raw_max_sec) and np.isfinite(float(raw_max_sec))) else 0.0
        except (TypeError, ValueError):
            max_sec = 0.0
        out.append({
            "event_id": top,
            "vehicle": _label(int(r.vehicle)),
            "intervention": names.get(r.intervention, r.intervention),
            "risk_before": round(float(r.risk_before), 1),
            "risk_after": round(float(r.risk_after), 1),
            "reduction_pct": round(float(r.reduction_pct), 1),
            "secondary_risk_created": sec_created,
            "max_secondary_risk": max_sec,
        })
    return out


def _finite_opt(val: Any, dp: int = 2, cap: float | None = None) -> float | None:
    if val is None:
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v) or (cap is not None and v >= cap):
        return None
    return round(v, dp)


def _class_breakdown(traj: pd.DataFrame) -> dict[str, int]:
    if traj is None or not len(traj) or "track_id" not in traj.columns:
        return {}
    non_ego = traj[traj["track_id"] != EGO_TRACK_ID]
    if non_ego.empty or "cls" not in non_ego.columns:
        return {}
    per_tid = non_ego.groupby("track_id")["cls"].agg(lambda s: str(s.mode().iloc[0]) if len(s.mode()) else "car")
    counts = per_tid.value_counts().to_dict()
    return {str(k): int(v) for k, v in counts.items()}


def _track_cls_map(traj: pd.DataFrame) -> dict[int, str]:
    if traj is None or not len(traj) or "track_id" not in traj.columns or "cls" not in traj.columns:
        return {}
    per_tid = traj.groupby("track_id")["cls"].agg(lambda s: str(s.mode().iloc[0]) if len(s.mode()) else "car")
    return {int(k): str(v) for k, v in per_tid.items()}


def _build_timeline(pairs: pd.DataFrame, traj: pd.DataFrame, max_points: int = 120) -> list[dict[str, Any]]:
    """Build synchronized time-series strip chart samples (0.5s bins, capped for fast JSON)."""
    if pairs is None or not len(pairs) or "t" not in pairs.columns or "risk" not in pairs.columns:
        return []
    df = pairs.copy()
    t_min, t_max = float(df["t"].min()), float(df["t"].max())
    bin_w = max(0.2, (t_max - t_min) / max_points) if t_max > t_min else 0.5
    bin_w = max(0.5, round(bin_w * 2.0) / 2.0)
    df["t_bin"] = np.round(np.floor(df["t"] / bin_w) * bin_w, 2)
    out = []
    has_ttc = "ttc" in df.columns
    has_drac = "drac" in df.columns
    for tb, g in df.groupby("t_bin"):
        r_max = float(g["risk"].max())
        ttc_vals = g.loc[np.isfinite(g["ttc"]), "ttc"] if has_ttc else pd.Series(dtype=float)
        ttc_min = float(ttc_vals.min()) if len(ttc_vals) else None
        drac_max = float(g["drac"].max()) if has_drac else 0.0
        out.append({
            "t": round(float(tb), 2),
            "risk": round(r_max, 1),
            "min_ttc": round(min(ttc_min, 10.0), 2) if ttc_min is not None else None,
            "max_drac": round(drac_max, 2),
        })
    return sorted(out, key=lambda x: x["t"])


def _build_bev_map(traj: pd.DataFrame, events: pd.DataFrame, pairs: pd.DataFrame, zone: Any = None) -> dict[str, Any]:
    """Extract lightweight Bird's-Eye-View world trajectories & peak conflict pins for interactive map."""
    if traj is None or not len(traj) or not {"x", "y", "track_id"} <= set(traj.columns):
        return {"tracks": [], "pins": [], "zone": zone}

    risk_by_tid: dict[int, float] = {}
    if pairs is not None and len(pairs) and {"track_id_a", "track_id_b", "risk"} <= set(pairs.columns):
        for col in ("track_id_a", "track_id_b"):
            for tid, val in pairs.groupby(col)["risk"].max().items():
                tid_i = int(tid)
                risk_by_tid[tid_i] = max(risk_by_tid.get(tid_i, 0.0), float(val))

    cls_map = _track_cls_map(traj)
    tracks_out = []
    for tid, grp in traj.sort_values("t").groupby("track_id"):
        tid_i = int(tid)
        pts = grp[["x", "y"]].to_numpy(dtype=float)
        step = max(1, len(pts) // 45)
        sampled = [[round(float(x), 2), round(float(y), 2)] for x, y in pts[::step]]
        ts = grp["t"].to_numpy(dtype=float)
        times = [round(float(t), 2) for t in ts[::step]]
        if len(pts) > 1 and sampled[-1] != [round(float(pts[-1, 0]), 2), round(float(pts[-1, 1]), 2)]:
            sampled.append([round(float(pts[-1, 0]), 2), round(float(pts[-1, 1]), 2)])
            times.append(round(float(ts[-1]), 2))
        tracks_out.append({
            "id": tid_i,
            "label": _label(tid_i),
            "cls": "ego_vehicle" if tid_i == EGO_TRACK_ID else cls_map.get(tid_i, "car"),
            "is_ego": tid_i == EGO_TRACK_ID,
            "peak_risk": round(risk_by_tid.get(tid_i, 0.0), 1),
            "points": sampled,
            "times": times,
        })

    pins = []
    if events is not None and len(events) and {"x_a", "y_a", "x_b", "y_b"} <= set(events.columns):
        for r in events.iterrows():
            _, ev = r
            xa, ya, xb, yb = ev.get("x_a"), ev.get("y_a"), ev.get("x_b"), ev.get("y_b")
            if all(v is not None and pd.notna(v) and np.isfinite(v) for v in (xa, ya, xb, yb)):
                pins.append({
                    "t": round(float(ev["t_peak"]), 2),
                    "x": round(float(0.5 * (xa + xb)), 2),
                    "y": round(float(0.5 * (ya + yb)), 2),
                    "risk": round(float(ev["risk_peak"]), 1),
                    "level": str(ev.get("risk_level", "medium")).lower(),
                    "type": str(ev.get("conflict_type", "near_miss")).replace("_", " ").title(),
                    "label": f"{_label(int(ev['track_id_a']))} vs {_label(int(ev['track_id_b']))}",
                })
    return {"tracks": tracks_out[:40], "pins": pins, "zone": zone}


def _synthesize_short_spike_event(
    job_id: str,
    pairs: pd.DataFrame,
    th: dict[str, float],
    cls_map: dict[int, str],
) -> pd.DataFrame:
    """Synthesize a 1-row event from the peak risky pair when duration < min_steps, with full SHAP/override parity."""
    synth = pairs.sort_values("risk", ascending=False).iloc[[0]].copy().reset_index(drop=True)
    if "psd" not in synth.columns or "delta_v_kmh" not in synth.columns:
        synth = enrich_safety_indicators(synth)

    row0 = synth.iloc[0]
    tid_a = int(row0["track_id_a"])
    tid_b = int(row0["track_id_b"])
    if "cls_a" not in synth.columns:
        synth["cls_a"] = cls_map.get(tid_a, "ego_vehicle" if tid_a == EGO_TRACK_ID else "car")
    if "cls_b" not in synth.columns:
        synth["cls_b"] = cls_map.get(tid_b, "ego_vehicle" if tid_b == EGO_TRACK_ID else "car")

    t_peak = float(row0["t"]) if "t" in synth.columns and pd.notna(row0["t"]) else 0.0
    risk_peak = float(row0["risk"])
    synth["event_id"] = f"{job_id}_peak"
    synth["scene_id"] = str(row0["scene_id"]) if "scene_id" in synth.columns and pd.notna(row0["scene_id"]) else job_id
    synth["pair_id"] = str(row0["pair_id"]) if "pair_id" in synth.columns and pd.notna(row0["pair_id"]) else f"{tid_a}_{tid_b}"
    synth["t_peak"] = t_peak
    synth["t_start"] = t_peak
    synth["t_end"] = t_peak
    synth["risk_peak"] = risk_peak
    synth["risk_level"] = risk_tier(risk_peak)
    synth["min_ttc"] = float(row0["ttc"]) if "ttc" in synth.columns and pd.notna(row0["ttc"]) else float("inf")

    cls_in = synth.copy()
    for col in ("heading_diff", "abs_lat", "lateral_closing"):
        if col not in cls_in.columns:
            cls_in[col] = 0.0
    synth["conflict_type"] = classify(cls_in, risk_col="risk_peak", risk_threshold=th["medium"]).astype(str)
    synth["subtype"] = classify_subtype(cls_in, risk_col="risk_peak", risk_threshold=th["medium"]).astype(str)

    explainer = _get_explainer()
    if explainer is not None:
        expl = explainer.explain(synth)
        if not expl.empty:
            drop_cols = [c for c in ("primary_factor", "factors", "summary", "kinematic_override") if c in synth.columns]
            if drop_cols:
                synth = synth.drop(columns=drop_cols)
            synth = synth.merge(expl, on="event_id")
            return synth

    X_fb = ensure_feature_columns(synth, FEATURES)
    rc = rule_components(X_fb).iloc[0]
    rc_map = {
        "ttc": "ttc_capped",
        "closing": "closing_speed",
        "distance": "distance",
        "braking": "max_decel",
        "lateral": "lateral_closing",
    }
    fac = {rc_map[k]: round(float(v), 3) for k, v in rc.items() if float(v) > 0}
    rm_val = float(row0["risk_model"]) if "risk_model" in synth.columns and pd.notna(row0["risk_model"]) else None
    boost = (risk_peak - rm_val) if rm_val is not None else 0.0
    override = bool(rm_val is not None and boost >= 5.0)
    reason_str = (
        _kinematic_override_reason(synth.iloc[0], boost, rm_val)
        if override
        else "Brief risky moment: rapid closing proximity and tight clearance."
    )
    synth["primary_factor"] = "kinematic_override" if override else (max(fac, key=fac.get) if fac else "")
    synth["factors"] = [fac]
    synth["kinematic_override"] = override
    synth["summary"] = (
        f"{str(synth.iloc[0]['risk_level']).capitalize()} risk {risk_peak:.0f}% "
        f"({str(synth.iloc[0]['conflict_type']).replace('_', ' ')}): {reason_str}"
    )
    return synth


def _build_report_dict(
    job_id: str,
    video_path: str,
    events: pd.DataFrame,
    pairs: pd.DataFrame,
    traj: pd.DataFrame,
    fps: float,
    counterfactuals: pd.DataFrame | None = None,
    warnings: list[str] | None = None,
    motion_info: dict[str, Any] | None = None,
    detector: str = "yolo26s+botsort",
    zone: Any = None,
    tripwires: list[dict] | None = None,
    speed_limit_kmh: float = 50.0,
    record_history: bool = True,
    camera_id: str = "",
    intersection_id: str = "",
) -> dict[str, Any]:
    """Format analysis outputs into the report the web UI and the exports read."""
    th = tier_thresholds()
    motion_info = motion_info or {}
    cls_map = _track_cls_map(traj)
    n_events = len(events) if events is not None else 0
    if n_events:
        peak_risk = float(events.risk_peak.max())
    elif len(pairs) and "risk" in pairs.columns and len(pairs["risk"]):
        peak_risk = float(pairs["risk"].max())
    else:
        peak_risk = 0.0

    # Short-spike parity: synthesize a 1-row event so classify/SHAP/override/EVT/analytics populate consistently
    if n_events == 0 and len(pairs) and "risk" in pairs.columns and peak_risk >= th["medium"]:
        events = _synthesize_short_spike_event(job_id, pairs, th, cls_map)
        n_events = len(events)

    level = "SAFE"
    if peak_risk >= th["high"]:
        level = "HIGH RISK"
    elif peak_risk >= th["medium"]:
        level = "MEDIUM RISK"
    elif peak_risk >= th["low"]:
        level = "LOW RISK"

    road_users = traj[traj.track_id != EGO_TRACK_ID].track_id.nunique() if len(traj) else 0
    assessment = assess(road_users, pairs, n_events)
    if assessment["status"] == "not_evaluated":
        level, peak_risk = NOT_EVALUATED, None

    event_list = []
    if n_events:
        for r in events.sort_values("risk_peak", ascending=False).itertuples():
            tid_a = int(r.track_id_a)
            tid_b = int(r.track_id_b)
            tid_a_name, tid_b_name = _label(tid_a), _label(tid_b)
            ca = cls_map.get(tid_a, "ego_vehicle" if tid_a == EGO_TRACK_ID else "car")
            cb = cls_map.get(tid_b, "ego_vehicle" if tid_b == EGO_TRACK_ID else "car")
            raw_ctype = str(getattr(r, "conflict_type", "near_miss"))
            raw_subtype = str(getattr(r, "subtype", raw_ctype))
            rm_attr = getattr(r, "risk_model", None)
            try:
                boost_override = bool(
                    rm_attr is not None
                    and pd.notna(rm_attr)
                    and (float(r.risk_peak) - float(rm_attr)) >= 5.0
                )
            except (TypeError, ValueError):
                boost_override = False
            kin_override = bool(getattr(r, "kinematic_override", False) or boost_override)
            inst_ttc_raw = getattr(r, "ttc", getattr(r, "ttc_2d", getattr(r, "min_ttc", None)))
            inst_ttc_val = _finite_opt(inst_ttc_raw, 2, cap=10.0)
            min_ttc_val = _finite_opt(r.min_ttc, 2, cap=10.0)
            dist_sig = _finite_opt(getattr(r, "distance_sigma_m", None), 2)
            pair_conf = _finite_opt(getattr(r, "pair_confidence", None), 2)
            pair_val = str(getattr(r, "pair_validity", "valid"))
            event_list.append({
                "event_id": str(r.event_id),
                "track_a": tid_a,
                "track_b": tid_b,
                "track_a_label": tid_a_name,
                "track_b_label": tid_b_name,
                "track_a_cls": ca,
                "track_b_cls": cb,
                "vru_involved": bool(getattr(r, "vru_involved", False) or ca in ("person", "bicycle", "motorcycle") or cb in ("person", "bicycle", "motorcycle")),
                "time_s": round(float(r.t_peak), 2),
                "t_start": round(float(getattr(r, "t_start", r.t_peak)), 2),
                "t_end": round(float(getattr(r, "t_end", r.t_peak)), 2),
                "risk_score": round(float(r.risk_peak), 1),
                "risk_level": str(r.risk_level).upper(),
                "min_ttc": min_ttc_val,
                "instantaneous_ttc": inst_ttc_val if inst_ttc_val is not None else min_ttc_val,
                "ttc_obb": _finite_opt(getattr(r, "ttc_obb", None), 2, cap=10.0),
                "mttc": _finite_opt(getattr(r, "mttc", None), 2, cap=10.0),
                "drac": _finite_opt(getattr(r, "drac", None), 2),
                "psd": _finite_opt(getattr(r, "psd", None), 2, cap=90.0),
                "delta_v_kmh": _finite_opt(getattr(r, "delta_v_kmh", None), 1),
                "distance_m": round(float(r.distance), 1),
                "closing_speed_kmh": round(abs(float(r.closing_speed)) * 3.6, 1),
                "confidence": pair_conf,
                "uncertainty_m": dist_sig,
                "validity": pair_val,
                "conflict_type": raw_ctype.replace("_", " ").title(),
                "subtype": raw_subtype,
                "kinematic_override": kin_override,
                "reason": str(getattr(r, "summary", "Dangerous closing proximity and insufficient time-to-collision.")),
            })

    vehicles = traj[traj.track_id != EGO_TRACK_ID].track_id.nunique() if len(traj) else 0
    dev_spec = get_device_spec()
    device_name = "cuda" if dev_spec.get("device") != "cpu" else "cpu"
    traffic_analytics = compute_traffic_analytics(
        traj,
        events=events,
        tripwires=tripwires,
        zone_world=zone,
        speed_limit_kmh=speed_limit_kmh,
        duration_s=_video_duration(video_path, fps),
    )
    traj_attrs = dict(getattr(traj, "attrs", {}) or {}) if traj is not None else {}
    cam_id_str = str(camera_id or "")
    int_id_str = str(intersection_id or "")
    base_report = {
        "job_id": job_id,
        "video_filename": Path(video_path).name,
        "camera_id": cam_id_str,
        "intersection_id": int_id_str,
        "data_provenance": {
            "source_type": "real_video",
            "is_synthetic": False,
            "job_id": job_id,
        },
        "accident_probability": None if peak_risk is None else round(peak_risk, 1),
        "surrogate_conflict_score": None if peak_risk is None else round(peak_risk, 1),
        "assessment": assessment,
        "score_semantics": "calibrated_surrogate_conflict_score",
        "overall_rating": level,
        "total_conflicts": n_events,
        "vehicles_analyzed": int(vehicles),
        "video_duration_s": round(_video_duration(video_path, fps), 1),
        "fps": round(float(fps), 2),
        "camera": motion_info.get("camera", "static"),
        "ego_motion": motion_info.get("ego_motion", "none"),
        "ego_speed_kmh": motion_info.get("ego_speed_kmh"),
        "ego_motion_confidence": motion_info.get("ego_motion_confidence", traj_attrs.get("ego_motion_confidence")),
        "depth_confidence": motion_info.get("depth_confidence", traj_attrs.get("depth_confidence")),
        "camera_stability": motion_info.get("camera_stability", traj_attrs.get("camera_stability")),
        # the report keeps its previous label for manual runs; the per-row status is in the trajectory
        "calibration_status": "manual_4pt_homography" if motion_info.get("calibration_mode") == "manual_4pt_homography" else None,
        "ground_plane_validity": motion_info.get("ground_plane_validity", traj_attrs.get("ground_plane_validity")),
        "parked_vehicles": len(motion_info.get("parked_tracks", [])),
        "auto_calibrated": bool(motion_info.get("auto_calibrated", False)),
        "calibration_mode": motion_info.get("calibration_mode"),
        "vfr": bool(motion_info.get("vfr", False)),
        "device": device_name,
        "detector": detector,
        "class_breakdown": _class_breakdown(traj),
        "evt_metrics": evt_safety_summary(pairs, events, duration_s=_video_duration(video_path, fps)),
        "traffic_analytics": traffic_analytics,
        "timeline": _build_timeline(pairs, traj),
        "bev_map": _build_bev_map(traj, events, pairs, zone=zone),
        "events": event_list,
        "primary_factors": _primary_factors(events),
        "interventions": _interventions(counterfactuals, events),
        "warnings": list(warnings or []),
        "annotated_video_url": f"/outputs/{job_id}/annotated.mp4",
    }
    base_report["intersection_diagnostics"] = diagnose_intersection(
        traj,
        events=events,
        intersection_cfg={
            "id": job_id,
            "name": Path(video_path).stem,
            "conflict_zones": zone if isinstance(zone, list) else [],
            "stop_lines": tripwires or [],
        },
        speed_limit_kmh=speed_limit_kmh,
    )
    base_report["calibration_diagnostics"] = compute_calibration_diagnostics(base_report)
    try:
        # an unassessed clip must not enter the trends as time observed with no conflicts
        if record_history and assessment["status"] != "not_evaluated":
            record_audit_history(base_report, camera_id=cam_id_str, intersection_id=int_id_str)
    except Exception:
        pass
    return base_report


def _video_duration(video_path: str, fps: float) -> float:
    cap = cv2.VideoCapture(str(video_path))
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) if cap.isOpened() else 0
    cap.release()
    return float(n) / fps if n and fps else 0.0


def _md_value(value: Any) -> Any:
    return "not measured" if value is None else value


def generate_markdown_report(report: dict[str, Any]) -> str:
    """Format safety analysis results into an official engineering audit report."""
    report = without_unassessed_scores(report)
    assessment = assessment_of(report)
    assessed = assessment["status"] != "not_evaluated"
    job_id = report.get("job_id", "N/A")
    filename = report.get("video_filename", "N/A")
    risk = report.get("surrogate_conflict_score", report.get("accident_probability"))
    rating = report.get("overall_rating") or "NOT RATED"
    total_conflicts = report.get("total_conflicts", "—")
    vehicles = report.get("vehicles_analyzed", "—")
    duration = report.get("video_duration_s", "—")
    events = report.get("events", [])
    factors = report.get("primary_factors", [])
    interventions = report.get("interventions", [])
    warnings = report.get("warnings", [])

    evt = report.get("evt_metrics") or {}
    ta = report.get("traffic_analytics") or {}
    vol = ta.get("volume_and_mix") or {}
    spd = ta.get("speeds_kmh") or {}
    hw = ta.get("headways") or {}
    exp = ta.get("exposure_rates") or {}
    comp = ta.get("compliance_violations") or {}
    comp_counts = comp.get("counts") or {}
    cls_mix = report.get("class_breakdown") or {}
    cls_summary = ", ".join(f"{v} {k}" for k, v in cls_mix.items()) if cls_mix else "N/A"
    med_hw = hw.get("median_headway_s")
    med_hw_str = f"{med_hw} s" if med_hw is not None else "—"
    score_text = f"{risk}%" if risk is not None else "not evaluated" if not assessed else "not reported"

    def measured(value):
        return value if assessed and value is not None else "—"

    lines = [
        "# 🚦 Traffic Conflict Analysis — Executive Safety Audit Report",
        "",
        f"**Report ID:** `{job_id}`  ",
        f"**Source Footage / Scenario:** `{filename}`  ",
        f"**Overall Assessment:** **{rating}**" + (f" ({score_text} Peak Surrogate Conflict Score)" if assessed else "") + "  ",
        *([f"**Assessment note:** {assessment['reason']}  "] if assessment["reason"] else []),
        f"**Audit Status:** Completed — Automated AI Safety Inspection  ",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Peak Surrogate Conflict Score:** {score_text}",
        f"- **Safety Classification Level:** {rating}",
        f"- **Total Near-Miss Conflicts Flagged:** {total_conflicts if assessed else 'not evaluated'}",
        f"- **Total Interacting Vehicles Analyzed:** {vehicles} ({cls_summary})",
        f"- **Footage Duration Evaluated:** {duration} s",
        f"- **Peak DRAC:** {measured(evt.get('max_drac_ms2'))} m/s² | **Min MTTC:** {evt.get('min_mttc_s') if evt.get('min_mttc_s') is not None else '—'} s | **Min PSD:** {evt.get('min_psd') if evt.get('min_psd') is not None else '—'}",
        f"- **Peak Collision Impulse (Delta-V):** {measured(evt.get('peak_delta_v_kmh'))} km/h | **VRU Incidents:** {measured(evt.get('vru_events'))} | **EVT Severe Tail Rate:** {measured(evt.get('severe_tail_rate_per_hr'))} / hr",
        f"- **Traffic Flow & Speeds:** {measured(vol.get('hourly_flow_rate'))} veh/hr (`hourly_flow_rate`) | **V85 Speed (`p85_v85`):** {_md_value(spd.get('p85_v85'))} km/h | **V50:** {_md_value(spd.get('median_v50'))} km/h | **Speeding:** {measured(spd.get('speeding_count'))} (limit {spd.get('speed_limit_kmh', 50.0)} km/h)",
        f"- **Headway & Exposure:** **Tailgating (`tailgating_events`):** {measured(hw.get('tailgating_events'))} (median headway {med_hw_str}) | **Conflicts per 1k Vehicles (`conflicts_per_1k_vehicles`):** {measured(exp.get('conflicts_per_1k_vehicles'))}",
        f"- **Compliance Violations:** Total {measured(comp.get('total_violations'))} — wrong-way: {measured(comp_counts.get('wrong_way'))}, hard braking: {measured(comp_counts.get('hard_braking'))}, crosswalk non-yield: {measured(comp_counts.get('crosswalk_non_yield'))}, rolling stops: {measured(comp_counts.get('rolling_stops'))}",
        "",
        "---",
        "",
        "## 2. Primary Causal Factors (SHAP Feature Attribution)",
        "",
        "The AI surrogate safety model evaluated kinematic and geometric risk vectors. The top factors associated with the surrogate conflict score were:",
        "",
    ]

    for f in factors:
        lines.append(f"- **{f.get('factor')}**: {f.get('impact')}")
    if not factors:
        lines.append("- No conflict event was flagged, so there is nothing to attribute.")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Detected Conflict Incidents Breakdown",
        "",
    ])

    if events:
        lines.append("| Event ID | Vehicles | Time (s) | Risk Score | Min TTC (s) | Distance (m) | Closing Speed (km/h) | Conflict Type | Primary Hazard Description |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |")
        for e in events:
            ttc_str = f"{e.get('min_ttc')} s" if e.get("min_ttc") is not None else "—"
            lines.append(
                f"| `{e.get('event_id')}` | #{e.get('track_a')} vs #{e.get('track_b')} | {e.get('time_s')} | "
                f"**{e.get('risk_score')}%** ({e.get('risk_level')}) | {ttc_str} | "
                f"{e.get('distance_m')} m | {e.get('closing_speed_kmh')} km/h | {e.get('conflict_type')} | "
                f"{e.get('reason')} |"
            )
    else:
        lines.append("No critical conflict incidents exceeded the safety alert threshold.")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Recommended Counterfactual Interventions",
        "",
    ])
    if interventions:
        lines.append("Re-scoring the riskiest event with each intervention applied (model estimates, not guarantees):")
        lines.append("")
        for i, c in enumerate(interventions, 1):
            sec_note = f" [secondary conflict risk: {c.get('max_secondary_risk')}%]" if c.get("secondary_risk_created") else ""
            lines.append(f"{i}. **{c.get('intervention')}** ({c.get('vehicle')}): risk {c.get('risk_before')}% -> "
                         f"{c.get('risk_after')}% ({c.get('reduction_pct')}% reduction){sec_note}")
    else:
        lines.append("No conflict event was flagged, so no intervention was simulated.")
    if warnings:
        lines.extend(["", "---", "", "## 5. Analysis Caveats", ""])
        lines.extend(f"- {w}" for w in warnings)
    lines.extend(["", "---", "*Report generated automatically by Traffic Conflict Analysis AI Engine.*"])

    return "\n".join(lines)


def _guard_route(method):
    """Answer an unexpected route error with JSON instead of dropping the connection."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        self._response_started = False
        try:
            return method(self, *args, **kwargs)
        except ConnectionError:
            return None
        except Exception as exc:
            _LOG.exception("unhandled error")
            if self._response_started:        # a second status line would corrupt the open stream
                self.close_connection = True
                return None
            if isinstance(exc, KeyError):
                status, msg = 400, f"Missing field: {safe_error_message(exc, 'unknown')}"
            elif isinstance(exc, (ValueError, TypeError)):
                status, msg = 400, safe_error_message(exc, "Invalid request")
            else:
                status, msg = 500, "Internal server error"
            try:
                return self._send_json({"error": msg}, status=status)
            except OSError:
                return None
    return wrapper


def _public_path(path: str | Path) -> str:
    """A path as clients may see it: relative to the project, or just the file name."""
    p = Path(path)
    if not p.is_absolute():
        return p.as_posix()
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return p.name


def _note_no_road_users(warnings: list[str]) -> None:
    """An empty result must say so, whatever other warnings the run already collected."""
    warnings.append("No road users detected in this video; try Balanced or SOTA Multi-Scale mode.")


def _requested_frame_cap(query: dict[str, list[str]]) -> int | None:
    """A live stream has no frame limit unless the client asks for one."""
    try:
        return max(1, int(query["max_frames"][0]))
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


class TrafficApiHandler(http.server.SimpleHTTPRequestHandler):
    """Extends SimpleHTTPRequestHandler to serve both frontend files and AI APIs."""

    timeout = 60        # seconds a single socket read or write may stall

    def __init__(self, *args, **kwargs):
        # Serve frontend directory by default
        frontend_dir = str(ROOT / "frontend")
        super().__init__(*args, directory=frontend_dir, **kwargs)

    _response_started = False

    def end_headers(self):
        self._response_started = True
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    @_guard_route
    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        path = url.path
        query = urllib.parse.parse_qs(url.query)
        if self._refuse_foreign(path, False):
            return
        if path.startswith("/api/v1/cameras/") and path.endswith("/stream"):
            client_ip = str(getattr(self, "client_address", ("local",))[0])
            if not _COMPUTE_LIMITER.allow(f"{path}:{client_ip}"):
                return self._send_json({"error": "Rate limit exceeded; retry shortly"}, status=429)

        # Health check probes (Docker, orchestrators, load balancers)
        if path in ("/health", "/api/health", "/api/v1/health"):
            return self._send_json({
                "status": "ok",
                "service": "traffic_conflict_ai",
            })

        # Enforce consistent Bearer auth across all sensitive/data GET routes (/api/* and /outputs/*)
        if path.startswith("/api/") or path.startswith("/outputs/"):
            ok_auth, auth_err = check_bearer_auth(self.headers)
            if not ok_auth:
                return self._send_json({"error": auth_err or "Unauthorized"}, status=401)

        # Serve outputs/ (annotated MP4s) and data/ - never anything outside them
        for top in SERVE_ROOTS:
            if path.startswith(f"/{top}/"):
                rel = urllib.parse.unquote(path[len(top) + 2:])
                target = _safe_child(ROOT / top, rel)
                if target is None:
                    return self.send_error(403, "Forbidden")
                if target.is_file():
                    if top == "data" and target.suffix.lower() not in VIDEO_SUFFIXES:
                        if path == "/data/dashboard.json":
                            break   # the dashboard bundle is served from frontend/
                        return self.send_error(403, "Forbidden")   # database, manifests, datasets
                    if top == "data":
                        ok_auth, auth_err = check_bearer_auth(self.headers)
                        if not ok_auth:
                            return self._send_json({"error": auth_err or "Unauthorized"}, status=401)
                    return self._serve_custom_file(target)
                break   # not in the repo folder: fall through to frontend/ (e.g. /data/dashboard.json)

        if path.startswith("/api/v1/"):
            body, st, stream_ctx = handle_v1_get(path, query)
            if stream_ctx and "session" in stream_ctx:
                return self._stream_camera_session(stream_ctx["session"])
            return self._send_json(body or {}, status=st)

        # API: Recent Jobs History
        if path in ("/api/jobs", "/api/videos"):
            upload_dir = ROOT / UPLOAD_DIR
            live_videos = []
            if upload_dir.is_dir():
                vids = sorted(
                    (p for p in upload_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES and not p.name.startswith(".tmp_")),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                live_videos = [f"raw/videos/{p.name}" for p in vids[:12]]
            recent_jobs = _list_recent_jobs(limit=100)       # pickers and Compare read this list
            return self._send_json({
                "jobs": recent_jobs,
                "videos": [j for j in recent_jobs if j.get("status") == "completed"],
                "live_videos": live_videos,
            })

        # API: Studio Dashboard Payload for a Real Analyzed Video Job
        if path == "/api/studio-report" or (path.startswith("/api/videos/") and path.endswith("/studio")):
            if path.startswith("/api/videos/") and path.endswith("/studio"):
                job_id = urllib.parse.unquote(path[len("/api/videos/") : -len("/studio")]).strip("/")
            else:
                job_id = query.get("job_id", [""])[0]
            report = _get_report(job_id)
            if not report:
                return self._send_json({"error": "Report not ready or job not found"}, status=404)
            studio_payload = convert_video_report_to_studio_dashboard(report)
            return self._send_json(studio_payload)

        # API: Live Streaming & Telemetry
        if path == "/api/live-telemetry":
            with _LIVE_LOCK:
                snap = dict(_LIVE_STATE)
                snap["recent_conflicts"] = list(_LIVE_STATE.get("recent_conflicts", []))
                snap["tracks"] = list(_LIVE_STATE.get("tracks", []))
            return self._send_json(snap)

        if path == "/api/live-stream":
            client_ip = str(getattr(self, "client_address", ("local",))[0])
            if not _COMPUTE_LIMITER.allow(f"{path}:{client_ip}"):
                return self._send_json({"error": "Rate limit exceeded; retry shortly"}, status=429)
            return self._handle_live_stream(query)

        # API: Status
        if path == "/api/status":
            job_id = query.get("job_id", [""])[0]
            with _STATE_LOCK:
                status = dict(JOBS[job_id]) if job_id in JOBS else None
            if status is None:
                try:
                    db_j = db_get_job(job_id)
                    if db_j is not None:
                        status = db_j
                except Exception:
                    pass
            if status is None and _get_report(job_id) is not None:
                status = {"status": "completed", "progress": 100, "step": "Analysis completed!", "job_id": job_id}
            if status is None:
                status = {"status": "not_found", "progress": 0, "step": "Job not found"}
            return self._send_json(status)

        # API: Report
        if path == "/api/report":
            job_id = query.get("job_id", [""])[0]
            report = _get_report(job_id)
            if report:
                return self._send_json(report)
            return self._send_json({"error": "Report not ready or job not found"}, status=404)

        # API: Export Report (Markdown or JSON file attachment)
        if path == "/api/export-report":
            job_id = query.get("job_id", [""])[0]
            fmt = query.get("format", ["markdown"])[0].lower()
            report = _get_report(job_id)
            if not report:
                return self._send_json({"error": "Report not found or not ready"}, status=404)

            # job_id comes from the query string: keep it out of the header syntax
            file_id = "".join(c if c.isalnum() or c in "_-" else "_" for c in job_id)[:80]
            if fmt == "json":
                filename = f"Safety_Audit_{file_id}.json"
                body = json.dumps(report, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(body)))
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(body)
                return
            else:
                filename = f"Safety_Audit_{file_id}.md"
                md_text = generate_markdown_report(report)
                body = md_text.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/markdown; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(body)))
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(body)
                return

        # Fallback to standard static file serving (frontend/)
        return super().do_GET()

    def do_OPTIONS(self):
        self.send_response(204)
        cors = allowed_cors_origin(self.headers.get("Origin"))
        if cors:
            self.send_header("Access-Control-Allow-Origin", cors)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _refuse_foreign(self, path: str, changes_state: bool) -> bool:
        """Answer 403 to DNS rebinding and to other sites' pages driving this server."""
        headers = self.headers or {}
        server = getattr(self, "server", None)
        if server is not None and server.server_address[0] in ("127.0.0.1", "localhost", "::1"):
            # a public name that resolves to loopback would otherwise look same-origin to the browser
            if not host_allowed(headers.get("Host")):
                self._send_json({"error": "Unrecognised Host header; add it to TCA_ALLOWED_HOSTS"}, status=403)
                return True
        starts_stream = path == "/api/live-stream" or (path.startswith("/api/v1/cameras/") and path.endswith("/stream"))
        if (changes_state or starts_stream) and cross_site_request(headers, changes_state):
            self._send_json({"error": "Cross-site request refused"}, status=403)
            return True
        return False

    @_guard_route
    def do_DELETE(self):
        url = urllib.parse.urlparse(self.path)
        path = url.path
        if self._refuse_foreign(path, True):
            return
        if path.startswith("/api/v1/"):
            ok_auth, auth_err = check_bearer_auth(self.headers)
            if not ok_auth:
                return self._send_json({"error": auth_err or "Unauthorized"}, status=401)
            if path.startswith("/api/v1/analyses/"):
                return self._delete_analysis(urllib.parse.unquote(path[len("/api/v1/analyses/"):]))
            body, st = handle_v1_delete(path)
            return self._send_json(body, status=st)
        self.send_error(404, "Unknown endpoint")

    def _delete_analysis(self, job_id: str):
        with _STATE_LOCK:
            running = JOBS.get(job_id, {}).get("status") == "processing"
        try:
            if running:
                raise StillRunning(job_id)
            done = delete_analysis(ROOT, job_id)
        except StillRunning:
            return self._send_json({"error": "This analysis is still running; wait for it to finish"}, status=409)
        if done is None:
            return self._send_json({"error": "Analysis not found"}, status=404)
        _forget(job_id)
        return self._send_json({"deleted": True, **done})

    @_guard_route
    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        path = url.path
        if self._refuse_foreign(path, True):
            return

        ok_auth, auth_err = check_bearer_auth(self.headers)
        if not ok_auth:
            return self._send_json({"error": auth_err or "Unauthorized"}, status=401)

        if path in _COMPUTE_POSTS or (path.startswith("/api/v1/cameras/") and path.endswith("/start")):
            client_ip = str(getattr(self, "client_address", ("local",))[0])
            if not _COMPUTE_LIMITER.allow(f"{path}:{client_ip}"):
                return self._send_json({"error": "Rate limit exceeded; retry shortly"}, status=429)

        if path.startswith("/api/v1/"):
            payload, err = self._read_json_body()
            if err is not None or payload is None:
                err_code = 413 if (err and "exceeds" in err.lower()) else 400
                return self._send_json({"error": err or "Body must be JSON"}, status=err_code)
            body, st = handle_v1_post(path, payload)
            return self._send_json(body, status=st)

        # API: Upload Video
        if path == "/api/upload":
            client_ip = str(getattr(self, "client_address", ("local",))[0])
            if not _RATE_LIMITER.allow(f"upload:{client_ip}"):
                return self._send_json({"error": "Rate limit exceeded; retry shortly"}, status=429)
            return self._handle_upload()

        # API: Start Analysis
        if path == "/api/analyze":
            client_ip = str(getattr(self, "client_address", ("local",))[0])
            if not _RATE_LIMITER.allow(f"analyze:{client_ip}"):
                return self._send_json({"error": "Rate limit exceeded; retry shortly"}, status=429)
            return self._handle_analyze()

        # API: Interactive Model Sandbox Prediction
        if path == "/api/predict":
            return self._handle_predict()

        # API: Homography Calibration Preview
        if path == "/api/calibrate-preview":
            return self._handle_calibrate_preview()

        # API: Fast Re-Analysis of Traffic Engineering Analytics
        if path == "/api/reanalyze-analytics":
            return self._handle_reanalyze_analytics()

        # API: Stop Live Stream
        if path == "/api/live-stop":
            return self._handle_live_stop()

        self.send_error(404, "Unknown endpoint")

    def _serve_custom_file(self, filepath: Path):
        file_size = filepath.stat().st_size
        if file_size == 0:
            self.send_error(404, "File is empty")
            return

        range_header = self.headers.get("Range")
        ext = filepath.suffix.lower()
        if ext == ".mp4":
            content_type = "video/mp4"
        elif ext == ".json":
            content_type = "application/json"
        else:
            content_type = "application/octet-stream"

        # Support HTTP 206 Partial Content for streaming/scrubbing in HTML5 video players
        if range_header and range_header.startswith("bytes="):
            spec = range_header[6:].split(",")[0].strip()       # first range only
            first, _, last = spec.partition("-")
            try:
                if first:
                    start = int(first)
                    end = int(last) if last else file_size - 1
                else:                                           # suffix range: the last N bytes
                    start, end = max(0, file_size - int(last)), file_size - 1
            except ValueError:
                start, end = 0, file_size - 1
            if start >= file_size or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            end = min(end, file_size - 1)
            length = end - start + 1

            self.send_response(206)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            self._send_cors_headers()
            self.end_headers()

            try:
                with open(filepath, "rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(remaining, 65536))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (ConnectionResetError, BrokenPipeError):
                pass
            return

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(file_size))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self._send_cors_headers()
        self.end_headers()
        try:
            with open(filepath, "rb") as f:
                shutil.copyfileobj(f, self.wfile)
        except (ConnectionResetError, BrokenPipeError):
            pass

    def _send_cors_headers(self):
        origin = self.headers.get("Origin") if self.headers else None
        cors = allowed_cors_origin(origin)
        if cors:
            self.send_header("Access-Control-Allow-Origin", cors)
            self.send_header("Vary", "Origin")
        self.send_header("X-Content-Type-Options", "nosniff")

    def _send_json(self, data: dict, status: int = 200):
        try:
            body = json.dumps(data, allow_nan=False).encode("utf-8")
        except ValueError:          # a stored NaN/Infinity would make the whole response unparseable
            body = json.dumps(_finite(data), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def _stream_camera_session(self, session):
        """Serve isolated per-camera MJPEG feed cleanly via CameraSession."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self._send_cors_headers()
        self.end_headers()
        last_seq = -1
        try:
            while not session._stop_event.is_set():
                seq, jpg_bytes = session.wait_next_jpeg(last_seq, timeout_s=2.0)
                if jpg_bytes is None or seq == last_seq:
                    continue
                last_seq = seq
                part = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpg_bytes)}\r\n\r\n".encode("ascii")
                    + jpg_bytes
                    + b"\r\n"
                )
                self.wfile.write(part)
                self.wfile.flush()
        except (ConnectionResetError, BrokenPipeError, OSError):
            pass

    def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
        if self.headers.get("Transfer-Encoding"):
            return None, "Chunked request bodies are not supported; send Content-Length"
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return None, "Invalid Content-Length"
        if length < 0:
            return None, "Invalid negative Content-Length"
        if length > MAX_JSON_BODY_BYTES:
            return None, f"JSON request body exceeds {MAX_JSON_BODY_BYTES} bytes limit"
        raw = self.rfile.read(length).decode("utf-8", errors="replace") if length > 0 else "{}"
        try:
            payload = json.loads(raw or "{}", parse_constant=_reject_constant)
        except ValueError:
            return None, "Body must be JSON"
        if not isinstance(payload, dict):
            return None, "JSON body must be an object"
        return payload, None

    def _handle_upload(self):
        """Stream multipart video upload directly to disk with minimal RAM and zero BytesParser overhead."""
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type.lower():
            return self._send_json({"error": "Expected multipart/form-data"}, status=400)

        m_bnd = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, re.IGNORECASE)
        if not m_bnd:
            return self._send_json({"error": "Missing multipart boundary"}, status=400)
        boundary = (m_bnd.group(1) or m_bnd.group(2)).encode("latin1")

        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = 0
        if length <= 0:
            return self._send_json({"error": "Content-Length required"}, status=400)
        if length > MAX_UPLOAD_BYTES:
            return self._send_json({"error": "File exceeds 500 MB upload limit"}, status=413)

        job_id = _new_job_id("video")
        dest_dir = ROOT / UPLOAD_DIR
        dest_dir.mkdir(parents=True, exist_ok=True)
        temp_path = dest_dir / f".tmp_{job_id}.part"
        chunk_size = 1024 * 1024

        remaining = length
        bytes_read = 0
        buf = b""

        def pull() -> bool:
            nonlocal remaining, buf, bytes_read
            if remaining <= 0:
                return False
            data = self.rfile.read(min(remaining, chunk_size))
            if not data:
                remaining = 0
                return False
            bytes_read += len(data)
            if bytes_read > MAX_UPLOAD_BYTES:
                raise _UploadTooLargeError()
            remaining -= len(data)
            buf += data
            return True

        start_delim = b"--" + boundary
        sep_crlf = b"\r\n--" + boundary
        sep_lf = b"\n--" + boundary
        saved_filename: str | None = None
        dest_path: Path | None = None
        deduplicated = False
        rejected_annotated = False
        rejected_type = False
        incomplete = False
        too_large = False

        try:
            # Advance to the first part delimiter
            while True:
                idx = buf.find(start_delim)
                if idx != -1:
                    buf = buf[idx + len(start_delim):]
                    break
                if len(buf) > len(start_delim):
                    buf = buf[-len(start_delim):]
                if not pull():
                    break

            while saved_filename is None:
                while len(buf) < 4 and pull():
                    pass
                if buf.startswith(b"--"):
                    break
                if buf.startswith(b"\r\n"):
                    buf = buf[2:]
                elif buf.startswith(b"\n"):
                    buf = buf[1:]

                # Read headers of this part
                while True:
                    hdr_end = buf.find(b"\r\n\r\n")
                    hdr_sep_len = 4
                    if hdr_end == -1:
                        hdr_end = buf.find(b"\n\n")
                        hdr_sep_len = 2
                    if hdr_end != -1:
                        break
                    if len(buf) > 65536 or not pull():
                        break
                if hdr_end == -1:
                    break

                headers_raw = buf[:hdr_end].decode("utf-8", errors="replace")
                buf = buf[hdr_end + hdr_sep_len:]

                m_name = re.search(r'name="([^"]*)"', headers_raw)
                m_fname = re.search(r'filename="([^"]*)"', headers_raw)
                part_name = m_name.group(1) if m_name else ""
                orig_fname = m_fname.group(1) if m_fname else None
                is_video = (part_name == "video") or (orig_fname is not None)

                sep = sep_crlf if hdr_sep_len == 4 else sep_lf
                guard = len(sep) + 4

                if is_video:
                    raw_name = orig_fname or "upload.mp4"
                    clean_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in Path(raw_name).name) or "upload.mp4"
                    if clean_name.lower().startswith(("annotated_", "annotated_conflict_")):
                        rejected_annotated = True
                        break
                    if Path(clean_name).suffix.lower() not in VIDEO_SUFFIXES:
                        rejected_type = True
                        break
                    safe_name = f"{job_id}_{clean_name}"
                    dest_path = dest_dir / safe_name

                    hasher = hashlib.sha256()
                    with open(temp_path, "wb") as out_f:
                        while True:
                            pos = buf.find(sep)
                            if pos != -1:
                                chunk_w = buf[:pos]
                                out_f.write(chunk_w)
                                hasher.update(chunk_w)
                                buf = buf[pos + len(sep):]
                                break
                            if remaining > 0:
                                if len(buf) > guard:
                                    chunk_w = buf[:-guard]
                                    out_f.write(chunk_w)
                                    hasher.update(chunk_w)
                                    buf = buf[-guard:]
                                pull()
                            else:
                                # Fallback check for alternative newline delimiter before final boundary
                                alt_pos = buf.find(sep_lf)
                                incomplete = alt_pos == -1     # no closing boundary: the body was cut off
                                chunk_w = buf[:alt_pos] if alt_pos != -1 else buf
                                out_f.write(chunk_w)
                                hasher.update(chunk_w)
                                buf = b""
                                break

                    if temp_path.stat().st_size > MAX_UPLOAD_BYTES:
                        raise _UploadTooLargeError()

                    upload_size = temp_path.stat().st_size
                    if incomplete or upload_size == 0:
                        incomplete = True
                        break
                    upload_digest = hasher.hexdigest()
                    matched_existing: Path | None = None
                    for cand in sorted(dest_dir.iterdir()):
                        if (
                            not cand.is_file()
                            or cand.name.startswith(".")
                            or cand.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
                            or cand.stat().st_size != upload_size
                        ):
                            continue
                        if _sha256_file(cand) == upload_digest:
                            matched_existing = cand
                            break

                    if matched_existing is not None:
                        dest_path = matched_existing
                        saved_filename = matched_existing.name
                        deduplicated = True
                    else:
                        temp_path.replace(dest_path)
                        saved_filename = safe_name
                    break
                else:
                    # Skip non-file metadata part
                    while True:
                        pos = buf.find(sep)
                        if pos != -1:
                            buf = buf[pos + len(sep):]
                            break
                        if remaining > 0:
                            if len(buf) > guard:
                                buf = buf[-guard:]
                            pull()
                        else:
                            buf = b""
                            break

            # Drain any trailing unread bytes on keep-alive connections
            while remaining > 0:
                if not self.rfile.read(min(remaining, chunk_size)):
                    break
                remaining -= min(remaining, chunk_size)
        except _UploadTooLargeError:
            too_large = True
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

        if too_large:
            if dest_path is not None and not deduplicated and dest_path.exists():
                dest_path.unlink(missing_ok=True)
            return self._send_json({"error": "File exceeds 500 MB upload limit"}, status=413)

        if rejected_type:
            return self._send_json(
                {"error": f"Unsupported file type; upload one of {', '.join(VIDEO_SUFFIXES)}"}, status=415)
        if rejected_annotated:
            return self._send_json(
                {"error": "Cannot re-upload an annotated output clip; please upload an unannotated source video."},
                status=400,
            )

        if incomplete:
            return self._send_json({"error": "Upload was empty or cut off before it finished; please retry."}, status=400)

        if saved_filename is None or dest_path is None:
            return self._send_json({"error": "No video file found in upload form"}, status=400)

        return self._send_json({
            "success": True,
            "job_id": job_id,
            "filename": saved_filename,
            "video_path": f"{UPLOAD_DIR}/{dest_path.name}",
            "bytes": dest_path.stat().st_size,
            "deduplicated": deduplicated,
        })

    def _handle_analyze(self):
        payload, err = self._read_json_body()
        if err is not None or payload is None:
            err_code = 413 if (err and "exceeds" in err.lower()) else 400
            return self._send_json({"error": err or "Body must be JSON"}, status=err_code)

        filename = str(payload.get("filename") or "")
        video = _safe_child(ROOT / UPLOAD_DIR, Path(filename).name) if filename else None
        if video is None or not video.is_file():
            return self._send_json({"error": "Unknown video: upload it first via /api/upload"}, status=400)
        job_id = _analysis_job_id(str(payload.get("job_id") or ""))
        with _STATE_LOCK:
            if JOBS.get(job_id, {}).get("status") == "processing":
                return self._send_json({"started": False, "job_id": job_id, "error": "Job already running"}, status=409)

        mode = str(payload.get("mode") or "balanced").lower()
        if mode not in ("fast", "balanced", "accurate", "sota"):
            mode = "balanced"

        raw_tw = payload.get("tripwires")
        tripwires = raw_tw if isinstance(raw_tw, list) else None
        try:
            speed_limit_kmh = float(payload.get("speed_limit_kmh", 50.0))
            if not math.isfinite(speed_limit_kmh) or speed_limit_kmh <= 0:
                speed_limit_kmh = 50.0
        except (TypeError, ValueError):
            speed_limit_kmh = 50.0

        camera_id = str(payload.get("camera_id") or "")
        intersection_id = str(payload.get("intersection_id") or "")

        calib_path = None
        calib_payload = payload.get("calibration")
        if isinstance(calib_payload, dict) and len(calib_payload.get("pixel_pts", [])) >= 4 and len(calib_payload.get("world_pts", [])) >= 4:
            calib_dir = ROOT / "outputs" / job_id
            calib_dir.mkdir(parents=True, exist_ok=True)
            calib_file = calib_dir / "calib.json"
            calib_file.write_text(json.dumps(calib_payload, indent=2), encoding="utf-8")
            calib_path = str(calib_file)

        _store_job(
            job_id,
            {
                "status": "processing",
                "progress": 5,
                "stage": "queue",
                "step": "Queued...",
                "elapsed_s": 0.0,
                "job_id": job_id,
                "camera_id": camera_id,
                "intersection_id": intersection_id,
            },
        )
        _EXECUTOR.submit(
            run_pipeline_worker,
            job_id,
            str(video),
            calib_path,
            mode,
            tripwires,
            speed_limit_kmh,
            camera_id,
            intersection_id,
        )
        return self._send_json({"started": True, "job_id": job_id})

    def _handle_predict(self):
        payload, err = self._read_json_body()
        if err is not None or payload is None:
            err_code = 413 if (err and "exceeds" in err.lower()) else 400
            return self._send_json({"error": err or "Body must be JSON"}, status=err_code)
        try:
            res = _predict_sandbox(payload)
        except UntrustedModel as exc:
            return self._send_json({"error": safe_error_message(exc, "The risk model was not loaded")}, status=409)
        except (TypeError, ValueError):
            return self._send_json({"error": "Inputs must be numbers"}, status=400)
        except Exception as exc:
            return self._send_json({"error": safe_error_message(exc, "Prediction failed")}, status=500)
        return self._send_json(res)

    def _handle_calibrate_preview(self):
        payload, err = self._read_json_body()
        if err is not None or payload is None:
            err_code = 413 if (err and "exceeds" in err.lower()) else 400
            return self._send_json({"error": err or "Body must be JSON"}, status=err_code)
        body, status = _compute_calibration_preview(payload)
        return self._send_json(body, status=status)

    def _handle_reanalyze_analytics(self):
        payload, err = self._read_json_body()
        if err is not None or payload is None:
            err_code = 413 if (err and "exceeds" in err.lower()) else 400
            return self._send_json({"error": err or "Body must be JSON"}, status=err_code)
        body, status = _reanalyze_analytics(payload)
        return self._send_json(body, status=status)

    def _handle_live_stop(self):
        global _LIVE_GEN
        _LIVE_STOP_EVENT.set()
        with _LIVE_LOCK:
            _LIVE_GEN += 1
            _LIVE_STATE["running"] = False
        return self._send_json({"ok": True, "stopped": True})

    def _handle_live_stream(self, query: dict[str, list[str]]):
        global _LIVE_GEN
        source_raw = (query.get("source", ["sample"])[0] or "sample").strip()
        mode_raw = (query.get("mode", ["balanced"])[0] or "balanced").strip().lower()
        mode = mode_raw if mode_raw in ("fast", "balanced", "accurate", "sota") else "fast"
        loop_video = str(query.get("loop", ["0"])[0]).strip().lower() in ("1", "true", "yes")
        max_frames = _requested_frame_cap(query)

        cap_src, err_msg, err_status = _resolve_live_source(source_raw)
        if err_msg is not None or cap_src is None:
            return self._send_json({"error": err_msg or "Invalid stream source"}, status=err_status)

        from traffic_conflict.storage.db import list_cameras
        cap = open_capture(cap_src, marked=cap_src in {str(c.get("source_uri") or "") for c in list_cameras()
                                                       if c.get("allow_private_network")})
        if not cap.isOpened():
            cap.release()
            with _LIVE_LOCK:
                _LIVE_STATE.update({
                    "running": False,
                    "source": source_raw,
                    "mode": mode,
                    "error": f"Unable to open source: {source_raw}",
                })
            why = getattr(cap, "refused", "")
            return self._send_json({"error": why or f"Unable to open live source: {source_raw}"}, status=503)

        fps_val = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        spec = resolve_profile_spec(mode)
        tracker_q = (query.get("tracker", [""])[0] or "").strip().lower()
        if tracker_q in ("bytetrack", "bytetrack.yaml"):
            tracker_cfg = "configs/traffic_bytetrack.yaml" if (ROOT / "configs/traffic_bytetrack.yaml").is_file() else "bytetrack.yaml"
        elif tracker_q in ("botsort", "botsort.yaml"):
            tracker_cfg = "configs/traffic_botsort.yaml" if (ROOT / "configs/traffic_botsort.yaml").is_file() else "botsort.yaml"
        else:
            tracker_cfg = spec["tracker"]
        dev_name = "cuda" if get_device_spec().get("device") != "cpu" else "cpu"
        try:
            require_local_weights(spec["weights"])
            detector = LiveConflictDetector(
                weights=spec["weights"],
                model_path="active",
                conf=spec["conf"],
                fps_default=fps_val,
                tracker=tracker_cfg,
                imgsz=spec["imgsz"],
                mode=mode,
                multiscale=spec["multiscale"],
            )
        except Exception as exc:
            cap.release()
            with _LIVE_LOCK:
                _LIVE_STATE.update({
                    "running": False, "source": source_raw, "mode": mode,
                    "tracker": spec["tracker_label"], "device": dev_name,
                    "error": safe_error_message(exc, "Detector initialisation failed"),
                })
            return self._send_json({"error": f"Failed to initialize detector: {safe_error_message(exc, 'see the server log')}"}, status=500)

        with _LIVE_LOCK:
            _LIVE_GEN += 1
            my_gen = _LIVE_GEN
            _LIVE_STOP_EVENT.clear()
            _LIVE_STATE.update({
                "running": True,
                "source": source_raw,
                "mode": mode,
                "tracker": f"{spec['model_label']}+{spec['tracker_label']}",
                "device": dev_name,
                "fps": 0.0,
                "frame": 0,
                "vehicles": 0,
                "alerts": 0,
                "ego_speed_kmh": None,
                "camera_mode": "static",
                "tracks": [],
                "recent_conflicts": [],
                "error": None,
            })

        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self._send_cors_headers()
        self.end_headers()

        is_file_src = isinstance(cap_src, str) and not cap_src.lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))
        lost = None
        frames_read = 0
        try:
            for frame_idx in itertools.count(1):
                if max_frames is not None and frame_idx > max_frames:
                    break
                if _LIVE_STOP_EVENT.is_set():
                    break
                with _LIVE_LOCK:
                    if my_gen != _LIVE_GEN:
                        break
                ok, frame = cap.read()
                if not ok or frame is None:
                    lost = _live_source_lost(cap_src, frames_read, frame_count)
                    if lost is None and loop_video and is_file_src:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        frames_read = 0
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            lost = _live_source_lost(cap_src, 0, frame_count)
                    if not ok or frame is None:
                        break
                frames_read += 1
                ts = frame_idx / max(fps_val, 1.0)
                annotated, conflicts = detector.process_frame(frame, timestamp=ts)
                ok_enc, jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if not ok_enc:
                    continue
                jpg_bytes = jpg.tobytes()

                latest_tracks = getattr(detector, "latest_tracks", None)
                if isinstance(latest_tracks, list):
                    n_vehicles = len(latest_tracks)
                    clean_tracks = latest_tracks[:15]
                else:
                    n_vehicles = sum(
                        1 for hist in detector.tracks_history.values()
                        if hist and abs(float(hist[-1].get("t", -1.0)) - ts) < 1e-6
                    )
                    clean_tracks = []
                ego_kmh = getattr(detector, "ego_speed_kmh", None)
                cam_mode = getattr(detector, "camera_mode", "static")
                clean_conflicts = [
                    {
                        "frame": frame_idx,
                        "id_a": int(c["id_a"]),
                        "id_b": int(c["id_b"]),
                        "risk": round(float(c["risk"]), 1),
                        "level": str(c["level"]),
                        "ttc": round(float(c["ttc"]), 2) if math.isfinite(float(c.get("ttc", float("inf")))) else None,
                        "distance": round(float(c.get("distance", 0.0)), 2),
                        "delta_v_kmh": round(float(c.get("delta_v_kmh", 0.0)), 1),
                        "vru_involved": bool(c.get("vru_involved", False)),
                    }
                    for c in conflicts[:10]
                ]
                with _LIVE_LOCK:
                    if my_gen == _LIVE_GEN:
                        prev_recent = _LIVE_STATE.get("recent_conflicts", [])
                        merged_recent = (clean_conflicts + prev_recent)[:15] if clean_conflicts else prev_recent
                        _LIVE_STATE.update({
                            "running": True,
                            "source": source_raw,
                            "mode": mode,
                            "tracker": f"{spec['model_label']}+{spec['tracker_label']}",
                            "device": dev_name,
                            "fps": round(float(detector.current_fps), 1),
                            "frame": frame_idx,
                            "vehicles": int(n_vehicles),
                            "alerts": int(len(conflicts)),
                            "ego_speed_kmh": round(float(ego_kmh), 1) if ego_kmh is not None else None,
                            "camera_mode": str(cam_mode),
                            "tracks": clean_tracks,
                            "recent_conflicts": merged_recent,
                            "error": None,
                        })

                part = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpg_bytes)}\r\n\r\n".encode("ascii")
                    + jpg_bytes
                    + b"\r\n"
                )
                self.wfile.write(part)
                self.wfile.flush()
        except (ConnectionResetError, BrokenPipeError, OSError):
            pass
        except Exception:
            _LOG.exception("live stream failed")
            lost = "Processing the live source failed; see the server log."
        finally:
            cap.release()
            with _LIVE_LOCK:
                if my_gen == _LIVE_GEN:
                    _LIVE_STATE["running"] = False
                    if lost:
                        _LIVE_STATE["error"] = lost


def _compute_calibration_preview(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Validate 4+ point correspondence, fit perspective homography, and project overlays & 5 m world grid."""
    px_raw = payload.get("pixel_pts")
    wd_raw = payload.get("world_pts")
    if not isinstance(px_raw, list) or not isinstance(wd_raw, list) or len(px_raw) < 4 or len(wd_raw) < 4:
        return {"error": "At least 4 pixel_pts and 4 world_pts are required"}, 400
    if len(px_raw) != len(wd_raw):
        return {"error": "pixel_pts and world_pts must have the same length"}, 400

    try:
        px_arr = np.asarray(px_raw, dtype=float)
        wd_arr = np.asarray(wd_raw, dtype=float)
    except (TypeError, ValueError):
        return {"error": "pixel_pts and world_pts must be numeric [x, y] pairs"}, 400

    if px_arr.ndim != 2 or wd_arr.ndim != 2 or px_arr.shape[1] != 2 or wd_arr.shape[1] != 2:
        return {"error": "Each point must have exactly 2 coordinates [x, y]"}, 400
    if not (np.isfinite(px_arr).all() and np.isfinite(wd_arr).all()):
        return {"error": "Calibration points must be finite numbers"}, 400

    H = fit_homography(px_arr, wd_arr)
    if H is None or H.shape != (3, 3) or not np.isfinite(H).all():
        return {"error": "Failed to fit homography from provided points"}, 400
    det = abs(float(np.linalg.det(H)))
    cond = float(np.linalg.cond(H))
    if det < 1e-12 or not math.isfinite(cond) or cond > 1e10:
        return {"error": "Singular or degenerate homography (points may be collinear)"}, 400
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return {"error": "Singular homography matrix"}, 400

    err = float(reprojection_error_m(H, px_arr, wd_arr))
    if not math.isfinite(err):
        return {"error": "Non-finite reprojection error from calibration points"}, 400

    try:
        img_w = max(64, int(payload.get("img_w") or 1280))
        img_h = max(64, int(payload.get("img_h") or 720))
    except (TypeError, ValueError):
        img_w, img_h = 1280, 720

    zone_world: list[list[float]] = []
    zone_raw = payload.get("zone_pts")
    if isinstance(zone_raw, list) and len(zone_raw) >= 3:
        try:
            z_arr = np.asarray(zone_raw, dtype=float)
        except (TypeError, ValueError):
            return {"error": "zone_pts must contain numeric [u, v] pairs"}, 400
        if z_arr.ndim != 2 or z_arr.shape[1] != 2 or not np.isfinite(z_arr).all():
            return {"error": "zone_pts must be Nx2 finite coordinates"}, 400
        z_m = pixels_to_metres(H, z_arr)
        if not np.isfinite(z_m).all():
            return {"error": "Zone polygon projected outside valid ground plane"}, 400
        zone_world = [[round(float(x), 3), round(float(y), 3)] for x, y in z_m]

    tripwires_world: list[dict[str, Any]] = []
    tw_raw = payload.get("tripwires_px")
    if isinstance(tw_raw, list):
        for idx, item in enumerate(tw_raw):
            if isinstance(item, dict):
                p1, p2 = item.get("p1"), item.get("p2")
                name = str(item.get("name") or f"Gate {idx + 1}")
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                p1, p2 = item[0], item[1]
                name = f"Gate {idx + 1}"
            else:
                continue
            try:
                pts = np.asarray([p1[:2], p2[:2]], dtype=float)
            except (TypeError, ValueError, IndexError):
                continue
            if pts.shape != (2, 2) or not np.isfinite(pts).all():
                continue
            pts_m = pixels_to_metres(H, pts)
            if np.isfinite(pts_m).all():
                tripwires_world.append({
                    "name": name,
                    "p1": [round(float(pts_m[0, 0]), 3), round(float(pts_m[0, 1]), 3)],
                    "p2": [round(float(pts_m[1, 0]), 3), round(float(pts_m[1, 1]), 3)],
                })

    step = 5.0
    wx_min, wy_min = float(wd_arr[:, 0].min()), float(wd_arr[:, 1].min())
    wx_max, wy_max = float(wd_arr[:, 0].max()), float(wd_arr[:, 1].max())
    span = max(wx_max - wx_min, wy_max - wy_min, step)
    while span / step > 16:
        step *= 2.0
    gx_lo = math.floor(wx_min / step) * step
    gx_hi = math.ceil(wx_max / step) * step
    gy_lo = math.floor(wy_min / step) * step
    gy_hi = math.ceil(wy_max / step) * step

    cx_w, cy_w = float(wd_arr[:, 0].mean()), float(wd_arr[:, 1].mean())
    w_ref = float((H_inv @ np.array([cx_w, cy_w, 1.0]))[2])
    w_sign = 1.0 if w_ref >= 0 else -1.0

    def _project_world_segment(x0: float, y0: float, x1: float, y1: float) -> list[list[float]] | None:
        ts = np.linspace(0.0, 1.0, 17)
        xs = x0 + ts * (x1 - x0)
        ys = y0 + ts * (y1 - y0)
        pts_h = np.column_stack([xs, ys, np.ones(len(ts))])
        hom = (H_inv @ pts_h.T).T
        valid = (hom[:, 2] * w_sign) > 1e-5
        if int(valid.sum()) < 2:
            return None
        uv = hom[valid, :2] / hom[valid, 2:3]
        in_bounds = (
            np.isfinite(uv).all(axis=1)
            & (uv[:, 0] >= -0.5 * img_w) & (uv[:, 0] <= 1.5 * img_w)
            & (uv[:, 1] >= -0.5 * img_h) & (uv[:, 1] <= 1.5 * img_h)
        )
        uv_ok = uv[in_bounds]
        if len(uv_ok) < 2:
            return None
        return [
            [round(float(uv_ok[0, 0]), 1), round(float(uv_ok[0, 1]), 1)],
            [round(float(uv_ok[-1, 0]), 1), round(float(uv_ok[-1, 1]), 1)],
        ]

    grid_lines: list[dict[str, Any]] = []
    n_x = int(round((gx_hi - gx_lo) / step)) + 1
    for ix in range(n_x):
        gx = gx_lo + ix * step
        seg = _project_world_segment(gx, gy_lo, gx, gy_hi)
        if seg is not None:
            grid_lines.append({"axis": "x", "value_m": round(gx, 2), "p1": seg[0], "p2": seg[1]})
    n_y = int(round((gy_hi - gy_lo) / step)) + 1
    for iy in range(n_y):
        gy = gy_lo + iy * step
        seg = _project_world_segment(gx_lo, gy, gx_hi, gy)
        if seg is not None:
            grid_lines.append({"axis": "y", "value_m": round(gy, 2), "p1": seg[0], "p2": seg[1]})

    return {
        "ok": True,
        "homography": [[round(float(c), 8) for c in row] for row in H],
        "reprojection_error_m": round(err, 4),
        "zone_world": zone_world,
        "tripwires": tripwires_world,
        "grid_lines": grid_lines,
        "grid_spacing_m": step,
        "img_w": img_w,
        "img_h": img_h,
    }, 200


def _reanalyze_analytics(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Recompute traffic engineering analytics from persisted CSVs without rerunning YOLO."""
    job_id = str(payload.get("job_id") or "")
    safe_id = "".join(c for c in job_id if c.isalnum() or c in "_-")
    if not job_id or safe_id != job_id:
        return {"error": "Invalid job_id"}, 400

    out_dir = _safe_child(ROOT / "outputs", safe_id)
    traj_path = (out_dir / "trajectories.csv") if out_dir is not None else None
    if out_dir is None or traj_path is None or not traj_path.is_file():
        return {"error": "Trajectories not found for job_id"}, 404

    traj = pd.read_csv(traj_path)
    events_path = out_dir / "events.csv"
    events = pd.read_csv(events_path) if events_path.is_file() else pd.DataFrame()

    existing = _get_report(job_id) or {"job_id": job_id}
    if events.empty and existing.get("events"):
        events = pd.DataFrame([
            {
                "event_id": str(ev.get("event_id") or f"{job_id}_{i}"),
                "track_id_a": int(ev.get("track_a", 0)),
                "track_id_b": int(ev.get("track_b", 0)),
                "risk_peak": float(ev.get("risk_score", 0.0)),
                "risk_level": str(ev.get("risk_level", "medium")).lower(),
                "vru_involved": bool(ev.get("vru_involved", False)),
                "cls_a": ev.get("track_a_cls", "car"),
                "cls_b": ev.get("track_b_cls", "car"),
            }
            for i, ev in enumerate(existing["events"])
        ])
    raw_tw = payload.get("tripwires")
    tripwires = raw_tw if isinstance(raw_tw, list) else None
    zone_world = payload.get("zone_world") if "zone_world" in payload else (existing.get("bev_map") or {}).get("zone")
    try:
        speed_limit_kmh = float(payload.get("speed_limit_kmh", 50.0))
        if not math.isfinite(speed_limit_kmh) or speed_limit_kmh <= 0:
            speed_limit_kmh = 50.0
    except (TypeError, ValueError):
        speed_limit_kmh = 50.0

    ta = compute_traffic_analytics(
        traj,
        events=events,
        tripwires=tripwires,
        zone_world=zone_world,
        speed_limit_kmh=speed_limit_kmh,
        duration_s=existing.get("video_duration_s"),
    )
    updated = dict(existing)
    updated["traffic_analytics"] = ta
    if "zone_world" in payload:
        bev = dict(updated.get("bev_map") or {})
        bev["zone"] = zone_world
        updated["bev_map"] = bev

    (out_dir / "report.json").write_text(json.dumps(updated, indent=2), encoding="utf-8")
    _store_report(job_id, updated)
    return {"ok": True, "job_id": job_id, "traffic_analytics": ta}, 200


def _resolve_live_source(source_raw: str) -> tuple[str | int | None, str | None, int]:
    """Resolve camera index, RTSP/HTTP stream URL, or a safe relative video path inside data/."""
    src = (source_raw or "").strip()
    if not src:
        return None, "Live source is required (pass a webcam index, RTSP URL, or path inside data/)", 400
    if src.isdigit():
        idx = int(src)
        if idx < 0 or idx > 8:
            return None, "Camera index out of range", 400
        return idx, None, 200
    if src.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        from traffic_conflict.storage.db import list_cameras

        cams = list_cameras()
        reg_urls = {str(c.get("source_uri") or "") for c in cams if c.get("allow_private_network")}
        ok, err_msg, code = validate_stream_url(
            src,
            registered_sources=reg_urls,
            allow_registered_private=(src in reg_urls),
        )
        if not ok:
            return None, err_msg, code
        return src, None, 200

    norm = src.replace("\\", "/")
    if norm.startswith("/") or ":" in norm:
        return None, "Forbidden: live stream path must be relative inside data/", 403
    rel = norm[5:] if norm.startswith("data/") else norm
    cand = _safe_child(ROOT / "data", rel)
    if cand is None:
        return None, "Forbidden: live stream path escapes data/", 403
    if not cand.is_file():
        return None, "Live stream source file not found", 404
    return str(cand), None, 200


def _prewarm_models():
    try:
        _get_scorer()
        pref_exp = bool(get("detection", "prefer_exported", default=False))
        resolved = resolve_weights(resolve_profile_spec("balanced")["weights"], prefer_exported=pref_exp, prefer_finetuned=False)
        w_path = Path(resolved) if resolved else (ROOT / WEIGHTS)
        if w_path.is_file() or str(resolved).endswith(("_openvino_model", ".onnx")):
            _get_yolo(str(w_path), claim=False)
    except Exception:
        pass


class _ApiServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"


def run_server(port: int = 8000, host: str | None = None):
    bind_host = host if host is not None else default_bind_host()
    if bind_host not in {"127.0.0.1", "localhost", "::1"}:
        api_token = os.environ.get("TCA_API_TOKEN", "").strip()
        if not api_token:
            raise RuntimeError("Refusing non-loopback bind without TCA_API_TOKEN. Configure a strong token or bind to localhost.")
        if len(api_token.encode("utf-8")) < 32:
            raise RuntimeError("Refusing non-loopback bind: TCA_API_TOKEN must be at least 32 bytes. Generate a random secret or bind to localhost.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    server = _ApiServer((bind_host, port), TrafficApiHandler)
    fail_interrupted_jobs()          # no worker survives a restart, so nothing can still be processing
    _apply_retention()
    threading.Thread(target=_prewarm_models, daemon=True).start()
    disp = "localhost" if bind_host in ("127.0.0.1", "0.0.0.0", "") else bind_host
    print(f"Traffic Conflict AI Server listening on http://{disp}:{port} (bind={bind_host})")
    server.serve_forever()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    run_server(port)
