"""Unified Web & API Server for Traffic Conflict Analysis.

Serves the frontend static interface, provides video upload endpoints,
and runs the end-to-end AI conflict analysis pipeline asynchronously.
"""
from __future__ import annotations

import concurrent.futures
import functools
import hashlib
import hmac
import http.server
import json
import logging
import math
import os
import re
import secrets
import shutil
import socketserver
import sys
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
_REPO_ROOT = ROOT
sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.analytics.history import record_audit_history  # noqa: F401
from traffic_conflict.analytics.intersection import diagnose_intersection  # noqa: F401
from traffic_conflict.analytics.traffic_stats import compute_traffic_analytics  # noqa: F401
from traffic_conflict.classification.conflict_types import classify
from traffic_conflict.explainability.explainer import RiskExplainer, full_contributions
from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.models.trust import UntrustedModel, verify_weights
from traffic_conflict.pipeline.camera_manager import (
    GLOBAL_CAMERA_MANAGER,
    CameraLimitError,
)
from traffic_conflict.pipeline.run_pipeline import analyse  # noqa: F401
from traffic_conflict.risk.evt import enrich_safety_indicators
from traffic_conflict.risk.features import add_features
from traffic_conflict.risk.scorer import (
    MLScorer,
    kinematic_adjust,
    model_metadata_mismatch,  # noqa: F401
    resolve_risk_model,
    risk_tier,
    rule_components,
    rule_score,
    tier_thresholds,
)
from traffic_conflict.server.assessment import (
    NOT_EVALUATED,  # noqa: F401
    assess,  # noqa: F401
    without_unassessed_scores,
)
from traffic_conflict.server.calibration_preview import _compute_calibration_preview
from traffic_conflict.server.observability import (
    GLOBAL_METRICS,
    collect_json_telemetry,
    configure_logging,
    format_prometheus_text,
    reset_request_id,
    sanitize_request_id,
    set_request_id,
)
from traffic_conflict.server.pipeline_worker import (
    _list_recent_jobs,
    _reanalyze_analytics,
    run_pipeline_worker,
)
from traffic_conflict.server.report_builder import (
    FEATURE_LABELS,
    _audit_counts,  # noqa: F401
    _build_bev_map,  # noqa: F401
    _build_report_dict,  # noqa: F401
    _build_timeline,  # noqa: F401
    _class_breakdown,  # noqa: F401
    _finite_opt,  # noqa: F401
    _interventions,  # noqa: F401
    _label,  # noqa: F401
    _primary_factors,  # noqa: F401
    _synthesize_short_spike_event,  # noqa: F401
    _track_cls_map,  # noqa: F401
    _video_duration,  # noqa: F401
)
from traffic_conflict.server.report_markdown import generate_markdown_report
from traffic_conflict.server.routes_platform import (
    get_active_remote_client,
    get_tts_defaults,
    handle_v1_delete,
    handle_v1_get,
    handle_v1_post,
)
from traffic_conflict.server.security import (
    SlidingWindowRateLimiter,
    allowed_cors_origin,
    check_bearer_auth,
    cross_site_request,
    default_bind_host,
    host_allowed,
    safe_error_message,
    validate_stream_url,
)
from traffic_conflict.server.studio_bridge import (
    compute_calibration_diagnostics,  # noqa: F401
    convert_video_report_to_studio_dashboard,
)
from traffic_conflict.server.ws_stream import (
    OP_BINARY,
    OP_TEXT,
    WebSocketError,
    is_websocket_upgrade,
    perform_server_handshake,
)
from traffic_conflict.storage.db import fail_interrupted_jobs
from traffic_conflict.storage.db import get_job as db_get_job
from traffic_conflict.storage.db import get_report as db_get_report
from traffic_conflict.storage.db import save_report as db_save_report
from traffic_conflict.storage.db import upsert_job as db_upsert_job
from traffic_conflict.storage.retention import (
    StillRunning,
    apply_policy,
    delete_analysis,
)
from traffic_conflict.tracking.tracker import (
    get_device_spec,  # noqa: F401
    require_local_weights,
    resolve_profile_spec,
    resolve_weights,
    track_video,  # noqa: F401
)
from traffic_conflict.trajectory.calibration import (
    auto_estimate_homography,  # noqa: F401
    default_homography,  # noqa: F401
    evaluate_calibration_quality,  # noqa: F401
    load_homography,  # noqa: F401
    pixels_to_metres,  # noqa: F401
)
from traffic_conflict.trajectory.motion import (
    detect_active_area,  # noqa: F401
    filter_ego_tracks,  # noqa: F401
    tracks_to_trajectories,  # noqa: F401
)
from traffic_conflict.utils.config import get
from traffic_conflict.utils.visualization import render_video  # noqa: F401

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
        "connect-src 'self' ws: wss:; "
        "object-src 'none'; base-uri 'self'; frame-ancestors 'self'")
_COMPUTE_LIMITER = SlidingWindowRateLimiter(max_requests=240, window_s=60.0)   # sliders call /api/predict often
_COMPUTE_POSTS = {
    "/api/predict",
    "/api/calibrate-preview",
    "/api/reanalyze-analytics",
    "/api/v1/models/register",
    "/api/v1/compute/colab-bundle",
    "/api/v1/auth/ws-ticket",
    "/api/v1/remote/test",
    "/api/v1/signals/analyze",
}


def _is_compute_post(path: str) -> bool:
    """Return True for expensive or compute-intensive POST routes subject to _COMPUTE_LIMITER."""
    if path in _COMPUTE_POSTS:
        return True
    if path.startswith("/api/v1/cameras/") and path.endswith(("/start", "/calibrate-dashcam")):
        return True
    return path.startswith("/api/v1/intersections/") and path.endswith("/analyze")

_WS_TICKET_LOCK = threading.Lock()
_WS_TICKETS: dict[str, tuple[float, str]] = {}
WS_TICKET_TTL_S = 30.0
MAX_WS_TICKETS = 256
MAX_WS_PAYLOAD_BYTES = 10 * 1024 * 1024


def _issue_ws_ticket(client_ip: str = "") -> dict[str, Any]:
    now = time.monotonic()
    ticket = secrets.token_urlsafe(24)
    with _WS_TICKET_LOCK:
        expired = [k for k, (exp, _) in _WS_TICKETS.items() if exp <= now]
        for k in expired:
            _WS_TICKETS.pop(k, None)
        while len(_WS_TICKETS) >= MAX_WS_TICKETS:
            oldest = next(iter(_WS_TICKETS), None)
            if oldest is None:
                break
            _WS_TICKETS.pop(oldest, None)
        _WS_TICKETS[ticket] = (now + WS_TICKET_TTL_S, str(client_ip))
    return {"ticket": ticket, "expires_in_s": int(WS_TICKET_TTL_S)}


def _consume_ws_ticket(candidate: str) -> bool:
    cand = (candidate or "").strip()
    if not cand:
        return False
    now = time.monotonic()
    with _WS_TICKET_LOCK:
        expired = [k for k, (exp, _) in _WS_TICKETS.items() if exp <= now]
        for k in expired:
            _WS_TICKETS.pop(k, None)
        matched_key: str | None = None
        for k in _WS_TICKETS:
            if hmac.compare_digest(k.encode("utf-8"), cand.encode("utf-8")):
                matched_key = k
        if matched_key is not None:
            _WS_TICKETS.pop(matched_key, None)
            return True
    return False

LIVE_VIEW_ID = "live-view"
LIVE_START_TIMEOUT_S = 120.0        # loading a model on a slow machine can take this long
_LIVE_VIEW = {"source": ""}


def _live_telemetry() -> dict[str, Any]:
    """The state of the live view, in the shape the Live page reads."""
    session = GLOBAL_CAMERA_MANAGER.get_session(LIVE_VIEW_ID)
    if session is None:
        return {"running": False, "source": "", "fps": 0.0, "frame": 0, "vehicles": 0, "alerts": 0,
                "ego_speed_kmh": None, "camera_mode": "static", "tracks": [], "recent_conflicts": [], "error": None}
    state = session.snapshot()
    state.pop("error_history", None)
    failed = state["state"] == "failed"
    return {**state, "running": session.is_alive() and not failed, "source": _LIVE_VIEW["source"],
            "fps": state.get("processing_fps", 0.0), "error": state.get("error") if failed else None}

UPLOAD_DIR = str(get("default", "paths", "raw_videos", default="data/raw/videos"))
WEIGHTS = "models/detector/yolo26n.pt"
WEIGHTS_PRECISION = "models/detector/yolo26s.pt"
SERVE_ROOTS = ("outputs", "data")      # the only repo folders served besides frontend/
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm")   # all that data/ may serve


def _risk_model_dir() -> Path:
    rel = Path(str(get("default", "paths", "models_risk", default="models/risk")))
    return rel if rel.is_absolute() else (ROOT / rel)


def _outputs_dir() -> Path:
    rel = Path(str(get("default", "paths", "outputs", default="outputs")))
    return rel if rel.is_absolute() else (ROOT / rel)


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
    except Exception as exc:  # noqa: BLE001
        _LOG.debug("db_upsert_job failed for %s: %s", job_id, exc)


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
    except Exception as exc:  # noqa: BLE001
        _LOG.debug("db_upsert_job update failed for %s: %s", job_id, exc)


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
    except Exception as exc:  # noqa: BLE001
        _LOG.debug("db_save_report failed for %s: %s", job_id, exc)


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
    except Exception:  # noqa: BLE001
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
    except Exception as exc:  # noqa: BLE001
        _LOG.debug("db_get_report failed for %s: %s", safe_id, exc)
    cand = _safe_child(_outputs_dir(), f"{safe_id}/report.json")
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
    model_p, expected = resolve_risk_model(default=_risk_model_dir() / "gbm.joblib")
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


def _guard_route(method):
    """Answer an unexpected route error with JSON instead of dropping the connection."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        self._response_started = False
        self._last_status = 200
        hdrs = getattr(self, "headers", None) or {}
        req_id = sanitize_request_id(hdrs.get("X-Request-ID"))
        self._request_id = req_id
        tok = set_request_id(req_id)
        t0 = time.perf_counter()
        raw_path = urllib.parse.urlparse(getattr(self, "path", "/") or "/").path
        http_method = method.__name__.replace("do_", "") or "GET"
        try:
            return method(self, *args, **kwargs)
        except ConnectionError:
            return None
        except Exception as exc:  # noqa: BLE001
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
        finally:
            dur_ms = (time.perf_counter() - t0) * 1000.0
            GLOBAL_METRICS.record_http_request(http_method, raw_path, getattr(self, "_last_status", 200), dur_ms)
            reset_request_id(tok)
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
    extensions_map: ClassVar[dict[str, str]] = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript",
        ".mjs": "application/javascript",
        ".css": "text/css",
        ".json": "application/json",
        ".svg": "image/svg+xml",
        ".woff2": "font/woff2",
    }

    def __init__(self, *args, **kwargs):
        # Serve frontend directory by default
        frontend_dir = str(ROOT / "frontend")
        super().__init__(*args, directory=frontend_dir, **kwargs)

    _response_started = False

    def log_message(self, format: str, *args: Any) -> None:
        _LOG.info("%s - %s", getattr(self, "address_string", lambda: "-")(), format % args)

    def send_response(self, code: int, message: str | None = None) -> None:
        self._last_status = int(code)
        super().send_response(code, message)

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        self._last_status = int(code)
        super().send_error(code, message, explain)

    def end_headers(self):
        self._response_started = True
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        req_id = getattr(self, "_request_id", None)
        if req_id:
            self.send_header("X-Request-ID", req_id)
        extra = getattr(self, "_extra_headers", None)
        if isinstance(extra, dict):
            for hk, hv in extra.items():
                self.send_header(str(hk), str(hv))
            self._extra_headers = None
        super().end_headers()

    def _send_rate_limited(self, limiter: SlidingWindowRateLimiter, key: str):
        self._extra_headers = {"Retry-After": str(limiter.retry_after(key))}
        return self._send_json({"error": "Rate limit exceeded; retry shortly"}, status=429)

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
                return self._send_rate_limited(_COMPUTE_LIMITER, f"{path}:{client_ip}")

        # Health & readiness probes (Docker, orchestrators, load balancers)
        if path in ("/health", "/api/health", "/api/v1/health"):
            missing = _missing_for_analysis()
            return self._send_json({
                "status": "ok",
                "service": "traffic_conflict_ai",
                "ready": not missing,          # "ok" only says the server answers; analysis needs these files
                "missing": missing,
            })

        if path == "/livez":
            return self._send_json({"status": "alive", "service": "traffic_conflict_ai"}, status=200)

        if path == "/readyz":
            missing = _missing_for_analysis()
            ready = not missing
            return self._send_json(
                {
                    "status": "ready" if ready else "not_ready",
                    "service": "traffic_conflict_ai",
                    "ready": ready,
                    "missing": missing,
                },
                status=200 if ready else 503,
            )

        if path == "/metrics":
            missing = _missing_for_analysis()
            prom_text = format_prometheus_text(
                camera_statuses=GLOBAL_CAMERA_MANAGER.list_statuses(),
                ready=not missing,
            )
            body = prom_text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)
            return

        if path.startswith("/ws/"):
            return self._handle_websocket_get(path, query)

        # Enforce consistent Bearer auth across all sensitive/data GET routes (/api/*, /outputs/*, /data/*)
        if path.startswith(("/api/", "/outputs/", "/data/")):
            ok_auth, auth_err = check_bearer_auth(self.headers)
            if not ok_auth:
                return self._send_json({"error": auth_err or "Unauthorized"}, status=401)

        if path == "/api/v1/metrics":
            missing = _missing_for_analysis()
            payload = collect_json_telemetry(
                camera_statuses=GLOBAL_CAMERA_MANAGER.list_statuses(),
                ready=not missing,
            )
            return self._send_json(payload, status=200)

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
            return self._send_json(_live_telemetry())

        if path == "/api/live-stream":
            client_ip = str(getattr(self, "client_address", ("local",))[0])
            if not _COMPUTE_LIMITER.allow(f"{path}:{client_ip}"):
                return self._send_rate_limited(_COMPUTE_LIMITER, f"{path}:{client_ip}")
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
                except Exception as exc:  # noqa: BLE001
                    _LOG.debug("db_get_job failed for %s: %s", job_id, exc)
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
        if (
            server is not None
            and server.server_address[0] in ("127.0.0.1", "localhost", "::1")
            and not host_allowed(headers.get("Host"))
        ):
            # a public name that resolves to loopback would otherwise look same-origin to the browser
            self._send_json({"error": "Unrecognised Host header; add it to TCA_ALLOWED_HOSTS"}, status=403)
            return True
        starts_stream = (
            path == "/api/live-stream"
            or path.startswith("/ws/")
            or (path.startswith("/api/v1/cameras/") and path.endswith("/stream"))
        )
        if (changes_state or starts_stream) and cross_site_request(headers, changes_state or path.startswith("/ws/")):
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

        if _is_compute_post(path):
            client_ip = str(getattr(self, "client_address", ("local",))[0])
            if not _COMPUTE_LIMITER.allow(f"{path}:{client_ip}"):
                return self._send_rate_limited(_COMPUTE_LIMITER, f"{path}:{client_ip}")

        if path == "/api/v1/auth/ws-ticket":
            client_ip = str(getattr(self, "client_address", ("local",))[0])
            return self._send_json(_issue_ws_ticket(client_ip), status=200)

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
                return self._send_rate_limited(_RATE_LIMITER, f"upload:{client_ip}")
            return self._handle_upload()

        # API: Start Analysis
        if path == "/api/analyze":
            client_ip = str(getattr(self, "client_address", ("local",))[0])
            if not _RATE_LIMITER.allow(f"analyze:{client_ip}"):
                return self._send_rate_limited(_RATE_LIMITER, f"analyze:{client_ip}")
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
            while session.is_alive() or (session._latest_jpeg is not None and last_seq != session._frame_seq):      # until processing has ended
                seq, jpg_bytes = session.wait_next_jpeg(last_seq, timeout_s=0.5)
                if jpg_bytes is None or seq == last_seq:
                    if not session.is_alive():
                        break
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
            calib_dir = _outputs_dir() / job_id
            calib_dir.mkdir(parents=True, exist_ok=True)
            calib_file = calib_dir / "calib.json"
            calib_file.write_text(json.dumps(calib_payload, indent=2), encoding="utf-8")
            calib_path = str(calib_file)

        signal_rois = payload.get("signal_rois")
        signal_stop_lines = payload.get("stop_lines") if isinstance(payload.get("stop_lines"), list) else None
        try:
            signal_delay_s = float(payload.get("signal_delay_s", 2.5))
            if not math.isfinite(signal_delay_s) or signal_delay_s <= 0:
                signal_delay_s = 2.5
        except (TypeError, ValueError):
            signal_delay_s = 2.5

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
        worker_kwargs: dict[str, Any] = {}
        if signal_rois:
            worker_kwargs["signal_rois"] = signal_rois
            if signal_stop_lines is not None:
                worker_kwargs["signal_stop_lines"] = signal_stop_lines
            worker_kwargs["signal_delay_s"] = signal_delay_s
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
            **worker_kwargs,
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
        except Exception as exc:  # noqa: BLE001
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
        GLOBAL_CAMERA_MANAGER.stop_camera(LIVE_VIEW_ID)
        return self._send_json({"ok": True, "stopped": True})

    def _handle_websocket_get(self, path: str, query: dict[str, list[str]]):
        """Authenticate and upgrade WebSocket connections for /ws/v1/live-dashcam."""
        if cross_site_request(self.headers or {}, True):
            return self._send_json({"error": "Cross-site WebSocket refused"}, status=403)

        if any(k in query for k in ("token", "api_token", "api_key", "secret")):
            return self._send_json(
                {"error": "API tokens must not be passed in URL query parameters; use POST /api/v1/auth/ws-ticket"},
                status=401,
            )

        ticket_param = (query.get("ticket") or [""])[0]
        token_configured = bool(os.environ.get("TCA_API_TOKEN", "").strip())
        if ticket_param:
            if not _consume_ws_ticket(ticket_param):
                return self._send_json({"error": "Invalid or expired WebSocket ticket"}, status=401)
        elif token_configured:
            ok_auth, auth_err = check_bearer_auth(self.headers)
            if not ok_auth:
                return self._send_json({"error": auth_err or "Unauthorized: valid ws-ticket or Bearer token required"}, status=401)

        if path != "/ws/v1/live-dashcam":
            return self._send_json({"error": f"Unknown WebSocket endpoint: {path}"}, status=404)

        if not is_websocket_upgrade(self.headers):
            return self._send_json({"error": "Upgrade: websocket header required"}, status=426)

        conn_sock = getattr(self, "connection", None)
        if conn_sock is None:
            return self._send_json({"error": "WebSocket socket unavailable"}, status=500)

        ws = None
        GLOBAL_METRICS.ws_opened()
        try:
            ws = perform_server_handshake(
                conn_sock,
                self.headers,
                max_payload_bytes=MAX_WS_PAYLOAD_BYTES,
            )
            self.close_connection = True
            ws.send_json({"type": "connected", "channel": "live-dashcam", "telemetry": _live_telemetry()})
            while not ws.closed:
                msg = ws.recv_message()
                if msg is None:
                    break
                GLOBAL_METRICS.ws_message()
                opcode, payload = msg
                if opcode == OP_BINARY:
                    if len(payload) > MAX_WS_PAYLOAD_BYTES:
                        ws.send_json({"error": "Frame exceeds 10 MB limit"})
                        continue
                    ws.send_json({
                        "type": "frame_ack",
                        "bytes": len(payload),
                        "telemetry": _live_telemetry(),
                    })
                elif opcode == OP_TEXT:
                    try:
                        cmd = json.loads(payload.decode("utf-8"), parse_constant=_reject_constant)
                    except ValueError:
                        ws.send_json({"error": "Malformed WebSocket JSON"})
                        continue
                    if not isinstance(cmd, dict):
                        ws.send_json({"error": "WebSocket JSON message must be an object"})
                        continue
                    mtype = str(cmd.get("type") or "telemetry").lower()
                    if mtype == "ping":
                        ws.send_json({"type": "pong", "ts": round(time.time(), 3)})
                    else:
                        ws.send_json({"type": "telemetry", "telemetry": _live_telemetry()})
        except WebSocketError as exc:
            _LOG.debug("WebSocket /ws/v1/live-dashcam closed: %s", exc)
        finally:
            GLOBAL_METRICS.ws_closed()
            if ws is not None:
                ws.close()
        return None

    def _handle_live_stream(self, query: dict[str, list[str]]):
        """The browser's live view: a camera session that exists only while it is watched."""
        source_raw = (query.get("source", ["sample"])[0] or "sample").strip()
        mode_raw = (query.get("mode", ["balanced"])[0] or "balanced").strip().lower()
        mode = mode_raw if mode_raw in ("fast", "balanced", "accurate", "sota") else "fast"
        tracker = (query.get("tracker", [""])[0] or "").strip().lower().removesuffix(".yaml")

        cap_src, err_msg, err_status = _resolve_live_source(source_raw)
        if err_msg is not None or cap_src is None:
            return self._send_json({"error": err_msg or "Invalid stream source"}, status=err_status)

        from traffic_conflict.storage.db import list_cameras
        private = cap_src in {str(c.get("source_uri") or "") for c in list_cameras() if c.get("allow_private_network")}
        tts_cfg = get_tts_defaults()
        try:
            session = GLOBAL_CAMERA_MANAGER.start_camera(
                LIVE_VIEW_ID, source=cap_src, name="Live view", mode=mode,
                tracker=tracker if tracker in ("bytetrack", "botsort") else None,
                loop_file=str(query.get("loop", ["0"])[0]).strip().lower() in ("1", "true", "yes"),
                max_frames=_requested_frame_cap(query), allow_private_network=private,
                remote_client=get_active_remote_client(),
                tts_preset=str(tts_cfg["preset"]),
                tts_enabled=bool(tts_cfg["enabled"]),
                persist=False,
            )
        except CameraLimitError as exc:
            return self._send_json({"error": str(exc)}, status=429)
        _LIVE_VIEW["source"] = source_raw

        deadline = time.monotonic() + LIVE_START_TIMEOUT_S          # answer with an error, not an empty stream
        while session.is_alive() and session.wait_next_jpeg(0, timeout_s=0.5)[1] is None and time.monotonic() < deadline:
            pass
        state = session.snapshot()
        if state["state"] == "failed" and not state["frame"]:
            error = str(state.get("error") or "Unable to open live source")
            if error.startswith("Detector initialization failed"):
                return self._send_json({"error": "Failed to initialize detector; see the server log"}, status=500)
            return self._send_json({"error": error}, status=503)
        try:
            self._stream_camera_session(session)
        finally:
            if GLOBAL_CAMERA_MANAGER.get_session(LIVE_VIEW_ID) is session:      # not one a newer viewer started
                session.stop()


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
    rel = norm.removeprefix("data/")
    cand = _safe_child(ROOT / "data", rel)
    if cand is None:
        return None, "Forbidden: live stream path escapes data/", 403
    if not cand.is_file():
        return None, "Live stream source file not found", 404
    return str(cand), None, 200


def _detector_weights_present() -> bool:
    try:
        weights = resolve_profile_spec("balanced")["weights"]
        w_path = Path(weights)
        det_rel = Path(str(get("default", "paths", "models_detector", default="models/detector")))
        det_dir = det_rel if det_rel.is_absolute() else (ROOT / det_rel)
        if not w_path.is_absolute():
            return (ROOT / w_path).exists() or (det_dir / w_path.name).exists()
        try:
            rel = w_path.resolve().relative_to(_REPO_ROOT.resolve())
            return (ROOT / rel).exists() or (det_dir / w_path.name).exists()
        except ValueError:
            return w_path.exists() or (det_dir / w_path.name).exists()
    except Exception:  # noqa: BLE001
        return False


def _missing_for_analysis() -> list[str]:
    """What analysis needs and this installation does not have."""
    missing = []
    risk_dir = _risk_model_dir()
    active_p, _ = resolve_risk_model(default=risk_dir / "gbm.joblib")
    if ROOT != _REPO_ROOT:
        try:
            active_p = ROOT / active_p.resolve().relative_to(_REPO_ROOT.resolve())
        except (ValueError, OSError):
            pass
    has_risk = (
        active_p.is_file()
        or (risk_dir / "gbm.joblib").is_file()
        or (risk_dir / "mlp_gpu.pt").is_file()
    )
    if not has_risk:
        missing.append("risk_model")
    if not _detector_weights_present():
        missing.append("detector_weights")
    return missing


def _prewarm_models():
    try:
        _get_scorer()
        pref_exp = bool(get("detection", "prefer_exported", default=False))
        resolved = resolve_weights(resolve_profile_spec("balanced")["weights"], prefer_exported=pref_exp, prefer_finetuned=False)
        w_path = Path(resolved) if resolved else (ROOT / WEIGHTS)
        if w_path.is_file() or str(resolved).endswith(("_openvino_model", ".onnx")):
            _get_yolo(str(w_path), claim=False)
    except Exception as exc:  # noqa: BLE001
        _LOG.debug("prewarm skipped: %s", exc)


class _ApiServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"
    # Browser module graphs fire 20+ parallel HTTP/1.0 connections; TCPServer's default 5 overflows on Windows.
    request_queue_size = 128


def run_server(port: int = 8000, host: str | None = None):
    bind_host = host if host is not None else default_bind_host()
    if bind_host not in {"127.0.0.1", "localhost", "::1"}:
        api_token = os.environ.get("TCA_API_TOKEN", "").strip()
        if not api_token:
            raise RuntimeError("Refusing non-loopback bind without TCA_API_TOKEN. Configure a strong token or bind to localhost.")
        if len(api_token.encode("utf-8")) < 32:
            raise RuntimeError("Refusing non-loopback bind: TCA_API_TOKEN must be at least 32 bytes. Generate a random secret or bind to localhost.")
    configure_logging(level=logging.INFO)
    server = _ApiServer((bind_host, port), TrafficApiHandler)
    fail_interrupted_jobs()          # no worker survives a restart, so nothing can still be processing
    _apply_retention()
    threading.Thread(target=_prewarm_models, daemon=True).start()
    disp = "localhost" if bind_host in ("127.0.0.1", "0.0.0.0", "") else bind_host
    print(f"Traffic Conflict AI Server listening on http://{disp}:{port} (bind={bind_host})")
    server.serve_forever()


if __name__ == "__main__":
    # Extracted workers must share this process's job and model state.
    sys.modules["traffic_conflict.server.api_server"] = sys.modules[__name__]
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    run_server(port)
