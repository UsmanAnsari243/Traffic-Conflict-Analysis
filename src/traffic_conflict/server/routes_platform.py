"""Modular Platform API Router (/api/v1/*) covering Hardware, Cameras, Warnings, Intersections, Signals, History, Models & Colab Jobs."""
from __future__ import annotations

import json
import math
import time
import urllib.parse
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..analytics.history import build_historical_summary
from ..analytics.intersection import compare_intersection_reports, diagnose_intersection
from ..analytics.signals import analyze_signal_safety, persist_signal_observations
from ..compute.hardware import detect_hardware, resolve_compute_profile
from ..models.registry import activate_model, list_registered_models, register_model, validate_model_artifact_path
from ..pipeline.camera_manager import GLOBAL_CAMERA_MANAGER, CameraLimitError, as_offline
from .security import safe_error_message
from ..storage.db import (
    delete_camera,
    delete_intersection,
    get_camera,
    get_intersection,
    get_report,
    list_cameras,
    list_intersections,
    list_warnings,
    transaction,
    update_warning_state,
    upsert_camera,
    upsert_intersection,
)
from .security import validate_stream_url

ROOT = Path(__file__).resolve().parents[3]


def _resolve_camera_source_for_session(source_raw: str, camera_id: str | None = None) -> tuple[str | int | None, str, str | None, int]:
    """Validate camera/stream source honoring registered explicit LAN camera permissions."""
    src = (source_raw or "").strip()
    if not src:
        return None, "file", "Camera source is required", 400
    if src.isdigit():
        idx = int(src)
        if 0 <= idx <= 8:
            return idx, "webcam", None, 200
        return None, "webcam", "Webcam index must be 0..8", 400

    low = src.lower()
    if low.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        db_cams = list_cameras()
        reg_urls = {str(c.get("source_uri") or "") for c in db_cams if c.get("allow_private_network")}
        cam_rec = get_camera(camera_id) if camera_id else None
        allow_priv = bool(cam_rec and cam_rec.get("allow_private_network")) or (src in reg_urls)
        ok, err, code = validate_stream_url(src, registered_sources=reg_urls, allow_registered_private=allow_priv)
        return (src if ok else None), ("rtsp" if low.startswith("rtsp") else "http"), err, code

    norm = src.replace("\\", "/")
    if norm.startswith("/") or ":" in norm:
        return None, "file", "Local video source path must be relative inside data/", 403
    rel = norm[5:] if norm.startswith("data/") else norm
    base = (ROOT / "data").resolve()
    try:
        cand = (base / rel).resolve()
        cand.relative_to(base)
    except (ValueError, OSError):
        return None, "file", "Forbidden: source path escapes data/", 403
    if not cand.is_file():
        return None, "file", "Video file not found inside data/", 404
    return str(cand), "file", None, 200


def handle_v1_get(path: str, query: dict[str, list[str]]) -> tuple[dict[str, Any] | None, int, dict[str, Any] | None]:
    """Route /api/v1 GET endpoints. Returns (json_body, status, stream_ctx)."""
    if path == "/api/v1/system/hardware":
        hw = detect_hardware()
        active_prof = resolve_compute_profile(query.get("profile", [hw["recommended_profile"]])[0])
        return {"hardware": hw, "active_profile": active_prof}, 200, None

    if path == "/api/v1/cameras":
        return {"cameras": GLOBAL_CAMERA_MANAGER.list_statuses()}, 200, None

    if path.startswith("/api/v1/cameras/") and path.endswith("/telemetry"):
        cid = urllib.parse.unquote(path[len("/api/v1/cameras/"):-len("/telemetry")]).strip("/")
        sess = GLOBAL_CAMERA_MANAGER.get_session(cid)
        if sess is not None:
            return sess.snapshot(), 200, None
        cam = get_camera(cid)
        if cam is None:
            return {"error": "Camera not found"}, 404, None
        return as_offline(cam), 200, None

    if path.startswith("/api/v1/cameras/") and path.endswith("/stream"):
        cid = urllib.parse.unquote(path[len("/api/v1/cameras/"):-len("/stream")]).strip("/")
        sess = GLOBAL_CAMERA_MANAGER.get_session(cid)
        if sess is None or not (sess.is_alive() or sess.stopped_by_request):
            cam = get_camera(cid)
            if cam is None:
                return {"error": "Camera not found"}, 404, None
            resolved, stype, err, code = _resolve_camera_source_for_session(str(cam["source_uri"]), cid)
            if err or resolved is None:
                return {"error": err or "Invalid source"}, code, None
            start = lambda **kw: GLOBAL_CAMERA_MANAGER.get_or_start(cid, **kw)      # noqa: E731
            sess, err = _start_or_refuse(
                start,
                source=resolved,
                name=str(cam.get("name") or cid),
                source_type=stype,
                intersection_id=str(cam.get("intersection_id") or ""),
                mode=str(cam.get("profile") or "balanced"),
                loop_file=str(query.get("loop", ["1"])[0]).lower() in ("1", "true", "yes"),
                allow_private_network=bool(cam.get("allow_private_network", False)),
            )
            if err:
                return {"error": err}, 429, None
        if sess.stopped_by_request:
            return {"error": "Camera is stopped; start it again first"}, 409, None
        return None, 200, {"session": sess}

    if path == "/api/v1/warnings":
        warnings = list_warnings(
            camera_id=query.get("camera_id", [None])[0],
            intersection_id=query.get("intersection_id", [None])[0],
            state=query.get("state", [None])[0],
            severity=query.get("severity", [None])[0],
            limit=int(query.get("limit", ["100"])[0]),
        )
        return {"warnings": warnings, "count": len(warnings)}, 200, None

    if path == "/api/v1/intersections":
        return {"intersections": list_intersections()}, 200, None

    if path.startswith("/api/v1/intersections/") and "/" not in path[len("/api/v1/intersections/"):]:
        iid = urllib.parse.unquote(path[len("/api/v1/intersections/"):]).strip("/")
        item = get_intersection(iid)
        if item is None:
            return {"error": "Intersection not found"}, 404, None
        return {"intersection": item}, 200, None

    if path == "/api/v1/history":
        summary = build_historical_summary(
            camera_id=query.get("camera_id", [None])[0],
            intersection_id=query.get("intersection_id", [None])[0],
            source_kind=query.get("source_kind", [None])[0],
            start_ts=query.get("start_ts", [None])[0],
            end_ts=query.get("end_ts", [None])[0],
            event_type=query.get("event_type", [None])[0],
            severity=query.get("severity", [None])[0],
        )
        return summary, 200, None

    if path == "/api/v1/models":
        models = list_registered_models(model_type=query.get("type", [None])[0])
        return {"models": models}, 200, None

    return {"error": "Unknown API v1 endpoint"}, 404, None


def _start_or_refuse(start, **kwargs):
    try:
        return start(**kwargs), None
    except CameraLimitError as exc:
        return None, str(exc)


def handle_v1_post(path: str, payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Route /api/v1 POST endpoints."""
    if path == "/api/v1/system/profile":
        prof = str(payload.get("profile") or "balanced")
        overrides = payload.get("overrides") if isinstance(payload.get("overrides"), dict) else None
        return {"profile": resolve_compute_profile(prof, overrides)}, 200

    if path == "/api/v1/cameras":
        cid = str(payload.get("id") or f"cam_{uuid.uuid4().hex[:6]}")
        src_raw = str(payload.get("source_uri") or "")
        # Temporarily evaluate private permission requested at explicit registration
        allow_priv = bool(payload.get("allow_private_network", False))
        reg_set = {src_raw.strip()} if allow_priv and src_raw else set()
        if src_raw.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
            ok, err, code = validate_stream_url(src_raw, registered_sources=reg_set, allow_registered_private=allow_priv)
            if not ok:
                return {"error": err}, code
        saved = upsert_camera({**payload, "id": cid})
        return {"camera": saved}, 201

    if path.startswith("/api/v1/cameras/") and path.endswith("/start"):
        cid = urllib.parse.unquote(path[len("/api/v1/cameras/"):-len("/start")]).strip("/")
        cam = get_camera(cid)
        src_raw = str(payload.get("source_uri") or (cam or {}).get("source_uri") or "")
        resolved, stype, err, code = _resolve_camera_source_for_session(src_raw, cid)
        if err or resolved is None:
            return {"error": err or "Invalid camera source"}, code
        mode = str(payload.get("mode") or (cam or {}).get("profile") or "balanced")
        loop_file = bool(payload.get("loop", False))
        name = str(payload.get("name") or (cam or {}).get("name") or cid)
        iid = str(payload.get("intersection_id") or (cam or {}).get("intersection_id") or "")
        allow_priv = bool(
            payload.get("allow_private_network")
            if "allow_private_network" in payload
            else (cam or {}).get("allow_private_network", False)
        )
        upsert_camera({
            "id": cid,
            "name": name,
            "source_type": stype,
            "source_uri": src_raw,
            "intersection_id": iid,
            "profile": mode,
            "status": "connecting",
            "allow_private_network": allow_priv,
        })
        sess, err = _start_or_refuse(
            lambda **kw: GLOBAL_CAMERA_MANAGER.start_camera(cid, **kw),
            source=resolved,
            name=name,
            source_type=stype,
            intersection_id=iid,
            mode=mode,
            loop_file=loop_file,
            allow_private_network=allow_priv,
        )
        if err:
            return {"error": err}, 429
        return {"started": True, "camera_id": cid, "status": sess.snapshot(include_lists=False)}, 200

    if path.startswith("/api/v1/cameras/") and path.endswith("/stop"):
        cid = urllib.parse.unquote(path[len("/api/v1/cameras/"):-len("/stop")]).strip("/")
        stopped = GLOBAL_CAMERA_MANAGER.stop_camera(cid)
        return {"stopped": stopped, "camera_id": cid}, 200

    if path.startswith("/api/v1/warnings/") and (path.endswith("/ack") or path.endswith("/resolve")):
        action = "acknowledged" if path.endswith("/ack") else "resolved"
        wid = urllib.parse.unquote(path[len("/api/v1/warnings/"):path.rfind("/")]).strip("/")
        for s in GLOBAL_CAMERA_MANAGER.list_statuses():
            sess = GLOBAL_CAMERA_MANAGER.get_session(str(s.get("camera_id") or s.get("id") or ""))
            if sess:
                res = sess.acknowledge_warning(wid, new_state=action)
                if res:
                    return {"warning": res}, 200
        db_res = update_warning_state(wid, action)
        if db_res is None:
            return {"error": "Warning not found"}, 404
        if db_res["state"] != action:
            return {"error": f"Warning is already {db_res['state']}"}, 409
        return {"warning": db_res}, 200

    if path == "/api/v1/intersections":
        saved = upsert_intersection(payload)
        return {"intersection": saved}, 201

    if path.startswith("/api/v1/intersections/") and path.endswith("/analyze"):
        iid = urllib.parse.unquote(path[len("/api/v1/intersections/"):-len("/analyze")]).strip("/")
        inter_cfg = get_intersection(iid)
        if inter_cfg is None:
            inter_cfg = {"id": iid, "name": payload.get("name") or iid, **payload}
        job_id = str(payload.get("job_id") or "")
        safe_id = "".join(c for c in job_id if c.isalnum() or c in "_-")
        out_dir = ROOT / "outputs" / safe_id if safe_id else None
        if not safe_id or out_dir is None or not (out_dir / "trajectories.csv").is_file():
            return {"error": "Valid completed job_id with trajectories.csv is required"}, 400
        traj = pd.read_csv(out_dir / "trajectories.csv")
        events = pd.read_csv(out_dir / "events.csv") if (out_dir / "events.csv").is_file() else pd.DataFrame()
        speed_limit = float(payload.get("speed_limit_kmh") or 50.0)
        sig_timeline = payload.get("signal_timeline") if isinstance(payload.get("signal_timeline"), list) else None
        sig_summary = None
        if sig_timeline and inter_cfg.get("stop_lines"):
            sig_summary = analyze_signal_safety(
                traj,
                sig_timeline,
                inter_cfg["stop_lines"],
                events=events,
                source_mode=str(payload.get("signal_source_mode") or "manual_phase_config"),
            )
        diag = diagnose_intersection(
            traj,
            events=events,
            intersection_cfg=inter_cfg,
            signal_summary=sig_summary,
            speed_limit_kmh=speed_limit,
        )
        return {"diagnostics": diag}, 200

    if path == "/api/v1/intersections/compare":
        before_d = payload.get("before")
        after_d = payload.get("after")
        if not isinstance(before_d, dict) or not isinstance(after_d, dict):
            return {"error": "Both 'before' and 'after' diagnostic objects are required"}, 400
        return {"comparison": compare_intersection_reports(before_d, after_d)}, 200

    if path == "/api/v1/signals/analyze":
        job_id = str(payload.get("job_id") or "")
        safe_id = "".join(c for c in job_id if c.isalnum() or c in "_-")
        out_dir = ROOT / "outputs" / safe_id if safe_id else None
        if not safe_id or out_dir is None or not (out_dir / "trajectories.csv").is_file():
            return {"error": "Valid job_id with trajectories.csv is required"}, 400
        traj = pd.read_csv(out_dir / "trajectories.csv")
        sig_tl = payload.get("signal_timeline") or []
        stop_lines = payload.get("stop_lines") or []
        src_mode = str(payload.get("source_mode") or "manual_phase_config")
        res = analyze_signal_safety(traj, sig_tl, stop_lines, source_mode=src_mode)
        if sig_tl:
            persist_signal_observations(str(payload.get("camera_id") or safe_id), str(payload.get("intersection_id") or ""), sig_tl)
        return {"signal_analysis": res}, 200

    if path == "/api/v1/models/activate":
        mid = str(payload.get("model_id") or "")
        if not mid:
            return {"error": "model_id is required"}, 400
        try:
            activated = activate_model(mid)
            return {"ok": True, "active_model": activated}, 200
        except (KeyError, FileNotFoundError, ValueError) as exc:
            return {"error": safe_error_message(exc, "Invalid model request")}, 400

    if path == "/api/v1/models/register":
        mpath = str(payload.get("path") or "")
        mtype = str(payload.get("model_type") or "risk")
        sha = str(payload.get("sha256") or "").strip().lower()
        if not sha:
            return {"error": "sha256 of the model file is required: it is checked before the file is loaded"}, 400
        try:
            validated_p = validate_model_artifact_path(mpath, model_type=mtype)
            reg = register_model(
                validated_p,
                expected_sha256=sha,
                model_type=mtype,
                version=payload.get("version"),
                provenance=str(payload.get("provenance") or "imported"),
                activate=bool(payload.get("activate", False)),
                run_smoke=True,
            )
            return {"ok": True, "model": reg}, 201
        except (FileNotFoundError, ValueError) as exc:
            return {"error": safe_error_message(exc, "Invalid model request")}, 400

    if path == "/api/v1/compute/colab-bundle":
        job_id = f"colab_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        job_spec = {
            "job_id": job_id,
            "job_type": str(payload.get("job_type") or "retrain_and_export"),
            "backend": str(payload.get("backend") or "auto"),
            "dataset": str(payload.get("dataset") or "hybrid"),
            "export_detector": bool(payload.get("export_detector", True)),
            "hardware_local": detect_hardware(),
            "commands": [
                "python scripts/colab_train_and_serve.py --check",
                "python scripts/colab_train_and_serve.py --install-extras --retrain --backend auto",
                "python scripts/colab_train_and_serve.py --export-detector --export-format onnx",
            ],
        }
        out_dir = ROOT / "outputs" / "colab_jobs"
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / f"{job_id}_job.json"
        manifest_path.write_text(json.dumps(job_spec, indent=2), encoding="utf-8")
        with transaction() as conn:
            conn.execute(
                """
                INSERT INTO compute_jobs (job_id, job_type, target_env, status, config_json, artifacts_json, created_at, updated_at)
                VALUES (?, ?, 'colab', 'prepared', ?, ?, datetime('now'), datetime('now'))
                """,
                (job_id, job_spec["job_type"], json.dumps(job_spec), json.dumps({"manifest": str(manifest_path.relative_to(ROOT))})),
            )
        return {"ok": True, "job": job_spec, "manifest_path": str(manifest_path.relative_to(ROOT))}, 201

    return {"error": "Unknown API v1 POST endpoint"}, 404


def handle_v1_delete(path: str) -> tuple[dict[str, Any], int]:
    """Route /api/v1 DELETE endpoints."""
    if path.startswith("/api/v1/cameras/"):
        cid = urllib.parse.unquote(path[len("/api/v1/cameras/"):]).strip("/")
        GLOBAL_CAMERA_MANAGER.remove_camera(cid)
        ok = delete_camera(cid)
        return ({"deleted": True, "id": cid}, 200) if ok else ({"error": "Camera not found"}, 404)
    if path.startswith("/api/v1/intersections/"):
        iid = urllib.parse.unquote(path[len("/api/v1/intersections/"):]).strip("/")
        ok = delete_intersection(iid)
        return ({"deleted": True, "id": iid}, 200) if ok else ({"error": "Intersection not found"}, 404)
    return {"error": "Unknown DELETE endpoint"}, 404
