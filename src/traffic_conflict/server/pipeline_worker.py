"""Video pipeline orchestration, job listing, and fast analytics recomputation extracted from ``api_server`` (ARCH-3)."""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from traffic_conflict.analytics.signals import (
    analyze_signal_safety,
    extract_signal_timeline_from_video_rois,
    persist_signal_observations,
)
from traffic_conflict.counterfactual.interventions import evaluate_signal_intervention
from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.pipeline.run_pipeline import score_trajectories
from traffic_conflict.risk.annotations import audit_trajectory_quality
from traffic_conflict.risk.evt import enrich_safety_indicators
from traffic_conflict.risk.features import add_features
from traffic_conflict.risk.scorer import kinematic_adjust, rule_score
from traffic_conflict.server.assessment import assessment_of, without_unassessed_scores
from traffic_conflict.server.security import safe_error_message
from traffic_conflict.utils.config import get
from traffic_conflict.utils.io import TRAJ_COLUMNS


def _srv():
    from traffic_conflict.server import api_server

    return api_server


def _risk_model_dir(root: Path) -> Path:
    rel = Path(str(get("default", "paths", "models_risk", default="models/risk")))
    return rel if rel.is_absolute() else (root / rel)


def _outputs_dir(root: Path) -> Path:
    rel = Path(str(get("default", "paths", "outputs", default="outputs")))
    return rel if rel.is_absolute() else (root / rel)


def _make_signal_score_fn(scorer: Any, zone: Any = None):
    def _score_fn(tj: pd.DataFrame) -> pd.DataFrame:
        if scorer is not None:
            return score_trajectories(tj, scorer, zone=zone)
        f = enrich_safety_indicators(add_features(build_pairs(tj), zone))
        if len(f):
            f["risk"] = kinematic_adjust(f, rule_score(f))
        else:
            f["risk"] = []
        return f

    return _score_fn


def run_pipeline_worker(
    job_id: str,
    video_path: str,
    calib_path: str | None = None,
    mode: str = "fast",
    tripwires: list[dict] | None = None,
    speed_limit_kmh: float = 50.0,
    camera_id: str = "",
    intersection_id: str = "",
    signal_rois: list[dict[str, Any]] | dict[str, Any] | None = None,
    signal_stop_lines: list[dict[str, Any]] | None = None,
    signal_delay_s: float = 2.5,
):
    """Background worker that runs the full 8-stage video analysis pipeline."""
    srv = _srv()
    t_start = time.time()
    try:
        srv._store_job(job_id, {
            "status": "processing",
            "progress": 8,
            "step": "Inspecting video stream metadata...",
            "stage": "ingest",
            "elapsed_s": 0.0,
            "job_id": job_id,
            "camera_id": str(camera_id or ""),
            "intersection_id": str(intersection_id or ""),
            "video_filename": Path(video_path).name,
            "video_path": srv._public_path(video_path),
            "mode": str(mode or "balanced"),
        })

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        cap.release()

        warnings: list[str] = []
        model_p, _ = srv.resolve_risk_model(default=_risk_model_dir(srv.ROOT) / "gbm.joblib")
        if not model_p.exists():
            raise FileNotFoundError(
                f"Risk model {model_p.name} is missing (models are not in git). "
                "Train it first: python scripts/train_risk.py --label label_ssm"
            )
        mismatch = srv.model_metadata_mismatch(model_p)
        if mismatch:
            warnings.append(mismatch)

        # 1. Run SOTA Multi-Scale Detection & Tracking via shared profile spec
        spec = srv.resolve_profile_spec(str(mode or "balanced").lower())
        profile = spec["profile"]
        det_weights = spec["weights"]
        det_name = spec["model_label"]
        trk_algo = spec["tracker_label"]
        trk_cfg = spec["tracker"]
        imgsz = int(spec["imgsz"])
        multiscale = bool(spec["multiscale"])
        conf_thr = float(spec["conf"])
        vid_stride = max(1, int(fps // 30.0)) if (profile == "fast" and fps > 55.0) else 1

        srv._update_job(
            job_id,
            progress=14,
            stage="detect",
            step=f"Loading {det_name} + {trk_algo} ({w}x{h} @ {fps:.0f} fps, {imgsz}px{' horizon-zoom' if multiscale else ''})...",
            elapsed_s=round(time.time() - t_start, 1),
        )

        def on_detect_progress(cur_f: int, tot_f: int):
            frac = min(1.0, cur_f / max(tot_f, 1))
            srv._update_job(
                job_id,
                progress=15 + int(frac * 40),
                step=f"Detecting & tracking road users [{det_name}+{trk_algo}] (frame {cur_f} / {tot_f})...",
                elapsed_s=round(time.time() - t_start, 1),
            )

        detector = f"{det_name}+{trk_algo} ({profile})"
        try:
            yolo_model = srv._get_yolo(det_weights)
            tracks, _ = srv.track_video(
                video_path, scene_id=job_id, weights=det_weights, conf=conf_thr, tracker=trk_cfg,
                imgsz=imgsz, vid_stride=vid_stride, model=yolo_model,
                densify=True, progress_cb=on_detect_progress, multiscale=multiscale,
            )
        except Exception as exc:
            # a failed detector must fail the job: an empty result would be rated SAFE
            raise RuntimeError(f"YOLO detection failed ({type(exc).__name__}: {exc}).") from exc

        if tracks.empty:
            srv._note_no_road_users(warnings)

        # 2. Camera Homography & Trajectory Smoothing
        srv._update_job(
            job_id,
            progress=58,
            stage="project",
            step="Projecting camera pixels to ground-plane metres...",
            elapsed_s=round(time.time() - t_start, 1),
        )

        active_area = None
        zone = None
        pixel_pts = None
        world_pts = None
        has_calib = bool(calib_path and Path(calib_path).exists())
        auto_calibrated = False
        if has_calib:
            H = srv.load_homography(calib_path)       # calibrated on full-frame pixels: keep them
            try:
                calib_data = json.loads(Path(calib_path).read_text(encoding="utf-8"))
                zone = calib_data.get("zone_world")
                if zone is None and isinstance(calib_data.get("zone_pts"), list) and len(calib_data["zone_pts"]) >= 3:
                    zone = np.round(srv.pixels_to_metres(H, calib_data["zone_pts"]), 3).tolist()
                if not tripwires and isinstance(calib_data.get("tripwires"), list):
                    tripwires = calib_data.get("tripwires")
                if isinstance(calib_data.get("pixel_pts"), list):
                    pixel_pts = calib_data.get("pixel_pts")
                if isinstance(calib_data.get("world_pts"), list):
                    world_pts = calib_data.get("world_pts")
            except (OSError, ValueError, TypeError):
                zone = None
        else:
            # black bars (common in re-shared clips) are not part of the road view
            active_area = srv.detect_active_area(video_path)
            aw, ah = (active_area[2] - active_area[0], active_area[3] - active_area[1]) if active_area else (w, h)
            calib_tracks = tracks
            if active_area is not None and not tracks.empty:
                calib_tracks = tracks.copy()
                calib_tracks[["x1", "x2"]] = (calib_tracks[["x1", "x2"]] - active_area[0]).clip(0, aw)
                calib_tracks[["y1", "y2"]] = (calib_tracks[["y1", "y2"]] - active_area[1]).clip(0, ah)
            calib_tracks_clean, _ = srv.filter_ego_tracks(calib_tracks, aw, ah) if not calib_tracks.empty else (calib_tracks, set())
            H = srv.auto_estimate_homography(video_path, calib_tracks_clean, aw, ah, active_area=active_area)
            H_def = srv.default_homography(aw, ah)
            auto_calibrated = bool(H is not None and H_def is not None and not np.allclose(H, H_def, atol=1e-4))
            if auto_calibrated:
                warnings.append(
                    "No camera calibration supplied: vanishing-point pinhole perspective auto-calibration "
                    "applied, assuming a lens focal length of 0.78 x image width (distances and "
                    "speeds are approximate)."
                )
            else:
                warnings.append(
                    "No camera calibration supplied: a generic road perspective was assumed, so "
                    "distances and speeds are approximate."
                )

        calibration_mode = (
            "manual_4pt_homography" if has_calib
            else "auto_vp_pinhole" if auto_calibrated else "default_perspective"
        )
        motion_info: dict[str, Any] = {"calibration_mode": calibration_mode}
        if has_calib and H is not None:
            cq = srv.evaluate_calibration_quality(H, pixel_pts=pixel_pts, world_pts=world_pts, img_w=w, img_h=h)
            motion_info["calibration_quality"] = cq
            if cq.get("warning"):
                warnings.append(str(cq["warning"]))

        traj = srv.tracks_to_trajectories(
            tracks, H, fps, video_path=video_path, frame_dims=(w, h), info=motion_info,
            active_area=active_area, auto_scale=(not has_calib and not auto_calibrated),
        )
        motion_info["auto_calibrated"] = auto_calibrated
        warnings.extend(motion_info.get("warnings", []))
        if traj.empty:
            traj = pd.DataFrame(columns=TRAJ_COLUMNS)
            warnings.append("No vehicle was tracked long enough (>= 0.5 s) inside the analysable road area.")
        traj["scene_id"] = job_id
        traj_audit = audit_trajectory_quality(traj)
        traj.attrs["trajectory_quality_audit"] = traj_audit
        motion_info["trajectory_quality_audit"] = traj_audit
        if not zone and not traj.empty:
            warnings.append(
                "No conflict zone was drawn, so it is inferred from crossing paths. The risk model was "
                "trained on simulated junctions, where the zone was the junction outline and traffic "
                "density was usually far higher than in a video, so read its scores with care."
            )

        # 3. Risk Scoring, TreeSHAP & Counterfactuals (cached scorer & explainer)
        srv._update_job(
            job_id,
            progress=70,
            stage="score",
            step="Computing calibrated ML risk, SHAP causes & counterfactuals...",
            elapsed_s=round(time.time() - t_start, 1),
        )

        out_dir = _outputs_dir(srv.ROOT) / job_id
        out_dir.mkdir(parents=True, exist_ok=True)

        scorer = srv._get_scorer()
        explainer = srv._get_explainer()
        pairs, events = srv.analyse(
            traj, str(model_p), str(out_dir), zone=zone,
            event_threshold=srv.tier_thresholds()["medium"],
            n_counterfactuals=3, compute_min_cut=False,
            scorer=scorer, explainer=explainer,
        )

        # 4. Render Annotated Video with Multi-Vehicle Risk & Speed HUD
        srv._update_job(
            job_id,
            progress=76,
            stage="render",
            step="Encoding annotated HD H.264 video with risk HUD...",
            elapsed_s=round(time.time() - t_start, 1),
        )

        def on_render_progress(cur_f: int, tot_f: int):
            frac = min(1.0, cur_f / max(tot_f, 1))
            srv._update_job(
                job_id,
                progress=76 + int(frac * 20),
                step=f"Rendering annotated HUD video (frame {cur_f} / {tot_f})...",
                elapsed_s=round(time.time() - t_start, 1),
            )

        annotated_mp4 = out_dir / "annotated.mp4"
        try:
            srv.render_video(
                video_path, tracks, events, str(annotated_mp4),
                traj=traj, pairs=pairs, max_width=1280, progress_cb=on_render_progress, H=H,
            )
        except Exception as exc:  # noqa: BLE001
            srv._LOG.exception("unhandled error")
            warnings.append(
                f"Annotated video rendering failed ({safe_error_message(exc, type(exc).__name__)}); "
                "showing the original footage."
            )
            shutil.copyfile(video_path, annotated_mp4)

        # 5. Build & Persist Final Report (before flagging completion, so /api/report never 404s or loses state)
        cf_path = out_dir / "counterfactuals.csv"
        cf = pd.read_csv(cf_path) if cf_path.exists() else pd.DataFrame()
        report = srv._build_report_dict(
            job_id, video_path, events, pairs, traj, fps,
            counterfactuals=cf, warnings=warnings, motion_info=motion_info,
            detector=detector, zone=zone, tripwires=tripwires, speed_limit_kmh=speed_limit_kmh,
            camera_id=camera_id, intersection_id=intersection_id,
        )
        report["trajectory_quality_audit"] = traj_audit
        if signal_rois:
            sig_tl = extract_signal_timeline_from_video_rois(str(video_path), signal_rois)
            stop_lines_eff = signal_stop_lines if isinstance(signal_stop_lines, list) else (tripwires or [])
            sig_res = analyze_signal_safety(
                traj,
                sig_tl,
                stop_lines_eff,
                events=events,
                source_mode="visual_roi_heuristic",
            )
            sig_res["measured_from_roi"] = True
            sig_res["signal_rois"] = signal_rois
            if sig_tl:
                try:
                    persist_signal_observations(str(camera_id or job_id), str(intersection_id or ""), sig_tl)
                except Exception:  # noqa: BLE001
                    srv._LOG.debug("persist_signal_observations failed", exc_info=True)
            report["signal_analysis"] = sig_res
            report["signal_timeline"] = sig_tl
            if events is not None and not events.empty:
                report["signal_intervention"] = evaluate_signal_intervention(
                    traj,
                    events,
                    _make_signal_score_fn(scorer, zone=zone),
                    delay_s=float(signal_delay_s or 2.5),
                    signal_source="visual_roi_heuristic",
                )
        report["analysis_seconds"] = round(time.time() - t_start, 2)
        report.update(srv._risk_model_used(scorer))
        (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        srv._store_report(job_id, report)
        srv._update_job(
            job_id,
            progress=100,
            stage="done",
            step="Analysis completed!",
            elapsed_s=report["analysis_seconds"],
            warnings=warnings,
            report_path=f"outputs/{job_id}/report.json",
            status="completed",
        )

    except Exception as exc:  # noqa: BLE001
        srv._LOG.exception("unhandled error")
        srv._store_job(job_id, {
            "status": "failed",
            "progress": 100,
            "stage": "failed",
            "step": f"Error during analysis: {safe_error_message(exc, 'see the server log')}",
            "elapsed_s": round(time.time() - t_start, 1),
            "error": safe_error_message(exc, "Analysis failed; see the server log"),
        })
    finally:
        srv._prune_raw_uploads()
        srv._apply_retention()


def _list_recent_jobs(limit: int = 12) -> list[dict[str, Any]]:
    """Collect active in-memory jobs plus disk-persisted video audit reports from outputs/*/report.json."""
    srv = _srv()
    items: dict[str, dict[str, Any]] = {}
    out_root = _outputs_dir(srv.ROOT)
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
                    **srv._audit_counts(rep),
                    "video_duration_s": rep.get("video_duration_s", 0.0),
                    "analysis_seconds": rep.get("analysis_seconds"),
                    "mtime": rep_file.stat().st_mtime,
                }
            except (OSError, ValueError):
                continue
            if len(items) >= limit:
                break
    with srv._STATE_LOCK:
        jobs_snap = list(srv.JOBS.items())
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


def _reanalyze_analytics(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Recompute traffic engineering analytics from persisted CSVs without rerunning YOLO."""
    srv = _srv()
    job_id = str(payload.get("job_id") or "")
    safe_id = "".join(c for c in job_id if c.isalnum() or c in "_-")
    if not job_id or safe_id != job_id:
        return {"error": "Invalid job_id"}, 400

    out_dir = srv._safe_child(_outputs_dir(srv.ROOT), safe_id)
    traj_path = (out_dir / "trajectories.csv") if out_dir is not None else None
    if out_dir is None or traj_path is None or not traj_path.is_file():
        return {"error": "Trajectories not found for job_id"}, 404

    traj = pd.read_csv(traj_path)
    events_path = out_dir / "events.csv"
    events = pd.read_csv(events_path) if events_path.is_file() else pd.DataFrame()

    existing = srv._get_report(job_id) or {"job_id": job_id}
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

    traj_audit = audit_trajectory_quality(traj)
    ta = srv.compute_traffic_analytics(
        traj,
        events=events,
        tripwires=tripwires,
        zone_world=zone_world,
        speed_limit_kmh=speed_limit_kmh,
        duration_s=existing.get("video_duration_s"),
    )
    updated = dict(existing)
    updated["traffic_analytics"] = ta
    updated["trajectory_quality_audit"] = traj_audit
    if "zone_world" in payload:
        bev = dict(updated.get("bev_map") or {})
        bev["zone"] = zone_world
        updated["bev_map"] = bev

    raw_sig_rois = payload.get("signal_rois")
    sig_tl = payload.get("signal_timeline") if isinstance(payload.get("signal_timeline"), list) else None
    sig_source = str(payload.get("signal_source_mode") or "manual_phase_config")
    if raw_sig_rois and not sig_tl:
        raw_vp = str(payload.get("video_path") or "").strip()
        cand_vp = None
        if raw_vp:
            rel_vp = raw_vp.replace("\\", "/").removeprefix("data/")
            cand_vp = srv._safe_child(srv.ROOT / "data", rel_vp)
        if cand_vp is None or not cand_vp.is_file():
            vname = str(existing.get("video_filename") or "").strip()
            if vname:
                cand_vp = srv._safe_child(srv.ROOT / srv.UPLOAD_DIR, Path(vname).name)
        if cand_vp is not None and cand_vp.is_file():
            sig_tl = extract_signal_timeline_from_video_rois(
                str(cand_vp),
                raw_sig_rois,
                sample_hz=float(payload.get("sample_hz") or 2.0),
            )
            sig_source = "visual_roi_heuristic"
    if sig_tl or raw_sig_rois:
        stop_lines_eff = payload.get("stop_lines") if isinstance(payload.get("stop_lines"), list) else (tripwires or [])
        sig_res = analyze_signal_safety(
            traj,
            sig_tl or [],
            stop_lines_eff,
            events=events,
            source_mode=sig_source,
        )
        if raw_sig_rois:
            sig_res["measured_from_roi"] = True
            sig_res["signal_rois"] = raw_sig_rois
        updated["signal_analysis"] = sig_res
        if sig_tl:
            updated["signal_timeline"] = sig_tl
        if not events.empty and payload.get("evaluate_signal_intervention", True):
            scorer = srv._get_scorer()
            updated["signal_intervention"] = evaluate_signal_intervention(
                traj,
                events,
                _make_signal_score_fn(scorer, zone=zone_world),
                delay_s=float(payload.get("signal_delay_s") or 2.5),
                signal_source=sig_source,
            )

    (out_dir / "report.json").write_text(json.dumps(updated, indent=2), encoding="utf-8")
    srv._store_report(job_id, updated)
    resp_body: dict[str, Any] = {
        "ok": True,
        "job_id": job_id,
        "traffic_analytics": ta,
        "trajectory_quality_audit": traj_audit,
    }
    if "signal_analysis" in updated and (sig_tl or raw_sig_rois):
        resp_body["signal_analysis"] = updated["signal_analysis"]
    if "signal_intervention" in updated and (sig_tl or raw_sig_rois):
        resp_body["signal_intervention"] = updated["signal_intervention"]
    return resp_body, 200
