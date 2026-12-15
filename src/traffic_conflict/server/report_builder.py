"""Report payload assembly helpers extracted from ``api_server`` (ARCH-3)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from traffic_conflict.classification.conflict_types import classify, classify_subtype
from traffic_conflict.explainability.explainer import _kinematic_override_reason
from traffic_conflict.risk.evt import enrich_safety_indicators, evt_safety_summary
from traffic_conflict.risk.features import FEATURES, ensure_feature_columns
from traffic_conflict.risk.scorer import risk_tier, rule_components, tier_thresholds
from traffic_conflict.server.assessment import NOT_EVALUATED, assess
from traffic_conflict.trajectory.motion import EGO_TRACK_ID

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


def _srv():
    from traffic_conflict.server import api_server

    return api_server


def _label(tid: int) -> str:
    return "Host Vehicle" if tid == EGO_TRACK_ID else f"#{tid}"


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
    return [
        {
            "factor": FEATURE_LABELS.get(k, k),
            "feature": k,
            "impact": f"{100 * v / s:.0f}% of SHAP risk attribution",
        }
        for k, v in ranked
    ]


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
            max_sec = (
                round(float(raw_max_sec), 1)
                if (raw_max_sec is not None and pd.notna(raw_max_sec) and np.isfinite(float(raw_max_sec)))
                else 0.0
            )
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
    raw_rm = row0["risk_model"] if "risk_model" in synth.columns else None
    try:
        rm_f = float(raw_rm) if (raw_rm is not None and pd.notna(raw_rm)) else None
        rm_val = rm_f if (rm_f is not None and np.isfinite(rm_f)) else None
    except (TypeError, ValueError):
        rm_val = None

    synth["event_id"] = f"{job_id}_peak"
    synth["scene_id"] = str(row0["scene_id"]) if "scene_id" in synth.columns and pd.notna(row0["scene_id"]) else job_id
    synth["pair_id"] = str(row0["pair_id"]) if "pair_id" in synth.columns and pd.notna(row0["pair_id"]) else f"{tid_a}_{tid_b}"
    synth["t_peak"] = t_peak
    synth["t_start"] = t_peak
    synth["t_end"] = t_peak
    synth["risk_peak"] = risk_peak
    synth["risk_model_peak"] = rm_val
    synth["risk_level"] = risk_tier(risk_peak)
    synth["min_ttc"] = float(row0["ttc"]) if "ttc" in synth.columns and pd.notna(row0["ttc"]) else float("inf")

    cls_in = synth.copy()
    for col in ("heading_diff", "abs_lat", "lateral_closing"):
        if col not in cls_in.columns:
            cls_in[col] = 0.0
    synth["conflict_type"] = classify(cls_in, risk_col="risk_peak", risk_threshold=th["medium"]).astype(str)
    synth["subtype"] = classify_subtype(cls_in, risk_col="risk_peak", risk_threshold=th["medium"]).astype(str)

    explainer = _srv()._get_explainer()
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


def _video_duration(video_path: str, fps: float) -> float:
    cap = cv2.VideoCapture(str(video_path))
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) if cap.isOpened() else 0
    cap.release()
    return float(n) / fps if n and fps else 0.0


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
    srv = _srv()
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
            rm_peak_val = _finite_opt(getattr(r, "risk_model_peak", rm_attr), 1)
            event_list.append({
                "event_id": str(r.event_id),
                "track_a": tid_a,
                "track_b": tid_b,
                "track_a_label": tid_a_name,
                "track_b_label": tid_b_name,
                "track_a_cls": ca,
                "track_b_cls": cb,
                "vru_involved": bool(
                    getattr(r, "vru_involved", False)
                    or ca in ("person", "bicycle", "motorcycle")
                    or cb in ("person", "bicycle", "motorcycle")
                ),
                "time_s": round(float(r.t_peak), 2),
                "t_start": round(float(getattr(r, "t_start", r.t_peak)), 2),
                "t_end": round(float(getattr(r, "t_end", r.t_peak)), 2),
                "risk_score": round(float(r.risk_peak), 1),
                "risk_model_peak": rm_peak_val,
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
    dev_spec = srv.get_device_spec()
    device_name = "cuda" if dev_spec.get("device") != "cpu" else "cpu"
    traffic_analytics = srv.compute_traffic_analytics(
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
        "calibration_quality": motion_info.get("calibration_quality"),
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
    base_report["intersection_diagnostics"] = srv.diagnose_intersection(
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
    base_report["calibration_diagnostics"] = srv.compute_calibration_diagnostics(base_report)
    try:
        # an unassessed clip must not enter the trends as time observed with no conflicts
        if record_history and assessment["status"] != "not_evaluated":
            srv.record_audit_history(base_report, camera_id=cam_id_str, intersection_id=int_id_str)
    except Exception:  # noqa: BLE001
        srv._LOG.debug("record_audit_history failed", exc_info=True)
    return base_report
