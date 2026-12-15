"""First-Class Intersection Intelligence: geometry, movement taxonomy, conflict matrix, queues & diagnostics."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

from .traffic_stats import (
    is_high_risk,
    PARKED_SPEED_MPS,
    VRU_CLASSES,
    _classify_turn,
    _point_to_quadrant,
    _prepare_trajectories,
    _parked_track_keys,
    _track_end_vectors,
    _track_mode_classes,
    compute_traffic_analytics,
)


def _segments_intersect_p(p1: tuple[float, float], p2: tuple[float, float], q1: tuple[float, float], q2: tuple[float, float]) -> bool:
    """2D closed-segment intersection helper."""
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])

    d1 = ccw(q1, q2, p1)
    d2 = ccw(q1, q2, p2)
    d3 = ccw(p1, p2, q1)
    d4 = ccw(p1, p2, q2)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    return False


def _pts_in_poly(pts: np.ndarray, poly: list | np.ndarray) -> np.ndarray:
    if len(pts) == 0 or not poly or len(poly) < 3:
        return np.zeros(len(pts), dtype=bool)
    return MplPath(np.asarray(poly, dtype=float)[:, :2]).contains_points(pts)


def classify_movements(
    non_ego: pd.DataFrame,
    parked_keys: set[tuple[str, Any]],
    track_cls: dict[tuple[str, Any], str],
    intersection_cfg: dict[str, Any] | None = None,
) -> tuple[dict[tuple[str, Any], dict[str, Any]], list[dict[str, Any]]]:
    """Classify each active track into origin/destination/turning movement & VRU crossing type."""
    if non_ego.empty:
        return {}, []
    active = non_ego[~non_ego["_key"].isin(parked_keys)]
    if active.empty:
        return {}, []

    cfg = intersection_cfg or {}
    approaches = cfg.get("approaches") or []
    crosswalks = cfg.get("crosswalks") or []
    has_geom = bool(approaches)

    cx = 0.5 * (float(active["x"].min()) + float(active["x"].max()))
    cy = 0.5 * (float(active["y"].min()) + float(active["y"].max()))

    def _match_approach(x: float, y: float, fallback_vec: np.ndarray) -> tuple[str, str]:
        if approaches:
            for app in approaches:
                poly = app.get("polygon")
                if poly and len(poly) >= 3 and _pts_in_poly(np.array([[x, y]]), poly)[0]:
                    return str(app.get("name") or app.get("id") or "Unknown"), "geometry_matched"
        return _point_to_quadrant(x - cx, y - cy, fallback_vec=fallback_vec), "auto_quadrant_inferred"

    track_movements: dict[tuple[str, Any], dict[str, Any]] = {}
    counts: dict[tuple[str, str, str], dict[str, Any]] = {}

    for key, grp in active.groupby("_key", sort=False):
        if len(grp) < 2:
            continue
        cls_name = track_cls.get(key, "car")
        pts = grp[["x", "y"]].to_numpy(dtype=float)
        vx = grp["vx"].to_numpy(dtype=float)
        vy = grp["vy"].to_numpy(dtype=float)
        v_in, v_out = _track_end_vectors(pts, vx, vy)

        src, src_mode = _match_approach(float(pts[0, 0]), float(pts[0, 1]), -v_in)
        dst, _ = _match_approach(float(pts[-1, 0]), float(pts[-1, 1]), v_out)

        in_crosswalk = False
        for cw in crosswalks:
            poly = cw.get("polygon") if isinstance(cw, dict) else cw
            if poly and np.any(_pts_in_poly(pts, poly)):
                in_crosswalk = True
                break

        if cls_name == "person":
            mv = "pedestrian_crossing" if (in_crosswalk or len(pts) >= 3) else "pedestrian_movement"
        elif cls_name == "bicycle":
            mv = "bicycle_crossing" if in_crosswalk else _classify_turn(v_in, v_out)
        else:
            # Check U-turn (> 145 deg reversal)
            n1 = float(np.linalg.norm(v_in))
            n2 = float(np.linalg.norm(v_out))
            if n1 > 0.3 and n2 > 0.3:
                dot = float(np.clip(np.dot(v_in / n1, v_out / n2), -1.0, 1.0))
                if math.degrees(math.acos(dot)) >= 140.0 and src == dst:
                    mv = "u_turn"
                else:
                    mv = _classify_turn(v_in, v_out)
            else:
                mv = _classify_turn(v_in, v_out)

        label = f"{src} -> {dst} ({mv})"
        info = {
            "track_id": key[1],
            "cls": cls_name,
            "origin": src,
            "destination": dst,
            "movement": mv,
            "movement_label": label,
            "provenance": "geometry_matched" if (has_geom and src_mode == "geometry_matched") else "auto_quadrant_inferred",
            "mean_speed_kmh": round(float(grp["speed"].mean()) * 3.6, 1),
        }
        track_movements[key] = info

        bucket = counts.setdefault(
            (src, dst, mv),
            {"origin": src, "destination": dst, "movement": mv, "label": label, "count": 0, "by_class": {}, "mean_speed_kmh": []},
        )
        bucket["count"] += 1
        bucket["by_class"][cls_name] = bucket["by_class"].get(cls_name, 0) + 1
        bucket["mean_speed_kmh"].append(float(grp["speed"].mean()) * 3.6)

    summary = []
    for rec in sorted(counts.values(), key=lambda x: (-x["count"], x["origin"], x["destination"])):
        spds = rec.pop("mean_speed_kmh")
        rec["mean_speed_kmh"] = round(float(np.mean(spds)), 1) if spds else 0.0
        summary.append(rec)
    return track_movements, summary


def _longest_stay(samples: pd.DataFrame, max_gap_s: float = 0.5) -> pd.Series:
    """Longest unbroken time each user spends in these samples."""
    ordered = samples.sort_values(["_key", "t"])
    new_stay = (ordered["_key"] != ordered["_key"].shift()) | (ordered["t"].diff() > max_gap_s)
    stays = ordered.groupby(new_stay.cumsum()).agg(key=("_key", "first"), start=("t", "min"), end=("t", "max"))
    return (stays.end - stays.start).groupby(stays.key).max()


def analyze_queues_and_congestion(
    non_ego: pd.DataFrame,
    parked_keys: set[tuple[str, Any]],
    track_cls: dict[tuple[str, Any], str],
    intersection_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze queues, stop-and-go congestion, spillback, and crosswalk blocking.

    Distinguishes moving-then-queued active vehicles from permanently stationary roadside parked cars.
    """
    if non_ego.empty:
        return {
            "max_queue_vehicles": 0,
            "mean_queue_vehicles": 0.0,
            "max_queue_length_m": 0.0,
            "queue_spillback_events": 0,
            "crosswalk_blockage_events": 0,
            "stop_and_go_share": 0.0,
            "congestion_index": 0.0,
            "mean_delay_proxy_s": 0.0,
            "by_zone": [],
            "measurement_note": "No non-ego trajectories available for queue analysis.",
        }

    cfg = intersection_cfg or {}
    queue_zones = cfg.get("queue_zones") or []
    crosswalks = cfg.get("crosswalks") or []
    conflict_zones = cfg.get("conflict_zones") or []

    # Exclude permanently parked roadside cars unless observed decelerating/re-accelerating inside flow
    active = non_ego[(~non_ego["_key"].isin(parked_keys)) & (~non_ego["cls"].isin({"person"}))].copy()
    if active.empty:
        return {
            "max_queue_vehicles": 0,
            "mean_queue_vehicles": 0.0,
            "max_queue_length_m": 0.0,
            "queue_spillback_events": 0,
            "crosswalk_blockage_events": 0,
            "stop_and_go_share": 0.0,
            "congestion_index": 0.0,
            "mean_delay_proxy_s": 0.0,
            "by_zone": [],
            "measurement_note": "Only parked/pedestrian objects observed; zero motorized queue.",
        }

    # Queued state: speed <= 2.2 m/s (<= 8 km/h) for active motorized users
    queued = active[active["speed"] <= 2.2].copy()
    stop_share = float((active["speed"] <= 2.2).mean())

    # Time-grouped queue counts & spatial span per approach/quadrant (clustered within 25 m)
    max_q = 0
    mean_q = 0.0
    max_span_m = 0.0
    if not queued.empty:
        approaches_cfg = cfg.get("approaches") or []
        cx_all = 0.5 * (float(active["x"].min()) + float(active["x"].max()))
        cy_all = 0.5 * (float(active["y"].min()) + float(active["y"].max()))

        def _queue_approach_bucket(x_val: float, y_val: float) -> str:
            if approaches_cfg:
                for app in approaches_cfg:
                    poly = app.get("polygon") if isinstance(app, dict) else None
                    if poly and len(poly) >= 3 and _pts_in_poly(np.array([[x_val, y_val]]), poly)[0]:
                        return str(app.get("name") or app.get("id") or "Approach")
            return _point_to_quadrant(x_val - cx_all, y_val - cy_all)

        queued = queued.copy()
        queued["_approach"] = [
            _queue_approach_bucket(float(x_v), float(y_v))
            for x_v, y_v in zip(queued["x"].to_numpy(dtype=float), queued["y"].to_numpy(dtype=float))
        ]
        by_t = queued.groupby("_t_key", sort=False)
        q_counts = by_t["_key"].nunique()
        longest: list[int] = []          # per instant: the most vehicles standing together on one approach
        for _, grp in by_t:
            longest.append(1)
            for _, app_grp in grp.groupby("_approach", sort=False):
                if len(app_grp) < 2:
                    continue
                pts = app_grp[["x", "y"]].to_numpy(dtype=float)
                # Group connected vehicles within 25 m so distinct legs never merge into a cross-junction hypot
                n_pts = len(pts)
                visited = np.zeros(n_pts, dtype=bool)
                for i in range(n_pts):
                    if visited[i]:
                        continue
                    comp = [i]
                    visited[i] = True
                    queue_bfs = [i]
                    while queue_bfs:
                        cur = queue_bfs.pop()
                        dists = np.hypot(pts[:, 0] - pts[cur, 0], pts[:, 1] - pts[cur, 1])
                        nbrs = np.flatnonzero((~visited) & (dists <= 25.0))
                        for nb in nbrs.tolist():
                            visited[nb] = True
                            comp.append(nb)
                            queue_bfs.append(nb)
                    longest[-1] = max(longest[-1], len(comp))
                    if len(comp) >= 2:
                        c_pts = pts[comp]
                        span = float(math.hypot(float(c_pts[:, 0].max() - c_pts[:, 0].min()), float(c_pts[:, 1].max() - c_pts[:, 1].min())))
                        if span > max_span_m:
                            max_span_m = span

    if not queued.empty:
        max_q = max(longest)
        mean_q = round(float(np.mean(longest)), 2)

    # Per-zone queue lengths when queue_zones configured
    by_zone: list[dict[str, Any]] = []
    pts_q = queued[["x", "y"]].to_numpy(dtype=float) if not queued.empty else np.empty((0, 2))
    for i, qz in enumerate(queue_zones):
        poly = qz.get("polygon") if isinstance(qz, dict) else qz
        name = str(qz.get("name") or f"Queue Zone {i+1}") if isinstance(qz, dict) else f"Queue Zone {i+1}"
        mask = _pts_in_poly(pts_q, poly) if poly else np.zeros(len(pts_q), dtype=bool)
        if np.any(mask):
            sub = queued.loc[mask]
            qc = sub.groupby("_t_key", sort=False)["_key"].nunique()
            by_zone.append({
                "zone": name,
                "max_vehicles": int(qc.max()),
                "mean_vehicles": round(float(qc.mean()), 2),
                "unique_queued_users": int(sub["_key"].nunique()),
            })
        else:
            by_zone.append({"zone": name, "max_vehicles": 0, "mean_vehicles": 0.0, "unique_queued_users": 0})

    # Crosswalk & conflict-zone blocking: motorized user dwelling slow (<= 1.5 m/s) inside crosswalk/junction box >= 1.5s
    cw_block = 0 if crosswalks else None      # None: nothing configured to judge against
    if crosswalks and not queued.empty:
        slow = queued[queued["speed"] <= 1.5]
        if not slow.empty:
            pts_s = slow[["x", "y"]].to_numpy(dtype=float)
            hit_cw = np.zeros(len(slow), dtype=bool)
            for cw in crosswalks:
                poly = cw.get("polygon") if isinstance(cw, dict) else cw
                hit_cw |= _pts_in_poly(pts_s, poly)
            if np.any(hit_cw):
                blocked = slow.loc[hit_cw]
                dur_by_k = _longest_stay(blocked)
                cw_block = int((dur_by_k >= 1.5).sum())

    spill_events = 0 if conflict_zones else None
    if conflict_zones and not queued.empty:
        slow = queued[queued["speed"] <= 1.5]
        if not slow.empty:
            pts_s = slow[["x", "y"]].to_numpy(dtype=float)
            hit_cz = np.zeros(len(slow), dtype=bool)
            for cz in conflict_zones:
                poly = cz.get("polygon") if isinstance(cz, dict) else cz
                hit_cz |= _pts_in_poly(pts_s, poly)
            if np.any(hit_cz):
                spill = slow.loc[hit_cz]
                dur_by_k = _longest_stay(spill)
                spill_events = int((dur_by_k >= 2.0).sum())

    # Conservative delay proxy (time spent <= 2.2 m/s per active user)
    per_user_slow_s = _longest_stay(queued).to_numpy() if not queued.empty else np.array([])
    mean_delay = round(float(np.mean(per_user_slow_s)), 2) if len(per_user_slow_s) else 0.0

    # Congestion index 0..1 (weighted mix of stop-and-go share & normalized queue)
    cong_idx = float(np.clip(0.65 * stop_share + 0.35 * min(1.0, max_q / 10.0), 0.0, 1.0))

    return {
        "max_queue_vehicles": max_q,
        "mean_queue_vehicles": mean_q,
        "max_queue_length_m": round(max_span_m, 1),
        "queue_spillback_events": spill_events,
        "crosswalk_blockage_events": cw_block,
        "stop_and_go_share": round(stop_share, 3),
        "congestion_index": round(cong_idx, 3),
        "mean_delay_proxy_s": mean_delay,
        "by_zone": by_zone,
        "measurement_note": "Queue delay and congestion index are trajectory-derived analytical proxies, not inductive-loop ground truth.",
    }


def build_movement_conflict_matrix(
    events: pd.DataFrame | None,
    track_movements: dict[tuple[str, Any], dict[str, Any]],
) -> dict[str, Any]:
    """Cross-tabulate conflicts between road-user movements with TTC, risk, and VRU flags."""
    if events is None or events.empty or not track_movements:
        return {"pairs": [], "high_risk_pairs": [], "unmapped_events": int(len(events)) if events is not None else 0}

    tid_lookup = {tid: info for (_, tid), info in track_movements.items()}
    cell_acc: dict[tuple[str, str], dict[str, Any]] = {}
    unmapped = 0

    for row in events.itertuples():
        ta = getattr(row, "track_id_a", getattr(row, "track_a", None))
        tb = getattr(row, "track_id_b", getattr(row, "track_b", None))
        ma = tid_lookup.get(ta)
        mb = tid_lookup.get(tb)
        if ma is None and mb is None:
            unmapped += 1
            continue
        la = ma["movement_label"] if ma else f"Track #{ta} ({getattr(row, 'cls_a', 'user')})"
        lb = mb["movement_label"] if mb else f"Track #{tb} ({getattr(row, 'cls_b', 'user')})"
        key = (la, lb) if la <= lb else (lb, la)

        risk = float(getattr(row, "risk_peak", getattr(row, "risk_score", 0.0)) or 0.0)
        min_ttc = getattr(row, "min_ttc", None)
        ttc_ok = float(min_ttc) if (min_ttc is not None and math.isfinite(float(min_ttc))) else None
        vru = bool(getattr(row, "vru_involved", False))

        rec = cell_acc.setdefault(
            key,
            {
                "movement_a": key[0],
                "movement_b": key[1],
                "conflicts": 0,
                "high_risk": 0,
                "vru_conflicts": 0,
                "peak_risk": 0.0,
                "min_ttc_s": None,
                "types": {},
            },
        )
        rec["conflicts"] += 1
        if is_high_risk(risk, getattr(row, "risk_level", None)):
            rec["high_risk"] += 1
        if vru:
            rec["vru_conflicts"] += 1
        rec["peak_risk"] = round(max(rec["peak_risk"], risk), 1)
        if ttc_ok is not None:
            rec["min_ttc_s"] = round(min(rec["min_ttc_s"], ttc_ok) if rec["min_ttc_s"] is not None else ttc_ok, 2)
        ct = str(getattr(row, "conflict_type", "conflict"))
        rec["types"][ct] = rec["types"].get(ct, 0) + 1

    pairs = sorted(cell_acc.values(), key=lambda x: (-x["conflicts"], -x["peak_risk"]))
    high_risk = [p for p in pairs if p["high_risk"] > 0]
    return {"pairs": pairs, "high_risk_pairs": high_risk, "unmapped_events": unmapped}


def identify_intersection_issues(
    *,
    ops: dict[str, Any],
    queues: dict[str, Any],
    matrix: dict[str, Any],
    events: pd.DataFrame | None,
    signal_summary: dict[str, Any] | None = None,
    duration_s: float = 0.0,
) -> dict[str, Any]:
    """Detect evidence-supported safety & operational problems plus cautious engineering recommendations."""
    issues: list[dict[str, Any]] = []
    recs: list[dict[str, Any]] = []

    vol = ops.get("volume_and_mix", {})
    exp = ops.get("exposure_rates", {})
    spd = ops.get("speeds_kmh", {})
    comp = ops.get("compliance_violations", {})
    n_users = int(vol.get("total_road_users") or vol.get("total_users") or 0)
    low_sample = duration_s < 120.0 or n_users < 15

    # 1. VRU conflict exposure
    n_vru_conf = int(exp.get("vru_conflicts", 0))
    vru_rate = float(exp.get("vru_conflicts_per_100_vrus", 0.0))
    if n_vru_conf >= 1:
        issues.append({
            "id": "vru_conflict_exposure",
            "title": "Vulnerable Road User (VRU) Conflict Exposure",
            "severity": "high" if (n_vru_conf >= 2 or vru_rate >= 15.0) else "medium",
            "evidence_tier": "observed_metric",
            "detail": f"{n_vru_conf} VRU conflicts ({vru_rate:.1f} per 100 VRUs).",
        })
        recs.append({
            "target": "VRU & Turning Protection",
            "recommendation": "Review Leading Pedestrian Interval (LPI), protected turn phasing, or high-visibility crosswalk markings on affected legs.",
            "basis": f"Observed {n_vru_conf} VRU conflicts",
            "provenance": "engineering_review_suggestion",
        })

    # 2. Turning & movement-specific concentration
    for mp in matrix.get("high_risk_pairs", [])[:3]:
        issues.append({
            "id": f"movement_conflict_{len(issues)}",
            "title": f"Recurring Movement Conflict: {mp['movement_a']} vs {mp['movement_b']}",
            "severity": "high",
            "evidence_tier": "observed_metric",
            "detail": f"{mp['conflicts']} conflicts, peak risk {mp['peak_risk']}%, min TTC {mp['min_ttc_s']} s.",
        })

    # 3. Rear-end & sudden braking concentration
    if events is not None and not events.empty and "conflict_type" in events.columns:
        re_n = int(events["conflict_type"].astype(str).str.contains("rear_end").sum())
        if re_n >= 2:
            issues.append({
                "id": "recurrent_rear_end",
                "title": "Recurrent Rear-End Deceleration Pattern",
                "severity": "high" if re_n >= 3 else "medium",
                "evidence_tier": "observed_metric",
                "detail": f"{re_n} rear-end conflicts plus {comp.get('counts', {}).get('hard_braking', 0)} hard-braking events.",
            })
            recs.append({
                "target": "Approach Dilemma-Zone & Sightline Warning",
                "recommendation": "Review amber clearance interval timing, advance intersection warning signage, or dilemma-zone speed management.",
                "basis": f"Observed {re_n} rear-end conflicts",
                "provenance": "engineering_review_suggestion",
            })

    # 4. Excessive queue, crosswalk blockage, or spillback
    if (queues.get("crosswalk_blockage_events") or 0) > 0:
        issues.append({
            "id": "crosswalk_blockage",
            "title": "Crosswalk Obstruction by Queued Traffic",
            "severity": "medium",
            "evidence_tier": "heuristic_inference",
            "detail": f"{queues['crosswalk_blockage_events']} instances of vehicles dwelling inside configured crosswalk zone >= 1.5 s.",
        })
        recs.append({
            "target": "Keep-Clear Crosswalk Marking & Signal Coordination",
            "recommendation": "Evaluate downstream exit clearance or 'Do Not Block Crosswalk' striping.",
            "basis": "Detected queued vehicles dwelling across crosswalk geometry",
            "provenance": "engineering_review_suggestion",
        })

    if queues.get("congestion_index", 0.0) >= 0.45 or queues.get("max_queue_vehicles", 0) >= 6:
        issues.append({
            "id": "queue_congestion",
            "title": "Elevated Approach Queue / Stop-and-Go Congestion",
            "severity": "medium",
            "evidence_tier": "observed_metric",
            "detail": f"Max queue {queues['max_queue_vehicles']} vehicles (span {queues['max_queue_length_m']} m), congestion index {queues['congestion_index']:.2f}.",
        })
        recs.append({
            "target": "Phase Split / Queue Discharge",
            "recommendation": "Review green-phase splits on congested approaches or evaluate actuated detection responsiveness.",
            "basis": f"Stop-and-go share {queues.get('stop_and_go_share', 0):.0%}",
            "provenance": "engineering_review_suggestion",
        })

    # 5. Speeding compliance
    v85 = spd.get("p85_v85") if spd.get("p85_v85") is not None else spd.get("v85_kmh")
    pct_over = float(spd.get("speeding_pct") if spd.get("speeding_pct") is not None else spd.get("pct_exceeding_limit", 0.0))
    speed_obs = int(spd.get("samples") or sum(int(b.get("count", 0)) for b in (spd.get("histogram") or [])))
    if pct_over >= 25.0 and speed_obs >= 10:
        issues.append({
            "id": "excessive_approach_speed",
            "title": "Excessive Approach Speeds Relative to Posted Limit",
            "severity": "high" if pct_over >= 50.0 else "medium",
            "evidence_tier": "observed_metric",
            "detail": f"V85 {v85} km/h; {pct_over:.0f}% of flowing users/observations exceed posted limit.",
        })

    # 6. Signal anomalies if provided
    if signal_summary and (signal_summary.get("potential_red_light_entries") or 0) > 0:
        issues.append({
            "id": "potential_red_light_entries",
            "title": "Potential Stop-Line Crossing During Red Signal",
            "severity": "high",
            "evidence_tier": "heuristic_inference",
            "detail": f"{signal_summary['potential_red_light_entries']} high-confidence potential red-phase crossings detected (verify visually).",
        })
        recs.append({
            "target": "Signal Visibility & All-Red Clearance",
            "recommendation": "Inspect signal-head sightlines, foliage/glare occlusion, and all-red clearance duration.",
            "basis": "Trajectory crossed stop-line while observed signal ROI indicated red",
            "provenance": "engineering_review_suggestion",
        })

    return {
        "issues": issues,
        "recommendations": recs,
        "exposure_caution": (
            f"Short sample warning ({duration_s:.1f}s, {n_users} road users): treat conflict rates cautiously until multi-hour baseline accumulates."
            if low_sample else None
        ),
    }


def diagnose_intersection(
    traj: pd.DataFrame,
    events: pd.DataFrame | None = None,
    *,
    intersection_cfg: dict[str, Any] | None = None,
    signal_summary: dict[str, Any] | None = None,
    speed_limit_kmh: float = 50.0,
) -> dict[str, Any]:
    """Run complete Intersection Intelligence diagnostics (movements, matrix, queues, separated indicators)."""
    cfg = intersection_cfg or {}
    all_valid, non_ego, duration_s = _prepare_trajectories(traj)
    track_cls = _track_mode_classes(non_ego)
    parked_keys = _parked_track_keys(non_ego)

    zone_poly = None
    czs = cfg.get("conflict_zones") or []
    if czs:
        zone_poly = [c.get("polygon") if isinstance(c, dict) else c for c in czs]
    tripwires = cfg.get("stop_lines") or None

    ops = compute_traffic_analytics(
        traj,
        events=events,
        tripwires=tripwires,
        zone_world=zone_poly,
        crosswalks=[c.get("polygon") if isinstance(c, dict) else c for c in cfg.get("crosswalks") or []] or None,
        speed_limit_kmh=speed_limit_kmh,
    )
    track_movements, movement_summary = classify_movements(non_ego, parked_keys, track_cls, cfg)
    queues = analyze_queues_and_congestion(non_ego, parked_keys, track_cls, cfg)
    matrix = build_movement_conflict_matrix(events, track_movements)
    diag = identify_intersection_issues(
        ops=ops,
        queues=queues,
        matrix=matrix,
        events=events,
        signal_summary=signal_summary,
        duration_s=duration_s,
    )

    # Separated transparent indicators (never combined into an opaque vanity score)
    exp = ops.get("exposure_rates", {})
    n_high = int(exp.get("high_risk_conflicts", 0))
    n_tot = int(exp.get("total_conflicts", 0))
    n_vru_c = int(exp.get("vru_conflicts", 0))
    safety_penalty = min(85.0, n_high * 18.0 + max(0, n_tot - n_high) * 8.0 + n_vru_c * 8.0)
    safety_score = None if non_ego.empty else round(max(0.0, 100.0 - safety_penalty), 1)   # no users: not assessed

    cong = float(queues.get("congestion_index", 0.0))
    cw_blk = int(queues.get("crosswalk_blockage_events") or 0)
    ops_score = None if non_ego.empty else round(max(0.0, 100.0 - cong * 65.0 - min(25.0, cw_blk * 8.0)), 1)

    return {
        "intersection_id": str(cfg.get("id") or "default_site"),
        "intersection_name": str(cfg.get("name") or "Analyzed Traffic Site"),
        "duration_s": round(duration_s, 1),
        "geometry_configured": bool(cfg.get("approaches") or cfg.get("lanes") or cfg.get("stop_lines") or cfg.get("crosswalks")),
        "volume_and_mix": ops.get("volume_and_mix", {}),
        "speeds_kmh": ops.get("speeds_kmh", {}),
        "headways": ops.get("headways", {}),
        "exposure_rates": exp,
        "compliance_violations": ops.get("compliance_violations", {}),
        "movements": movement_summary,
        "conflict_matrix": matrix,
        "queues_and_congestion": queues,
        "signal_analysis": signal_summary,
        "indicators": {
            "safety_health_index": {
                "score": safety_score,
                "components": {"high_risk_conflicts": n_high, "total_conflicts": n_tot, "vru_conflicts": n_vru_c},
                "is_official_rating": False,
                "comparability_note": "Compare across periods/sites only when exposure duration and geometry match.",
            },
            "operations_flow_index": {
                "score": ops_score,
                "components": {"congestion_index": round(cong, 3), "max_queue": queues.get("max_queue_vehicles", 0), "crosswalk_blockages": cw_blk},
                "is_official_rating": False,
            },
        },
        "issues": diag["issues"],
        "recommendations": diag["recommendations"],
        "exposure_caution": diag["exposure_caution"],
    }


def compare_intersection_reports(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compare before/after diagnostic periods cleanly with exposure caveats."""
    b_exp = before.get("exposure_rates", {})
    a_exp = after.get("exposure_rates", {})
    b_q = before.get("queues_and_congestion", {})
    a_q = after.get("queues_and_congestion", {})
    b_dur = float(before.get("duration_s", 0.0) or 0.0)
    a_dur = float(after.get("duration_s", 0.0) or 0.0)

    ratio = (max(b_dur, a_dur) / max(min(b_dur, a_dur), 1.0)) if (b_dur > 0 and a_dur > 0) else 1.0
    caveat = None
    if b_dur < 60.0 or a_dur < 60.0:
        caveat = "A period is shorter than 60 s: the two are not comparable."
    elif ratio > 3.0:
        caveat = "Observation durations differ significantly (>3x); rely on exposure-normalized rates."
    return {
        "before_duration_s": b_dur,
        "after_duration_s": a_dur,
        "comparable_exposure": (b_dur >= 60.0 and a_dur >= 60.0 and ratio <= 3.0),
        "deltas": {
            "conflicts_total": int(a_exp.get("total_conflicts", 0)) - int(b_exp.get("total_conflicts", 0)),
            "high_risk_conflicts": int(a_exp.get("high_risk_conflicts", 0)) - int(b_exp.get("high_risk_conflicts", 0)),
            "conflicts_per_1k_vehicles": round(float(a_exp.get("conflicts_per_1k_vehicles", 0.0)) - float(b_exp.get("conflicts_per_1k_vehicles", 0.0)), 2),
            "vru_conflicts": int(a_exp.get("vru_conflicts", 0)) - int(b_exp.get("vru_conflicts", 0)),
            "max_queue_vehicles": int(a_q.get("max_queue_vehicles", 0)) - int(b_q.get("max_queue_vehicles", 0)),
            "congestion_index": round(float(a_q.get("congestion_index", 0.0)) - float(b_q.get("congestion_index", 0.0)), 3),
        },
        "caveat": caveat,
    }
