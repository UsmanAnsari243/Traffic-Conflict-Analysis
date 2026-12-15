"""Traffic Signal Intelligence: ROI signal-head detection, phase timelines & cautious violation screening."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import pandas as pd

from ..storage.db import transaction


def classify_signal_roi_hsv(
    frame: np.ndarray,
    bbox_xyxy: list[float] | tuple[float, float, float, float],
    *,
    orientation: str = "vertical",
    min_value: int = 110,
    min_saturation: int = 75,
) -> dict[str, Any]:
    """Classify R/Y/G state strictly inside a configured signal-head bounding box.

    Divides the ROI into 3 housing lamps (Red / Yellow / Green for vertical top-to-bottom or
    horizontal left-to-right) and requires strong brightness & color dominance over dark/unlit
    sections so headlights, billboards, or reflections do not produce fake high-confidence states.
    """
    if frame is None or getattr(frame, "size", 0) == 0 or len(bbox_xyxy) < 4:
        return {"state": "unknown", "confidence": 0.0, "occluded": True, "reason": "invalid_frame_or_roi"}

    h, w = frame.shape[:2]
    x1 = int(np.clip(round(float(bbox_xyxy[0])), 0, w - 1))
    y1 = int(np.clip(round(float(bbox_xyxy[1])), 0, h - 1))
    x2 = int(np.clip(round(float(bbox_xyxy[2])), x1 + 1, w))
    y2 = int(np.clip(round(float(bbox_xyxy[3])), y1 + 1, h))
    roi = frame[y1:y2, x1:x2]
    if roi.shape[0] < 9 or roi.shape[1] < 9:
        return {"state": "unknown", "confidence": 0.0, "occluded": True, "reason": "roi_too_small"}

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Split ROI into 3 housing zones
    lamps: list[np.ndarray] = []
    rh, rw = roi.shape[:2]
    if str(orientation).lower() == "horizontal":
        t = rw // 3
        slices = [(0, rh, 0, t), (0, rh, t, 2 * t), (0, rh, 2 * t, rw)]
    else:
        t = rh // 3
        slices = [(0, t, 0, rw), (t, 2 * t, 0, rw), (2 * t, rh, 0, rw)]

    lit_scores: list[float] = []
    # Color masks inside each housing position: Red (0..12 | 162..179), Yellow (13..34), Green (38..95)
    for idx, (r0, r1, c0, c1) in enumerate(slices):
        vh = V[r0:r1, c0:c1].astype(np.float32)
        sh = S[r0:r1, c0:c1].astype(np.float32)
        hh = H[r0:r1, c0:c1]
        if idx == 0:
            col_mask = (hh <= 12) | (hh >= 162)
        elif idx == 1:
            col_mask = (hh >= 13) & (hh <= 35)
        else:
            col_mask = (hh >= 38) & (hh <= 98)
        bright_sat = (vh >= min_value) & (sh >= min_saturation)
        lit_frac = float(np.mean(bright_sat & col_mask))
        # High-percentile luminance bonus when LED lamp spots are bright
        v_p90 = float(np.percentile(vh, 90)) / 255.0
        lit_scores.append(0.65 * lit_frac + 0.35 * max(0.0, v_p90 - 0.35) * float(np.mean(col_mask)))

    names = ("red", "yellow", "green")
    best_i = int(np.argmax(lit_scores))
    sorted_s = sorted(lit_scores, reverse=True)
    margin = sorted_s[0] - sorted_s[1]

    if sorted_s[0] < 0.08 or margin < 0.04:
        return {
            "state": "unknown",
            "confidence": round(min(0.4, sorted_s[0] * 2.0), 3),
            "occluded": True,
            "scores": {n: round(s, 3) for n, s in zip(names, lit_scores)},
            "reason": "insufficient_lamp_contrast",
        }

    conf = float(np.clip(0.45 + 3.0 * margin + 0.8 * sorted_s[0], 0.0, 0.99))
    return {
        "state": names[best_i],
        "confidence": round(conf, 3),
        "occluded": False,
        "scores": {n: round(s, 3) for n, s in zip(names, lit_scores)},
        "reason": "hsv_housing_dominant",
    }


def extract_signal_timeline_from_video_rois(
    video_path: str,
    signal_rois: list[dict[str, Any]] | dict[str, Any],
    *,
    sample_hz: float = 2.0,
) -> list[dict[str, Any]]:
    """Sample a video at `sample_hz` and classify user-defined signal-head ROIs via `classify_signal_roi_hsv`.

    Each ROI entry may be a dict `{"signal_group": "SG1", "bbox": [x1, y1, x2, y2], "orientation": "vertical"}`
    or a mapping `{signal_group: [x1, y1, x2, y2]}`. All returned observations are explicitly tagged with
    `source_mode="visual_roi_heuristic"` and `advisory_only=True`.
    """
    if not video_path or not signal_rois:
        return []

    norm_rois: list[dict[str, Any]] = []
    if isinstance(signal_rois, dict):
        if "bbox" in signal_rois or "xyxy" in signal_rois:
            norm_rois.append({
                "signal_group": str(signal_rois.get("signal_group") or signal_rois.get("id") or "SG1"),
                "bbox": signal_rois.get("bbox") or signal_rois.get("xyxy"),
                "orientation": str(signal_rois.get("orientation") or "vertical"),
            })
        else:
            for sg_key, val in signal_rois.items():
                if isinstance(val, dict):
                    norm_rois.append({
                        "signal_group": str(val.get("signal_group") or sg_key),
                        "bbox": val.get("bbox") or val.get("xyxy"),
                        "orientation": str(val.get("orientation") or "vertical"),
                    })
                else:
                    norm_rois.append({
                        "signal_group": str(sg_key),
                        "bbox": val,
                        "orientation": "vertical",
                    })
    else:
        for idx, item in enumerate(signal_rois):
            if isinstance(item, dict):
                norm_rois.append({
                    "signal_group": str(item.get("signal_group") or item.get("name") or item.get("id") or f"SG{idx + 1}"),
                    "bbox": item.get("bbox") or item.get("xyxy") or item.get("roi"),
                    "orientation": str(item.get("orientation") or "vertical"),
                })
            elif isinstance(item, (list, tuple)) and len(item) >= 4:
                norm_rois.append({
                    "signal_group": f"SG{idx + 1}",
                    "bbox": list(item[:4]),
                    "orientation": "vertical",
                })

    norm_rois = [r for r in norm_rois if r.get("bbox") is not None and len(r["bbox"]) >= 4]
    if not norm_rois:
        return []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not math.isfinite(fps) or fps <= 1.0:
        fps = 30.0
    step = max(1, int(round(fps / max(float(sample_hz), 0.2))))
    dt_s = step / fps

    observations: list[dict[str, Any]] = []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if frame_idx % step == 0:
            t_s = round(frame_idx / fps, 3)
            for roi_cfg in norm_rois:
                res = classify_signal_roi_hsv(
                    frame,
                    roi_cfg["bbox"],
                    orientation=roi_cfg["orientation"],
                )
                observations.append({
                    "signal_group": roi_cfg["signal_group"],
                    "timestamp_s": t_s,
                    "duration_s": round(dt_s, 3),
                    "state": res["state"],
                    "confidence": res["confidence"],
                    "occluded": res["occluded"],
                    "scores": res.get("scores", {}),
                    "reason": res.get("reason", ""),
                    "source_mode": "visual_roi_heuristic",
                    "advisory_only": True,
                })
        frame_idx += 1
    cap.release()
    return observations


def _crosses_segment(p0: tuple[float, float], p1: tuple[float, float], s1: tuple[float, float], s2: tuple[float, float]) -> bool:
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])

    a1 = ccw(s1, s2, p0)
    a2 = ccw(s1, s2, p1)
    b1 = ccw(p0, p1, s1)
    b2 = ccw(p0, p1, s2)
    # a0 sample exactly on the line counts once, on the segment that arrives there
    return ((a1 > 0 and a2 <= 0) or (a1 < 0 and a2 >= 0)) and ((b1 > 0 and b2 < 0) or (b1 < 0 and b2 > 0))


def _resolve_stop_line_dir(
    sl: dict[str, Any],
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> tuple[float, float] | None:
    """Resolve the valid crossing direction vector for a stop line, or None when undirected."""
    raw_normal = sl.get("normal_xy")
    if raw_normal is not None and len(raw_normal) >= 2:
        try:
            nx, ny = float(raw_normal[0]), float(raw_normal[1])
            if math.isfinite(nx) and math.isfinite(ny) and math.hypot(nx, ny) > 1e-9:
                return nx, ny
        except (TypeError, ValueError):
            pass

    raw_hdg = sl.get("approach_heading_deg")
    if raw_hdg is not None:
        try:
            hd_rad = math.radians(float(raw_hdg))
            if math.isfinite(hd_rad):
                return math.cos(hd_rad), math.sin(hd_rad)
        except (TypeError, ValueError):
            pass

    raw_dir = sl.get("direction")
    if raw_dir is not None:
        d_str = str(raw_dir).strip().lower()
        dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
        if math.hypot(dx, dy) > 1e-9:
            if d_str == "a_to_b_left":
                return -dy, dx
            if d_str == "a_to_b_right":
                return dy, -dx
    return None


def _with_confidence(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A supplied timing log need not state a confidence; it is then taken as given."""
    return [obs if obs.get("confidence") is not None else {**obs, "confidence": 1.0} for obs in observations or []]


def summarize_signal_timeline(
    observations: list[dict[str, Any]],
    *,
    source_mode: str = "visual_roi_detector",
) -> dict[str, Any]:
    """Compress raw signal observations into phase intervals, transitions, and cycle estimates."""
    observations = _with_confidence(observations)
    if not observations:
        return {
            "source_mode": source_mode,
            "signal_groups": {},
            "transitions": [],
            "anomalies": [],
            "provenance_note": "No signal-head observations or configured phase timings available.",
        }

    df = pd.DataFrame(observations).sort_values(["signal_group", "timestamp_s"], kind="mergesort")
    groups_summary: dict[str, Any] = {}
    all_transitions: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []

    for sg, grp in df.groupby("signal_group", sort=False):
        states = grp["state"].astype(str).tolist()
        times = grp["timestamp_s"].astype(float).tolist()
        confs = grp["confidence"].astype(float).tolist()

        durations = {"red": 0.0, "yellow": 0.0, "green": 0.0, "unknown": 0.0}
        trans: list[dict[str, Any]] = []
        red_starts: list[float] = []
        # an entry that states its duration covers that long; time up to the next entry after that is unknown
        stated = (grp["duration_s"].fillna(0.0).astype(float).tolist() if "duration_s" in grp else [0.0] * len(times))
        segments: list[list[Any]] = []                  # [start, end, state, confidence], neighbours merged
        for i, state in enumerate(states):
            t0 = times[i]
            following = times[i + 1] if i + 1 < len(times) else None
            end = t0 + stated[i] if stated[i] > 0 else (following if following is not None else t0)
            if following is not None:
                end = min(end, following)
            parts = [[t0, end, state if state in durations else "unknown", confs[i]]]
            if following is not None and following - end > 1e-6:
                parts.append([end, following, "unknown", 0.0])
            for part in parts:
                if segments and segments[-1][2] == part[2]:
                    segments[-1][1] = part[1]
                else:
                    segments.append(part)

        for k, (t0, t1, state, _conf) in enumerate(segments):
            durations[state] += max(0.0, t1 - t0)
            if state == "red" and (k > 0 or stated[0] > 0):     # a declared first window is a real onset
                red_starts.append(t0)
            if k == 0:
                continue
            p0, _p1, previous, _c = segments[k - 1]
            # Flag irregular R -> Y jump (skipping Green)
            if previous == "red" and state == "yellow":
                anomalies.append({
                    "signal_group": sg,
                    "t": round(t0, 2),
                    "type": "irregular_phase_sequence",
                    "detail": "Observed red->yellow without intermediate green observation.",
                })
            trans.append({
                "signal_group": sg,
                "t": round(t0, 2),
                "from": previous,
                "to": state,
                "duration_prev_s": round(t0 - p0, 2),
                "confidence": round(segments[k][3], 3),
            })

        all_transitions.extend(trans)
        cycle_est = None
        if len(red_starts) >= 2:
            diffs = [red_starts[k] - red_starts[k - 1] for k in range(1, len(red_starts))]
            valid_diffs = [d for d in diffs if d >= 10.0]
            if valid_diffs:
                cycle_est = round(float(np.median(valid_diffs)), 1)

        known_frac = float(np.mean([1.0 if s != "unknown" else 0.0 for s in states]))
        groups_summary[str(sg)] = {
            "observations": len(states),
            "known_state_fraction": round(known_frac, 3),
            "mean_confidence": round(float(np.mean(confs)), 3),
            "durations_s": {k: round(v, 2) for k, v in durations.items()},
            "estimated_cycle_s": cycle_est,
            "transition_count": len(trans),
        }

    note = (
        "Observed visually from configured camera ROI — timings are visual estimates, NOT authoritative controller logs."
        if source_mode == "visual_roi_detector"
        else f"Signal state timeline sourced from {source_mode}."
    )
    return {
        "source_mode": source_mode,
        "signal_groups": groups_summary,
        "transitions": all_transitions,
        "anomalies": anomalies,
        "provenance_note": note,
    }


def analyze_signal_safety(
    traj: pd.DataFrame,
    signal_timeline: list[dict[str, Any]],
    stop_lines: list[dict[str, Any]],
    *,
    events: pd.DataFrame | None = None,
    min_signal_confidence: float = 0.55,
    source_mode: str = "visual_roi_detector",
) -> dict[str, Any]:
    """Screen trajectories crossing configured stop lines against active signal state timelines."""
    signal_timeline = _with_confidence(signal_timeline)
    summary = summarize_signal_timeline(signal_timeline, source_mode=source_mode)
    if traj is None or traj.empty or not stop_lines:
        return {                                # nothing could be screened: no number, not a zero
            **summary,
            "potential_red_light_entries": None,
            "yellow_phase_entries": None,
            "crossings_not_judged": None,
            "events": [],
            "recommendations": [],
        }

    sig_df = (pd.DataFrame(signal_timeline).sort_values("timestamp_s", kind="mergesort") if signal_timeline
              else pd.DataFrame(columns=["signal_group", "timestamp_s", "state", "confidence"]))
    not_judged = 0
    findings: list[dict[str, Any]] = []
    red_n = 0
    yellow_n = 0

    work = traj.sort_values(["track_id", "t"], kind="mergesort")
    for tid, grp in work.groupby("track_id", sort=False):
        if len(grp) < 2:
            continue
        cls_name = str(grp["cls"].iloc[0]).lower() if "cls" in grp.columns else "car"
        if cls_name in ("person", "ego_vehicle") or int(tid) == 0:
            continue
        xs = grp["x"].to_numpy(dtype=float)
        ys = grp["y"].to_numpy(dtype=float)
        ts = grp["t"].to_numpy(dtype=float)
        spds = grp["speed"].to_numpy(dtype=float) if "speed" in grp.columns else np.zeros(len(grp))

        for sl in stop_lines:
            p1 = tuple(map(float, sl.get("p1", [0, 0])))
            p2 = tuple(map(float, sl.get("p2", [0, 0])))
            dir_vec = _resolve_stop_line_dir(sl, p1, p2)
            direction_checked = dir_vec is not None
            sg = str(sl.get("signal_group") or "SG1")
            sg_rows = sig_df[sig_df["signal_group"].astype(str) == sg] if "signal_group" in sig_df.columns else sig_df
            sg_ts = sg_rows["timestamp_s"].to_numpy(dtype=float)
            sg_st = sg_rows["state"].astype(str).to_numpy()
            sg_cf = sg_rows["confidence"].to_numpy(dtype=float)
            sg_du = (sg_rows["duration_s"].fillna(0.0).to_numpy(dtype=float)
                     if "duration_s" in sg_rows.columns else np.zeros(len(sg_ts)))

            for i in range(1, len(xs)):
                if float(spds[i]) < 1.5:
                    continue
                if _crosses_segment((xs[i - 1], ys[i - 1]), (xs[i], ys[i]), p1, p2):
                    if dir_vec is not None:
                        step_dx = float(xs[i] - xs[i - 1])
                        step_dy = float(ys[i] - ys[i - 1])
                        step_norm = math.hypot(step_dx, step_dy)
                        dir_norm = math.hypot(dir_vec[0], dir_vec[1])
                        if (
                            step_norm <= 1e-9
                            or dir_norm <= 1e-9
                            or ((step_dx * dir_vec[0] + step_dy * dir_vec[1]) / (step_norm * dir_norm)) <= 1e-6
                        ):
                            continue
                    if sg_rows.empty:
                        not_judged += 1
                        continue
                    started = np.flatnonzero((sg_ts <= ts[i]) & (ts[i] <= sg_ts + sg_du))
                    if len(started):                     # an entry that states its duration covers that span
                        idx = int(started[np.argmax(sg_ts[started])])
                    else:
                        idx = int(np.argmin(np.abs(sg_ts - ts[i])))
                        if abs(float(sg_ts[idx]) - float(ts[i])) > 1.5:
                            not_judged += 1
                            continue
                    st = str(sg_st[idx])
                    cf = float(sg_cf[idx])
                    if cf < min_signal_confidence or st == "unknown":
                        not_judged += 1
                        continue
                    if st == "red":
                        red_n += 1
                        findings.append({
                            "type": "potential_red_light_entry",
                            "legal_disclaimer": "Analytical screening indicator only — not certified automated enforcement.",
                            "signal_group": sg,
                            "stop_line": str(sl.get("name") or sg),
                            "track_id": int(tid),
                            "cls": cls_name,
                            "t": round(float(ts[i]), 2),
                            "speed_kmh": round(float(spds[i]) * 3.6, 1),
                            "signal_confidence": round(cf, 3),
                            "source_mode": source_mode,
                            "direction_checked": direction_checked,
                        })
                    elif st == "yellow":
                        yellow_n += 1
                        findings.append({
                            "type": "yellow_phase_entry",
                            "signal_group": sg,
                            "stop_line": str(sl.get("name") or sg),
                            "track_id": int(tid),
                            "cls": cls_name,
                            "t": round(float(ts[i]), 2),
                            "speed_kmh": round(float(spds[i]) * 3.6, 1),
                            "signal_confidence": round(cf, 3),
                            "source_mode": source_mode,
                            "direction_checked": direction_checked,
                        })
                    break

    recs = []
    if red_n > 0:
        recs.append("Review stop-line positioning, signal visibility, and all-red clearance intervals (potential red-phase crossings observed).")
    if yellow_n >= 2:
        recs.append("Evaluate approach speeds and yellow dilemma-zone duration due to multiple late yellow entries.")

    return {
        **summary,
        # with crossings left unjudged, "none found" is not a finding; a positive count is a lower bound
        "potential_red_light_entries": None if not_judged and not red_n else red_n,
        "yellow_phase_entries": None if not_judged and not yellow_n else yellow_n,
        "crossings_not_judged": not_judged,
        "events": findings,
        "recommendations": recs,
    }


def persist_signal_observations(
    camera_id: str,
    intersection_id: str,
    observations: list[dict[str, Any]],
) -> int:
    """Persist signal timeline rows into SQLite signal_observations."""
    if not observations:
        return 0
    saved = 0
    with transaction() as conn:
        for i, obs in enumerate(observations):
            oid = f"sig_{camera_id}_{intersection_id}_{obs.get('signal_group','SG1')}_{int(float(obs.get('timestamp_s', i)) * 10)}"
            conn.execute(
                """
                INSERT INTO signal_observations (obs_id, camera_id, intersection_id, signal_group, state, timestamp_s, duration_s, confidence, source_mode, anomalies_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(obs_id) DO UPDATE SET state=excluded.state, confidence=excluded.confidence
                """,
                (
                    oid,
                    camera_id,
                    intersection_id,
                    str(obs.get("signal_group", "SG1")),
                    str(obs.get("state", "unknown")),
                    float(obs.get("timestamp_s", 0.0)),
                    float(obs.get("duration_s", 0.0)),
                    float(obs.get("confidence", 0.0)),
                    str(obs.get("source_mode", "visual_roi_detector")),
                    "[]",
                ),
            )
            saved += 1
    return saved
