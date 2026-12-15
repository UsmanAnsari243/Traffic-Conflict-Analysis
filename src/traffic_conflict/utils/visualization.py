"""Drawing boxes, track IDs, speed vectors, telemetry, and risk overlays on video frames."""
from __future__ import annotations

from fractions import Fraction

import cv2
import numpy as np
import pandas as pd

from ..risk.scorer import risk_tier
from ..trajectory.motion import EGO_TRACK_ID, filter_ego_tracks

ALERT_HOLD_S = 1.0

# BGR color palette
COLOR_SAFE = (50, 205, 50)       # Green
COLOR_LOW = (0, 215, 255)        # Light Yellow/Orange
COLOR_MED = (0, 140, 255)        # Deep Orange
COLOR_HIGH = (40, 40, 240)       # Crimson Red

COLORS = {
    "safe": COLOR_SAFE,
    "low": COLOR_LOW,
    "medium": COLOR_MED,
    "med": COLOR_MED,
    "high": COLOR_HIGH,
}


def render_video(video_path: str, tracks: pd.DataFrame, events: pd.DataFrame, out_path: str,
                 traj: pd.DataFrame | None = None, pairs: pd.DataFrame | None = None,
                 max_width: int = 1280, progress_cb=None, H: np.ndarray | None = None):
    """Draw multi-vehicle tracking boxes with real-time speed and color-coded risk HUD.

    Green: Safe (nominal headways or parked cars)
    Orange: Medium Risk (proximity/closing speed warning)
    Red: High Risk (critical near-miss, short TTC)
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    # Cap annotated encode rate at ~25 fps for 50/60 fps inputs (2x+ faster render, true real-time duration)
    render_step = max(1, round(fps / 25.0)) if fps > 32.0 else 1
    out_fps = float(fps) / render_step

    # Downscale oversized 1080p/4K inputs cleanly to <= max_width (even dimensions for yuv420p)
    out_scale = min(1.0, float(max_width) / max(src_w, 1)) if max_width else 1.0
    w = max(2, round(src_w * out_scale) & ~1)
    h = max(2, round(src_h * out_scale) & ~1)
    sx = w / float(src_w)
    sy = h / float(src_h)

    # Initialize high-compatibility H.264 video writer (HTML5 web browser compatible)
    use_av = False
    container = None
    stream = None
    out = None

    try:
        import av
        container = av.open(out_path, mode="w", options={"movflags": "+faststart"})
        fps_fraction = Fraction(float(out_fps)).limit_denominator(1000)
        stream = container.add_stream("h264", rate=fps_fraction)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "23", "preset": "ultrafast", "threads": "0"}
        use_av = True
    except Exception as exc:  # noqa: BLE001
        print(f"[Warning] PyAV H.264 writer init failed: {exc}. Falling back to OpenCV mp4v.")
        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
        use_av = False

    # Phantom host-vehicle boxes (hood / handlebars) & cockpit accessories dropped from traj
    ego_tids = set(filter_ego_tracks(tracks, src_w, src_h)[1]) if not tracks.empty else set()
    ego_tids.add(EGO_TRACK_ID)
    if traj is not None and not traj.empty and not tracks.empty:
        traj_tids = set(traj["track_id"].astype(int).unique())
        for tid_val, grp in tracks.groupby("track_id"):
            tid_int = int(tid_val)
            if tid_int not in traj_tids and len(grp) >= 8 and float(grp["y2"].median()) >= 0.45 * src_h:
                ego_tids.add(tid_int)

    by_frame = dict(tuple(tracks.groupby("frame"))) if not tracks.empty else {}

    # Trajectories and pairs exist only on the ~10 Hz resampled frames. Every video frame looks up the
    # latest sample at or before it, so 30 fps footage does not flicker on 2 of every 3 frames.
    sample_frames = sorted(set(traj.frame.astype(int))) if traj is not None and len(traj) else []
    rs = int(np.median(np.diff(sample_frames))) if len(sample_frames) > 1 else max(1, round(fps / 10))

    def key_of(f: int) -> int:
        return f - (f % rs)

    speed_map: dict[tuple[int, int], float] = {}
    pos_map: dict[tuple[int, int], tuple[float, float]] = {}
    parked_map: dict[tuple[int, int], bool] = {}
    sigma_map: dict[tuple[int, int], float] = {}
    display_id_map: dict[int, int] = {}
    ego_speed_map: dict[int, float] = {}
    ego_pos_map: dict[int, tuple[float, float]] = {}
    if not tracks.empty and "display_id" in tracks.columns:
        for r in tracks[["track_id", "display_id"]].drop_duplicates().itertuples():
            try:
                display_id_map[int(r.track_id)] = int(r.display_id)
            except (TypeError, ValueError):
                pass
    if traj is not None and len(traj):
        has_xy = "x" in traj.columns and "y" in traj.columns
        has_spd = "speed" in traj.columns
        has_parked = "parked" in traj.columns
        has_sigma = "pos_sigma_m" in traj.columns
        has_disp = "display_id" in traj.columns
        for r in traj.itertuples():
            tid_r = int(r.track_id)
            fr_r = int(r.frame)
            if has_disp and tid_r not in display_id_map:
                try:
                    display_id_map[tid_r] = int(getattr(r, "display_id", tid_r))
                except (TypeError, ValueError):
                    display_id_map[tid_r] = tid_r
            if has_spd:
                spd_k = round(float(r.speed) * 3.6, 1)
                if tid_r == EGO_TRACK_ID:
                    ego_speed_map[fr_r] = spd_k
                else:
                    speed_map[(tid_r, fr_r)] = spd_k
            if has_parked and tid_r != EGO_TRACK_ID:
                parked_map[(tid_r, fr_r)] = bool(getattr(r, "parked", False))
            if has_sigma and tid_r != EGO_TRACK_ID:
                sig_v = getattr(r, "pos_sigma_m", None)
                if sig_v is not None and pd.notna(sig_v) and np.isfinite(float(sig_v)):
                    sigma_map[(tid_r, fr_r)] = float(sig_v)
            if has_xy:
                px_w, py_w = float(r.x), float(r.y)
                if np.isfinite(px_w) and np.isfinite(py_w):
                    if tid_r == EGO_TRACK_ID:
                        ego_pos_map[fr_r] = (px_w, py_w)
                    else:
                        pos_map[(tid_r, fr_r)] = (px_w, py_w)

    def _disp_label(tid_val: int) -> str:
        if tid_val == 0 or tid_val in ego_tids:
            return "Host"
        return f"#{display_id_map.get(tid_val, tid_val)}"

    cam_origin: tuple[float, float] | None = None
    if H is not None:
        try:
            ox, oy = cv2.perspectiveTransform(
                np.array([[[src_w * 0.5, src_h * 0.95]]], dtype=np.float32), H
            )[0][0]
            if np.isfinite(ox) and np.isfinite(oy):
                cam_origin = (float(ox), float(oy))
        except Exception:  # noqa: BLE001
            cam_origin = None

    pair_risk_map: dict[tuple[int, int], dict] = {}
    pair_inst_ttc_map: dict[tuple[int, int, int], float] = {}
    frame_conflicts: dict[int, list[dict]] = {}
    if pairs is not None and len(pairs) and "risk" in pairs.columns:
        for r in pairs.itertuples():
            f = int(r.frame)
            a, b = int(r.track_id_a), int(r.track_id_b)
            r_val = float(r.risk)
            # Unified instantaneous frame TTC: minimum finite positive TTC across ttc, ttc_2d, and valid ttc_obb
            cand_ttcs = []
            for col_name in ("ttc", "ttc_2d", "ttc_obb", "mttc", "ttc_capped"):
                v_c = getattr(r, col_name, None)
                if v_c is not None and pd.notna(v_c):
                    vf = float(v_c)
                    if np.isfinite(vf) and vf >= 0.0 and (col_name != "ttc_capped" or vf < 10.0):
                        cand_ttcs.append(vf)
            ttc_val = min(cand_ttcs) if cand_ttcs else float("inf")
            dist_val = float(getattr(r, "distance", 0.0))
            pair_inst_ttc_map[(min(a, b), max(a, b), f)] = ttc_val
            for tid, partner in ((a, b), (b, a)):
                if (tid, f) not in pair_risk_map or r_val > pair_risk_map[(tid, f)]["risk"]:
                    pair_risk_map[(tid, f)] = {"risk": r_val, "partner": partner, "ttc": ttc_val, "distance": dist_val}
            if risk_tier(r_val) in ("medium", "high"):
                frame_conflicts.setdefault(f, []).append({"a": a, "b": b, "risk": r_val, "ttc": ttc_val,
                                                          "dist": dist_val})

    def fmt_ttc(v: float) -> str:
        return f"{v:.1f}s" if np.isfinite(v) and v < 10 else ">10s"

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if render_step > 1 and (frame_idx % render_step != 0):
            frame_idx += 1
            continue
        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        t = frame_idx / fps
        if progress_cb is not None and (frame_idx % 8 == 0):
            progress_cb(frame_idx, total_frames)

        # Check for active macro events from pipeline
        # hold each alert for ALERT_HOLD_S after it ends: a fast near miss lasts 0.1-0.2 s, too short to see
        live_events = (events[(events.t_start <= t) & (events.t_end + ALERT_HOLD_S >= t)]
                       if len(events) else pd.DataFrame())
        event_levels: dict[int, tuple[str, float]] = {}
        for _, e in live_events.iterrows():
            lvl = str(e.risk_level).lower()
            pk = float(e.risk_peak)
            for tid in (int(e.track_id_a), int(e.track_id_b)):
                if tid not in event_levels or pk > event_levels[tid][1]:
                    event_levels[tid] = (lvl, pk)

        current_boxes = by_frame.get(frame_idx, pd.DataFrame())
        vehicle_centers: dict[int, tuple[int, int]] = {}
        key = key_of(frame_idx)

        # 1. Draw each tracked vehicle
        for _, r in current_boxes.iterrows():
            tid = int(r.track_id)
            if tid in ego_tids or tid == 0:
                continue

            x1, y1, x2, y2 = int(r.x1 * sx), int(r.y1 * sy), int(r.x2 * sx), int(r.y2 * sy)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            vehicle_centers[tid] = (cx, cy)
            cls_name = str(getattr(r, "cls", "car")).title()

            # Speed & Distance: None = outside calibrated horizon or transient track
            spd = speed_map.get((tid, key))
            is_parked = parked_map.get((tid, key), False)
            if spd is None:
                spd_str = "far"
            elif is_parked or (spd < 1.0 and (tid, key) not in parked_map):
                spd_str = "0 km/h (PARKED)"
            else:
                spd_str = f"{spd:.0f} km/h"

            p_info = pair_risk_map.get((tid, key))
            dist_val: float | None = None
            v_xy = pos_map.get((tid, key))
            ref_xy = ego_pos_map.get(key) or cam_origin
            if v_xy is not None and ref_xy is not None:
                d_est = float(np.hypot(v_xy[0] - ref_xy[0], v_xy[1] - ref_xy[1]))
                if np.isfinite(d_est) and 0.0 <= d_est <= 250.0:
                    dist_val = d_est
            if dist_val is None and p_info and np.isfinite(p_info.get("distance", np.nan)):
                dist_val = float(p_info["distance"])
            sig_m = sigma_map.get((tid, key))
            if dist_val is not None:
                if sig_m is not None and sig_m >= 2.5:
                    dist_str = f" | {dist_val:.1f}±{sig_m:.1f}m"
                else:
                    dist_str = f" | {dist_val:.1f}m"
            else:
                dist_str = ""

            # Risk tier: the live pair risk (already kinematically gated) or the event it belongs to
            instant_risk = p_info["risk"] if p_info else 0.0
            ev_tier, ev_peak = event_levels.get(tid, (None, 0.0))
            tier = risk_tier(instant_risk)

            if ev_tier == "high" or tier == "high":
                color = COLOR_HIGH
                risk_tag = f"HIGH {max(instant_risk, ev_peak):.0f}%"
                box_thick = 2
            elif ev_tier == "medium" or tier == "medium":
                color = COLOR_MED
                risk_tag = f"MED {max(instant_risk, ev_peak):.0f}%"
                box_thick = 2
            else:
                color = COLOR_SAFE
                risk_tag = "SAFE"
                box_thick = 2

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thick, cv2.LINE_AA)

            # High-contrast dark slate HUD badge with crisp left severity stripe
            disp_id = display_id_map.get(tid, tid)
            text = f"#{disp_id} {cls_name} | {spd_str}{dist_str} | {risk_tag}"
            font_scale = 0.44 if w < 900 else 0.50
            font_thick = 1
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)

            badge_y1 = max(0, y1 - th - 9)
            badge_y2 = y1
            badge_x2 = min(w, x1 + tw + 14)
            cv2.rectangle(frame, (x1, badge_y1), (badge_x2, badge_y2), (20, 20, 24), -1)
            cv2.rectangle(frame, (x1, badge_y1), (min(badge_x2, x1 + 4), badge_y2), color, -1)
            cv2.putText(frame, text, (x1 + 8, badge_y2 - 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (248, 248, 248), font_thick, cv2.LINE_AA)

        # 2. Draw conflict lines between interacting high/medium risk vehicles
        ego_anchor = (w // 2, h - 35)
        conflicts = frame_conflicts.get(key, [])
        for c in conflicts:
            a, b = c["a"], c["b"]
            is_a_ego = (a == 0 or a in ego_tids)
            is_b_ego = (b == 0 or b in ego_tids)

            if is_a_ego and b in vehicle_centers:
                ca = ego_anchor
                cb = vehicle_centers[b]
            elif is_b_ego and a in vehicle_centers:
                ca = vehicle_centers[a]
                cb = ego_anchor
            elif a in vehicle_centers and b in vehicle_centers:
                ca = vehicle_centers[a]
                cb = vehicle_centers[b]
            else:
                continue

            line_color = COLOR_HIGH if risk_tier(c["risk"]) == "high" else COLOR_MED
            cv2.line(frame, ca, cb, line_color, 2, cv2.LINE_AA)

            # Midpoint tag (explicitly shows instantaneous frame TTC)
            mx, my = (ca[0] + cb[0]) // 2, (ca[1] + cb[1]) // 2
            mid_text = f"Inst TTC {fmt_ttc(c['ttc'])} | {c['dist']:.1f}m"
            (mtw, mth), _ = cv2.getTextSize(mid_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(frame, (mx - mtw // 2 - 4, my - mth - 4), (mx + mtw // 2 + 4, my + 4), (0, 0, 0), -1)
            cv2.putText(frame, mid_text, (mx - mtw // 2, my), cv2.FONT_HERSHEY_SIMPLEX, 0.45, line_color, 1, cv2.LINE_AA)

        # 3. Top HUD Bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 38), (15, 15, 18), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        # Status text in HUD: explicitly distinguishes Instantaneous TTC vs Event Min TTC
        ego_spd = ego_speed_map.get(key)
        ego_tag = f" | Ego {ego_spd:.0f} km/h" if ego_spd is not None else ""
        if len(live_events):
            top_ev = live_events.sort_values("risk_peak", ascending=False).iloc[0]
            ev_a, ev_b = int(top_ev.track_id_a), int(top_ev.track_id_b)
            tid_a_str = _disp_label(ev_a)
            tid_b_str = _disp_label(ev_b)
            inst_ttc = pair_inst_ttc_map.get((min(ev_a, ev_b), max(ev_a, ev_b), key), float("inf"))
            ev_min_ttc = float(top_ev.min_ttc) if pd.notna(top_ev.min_ttc) else float("inf")
            if np.isfinite(inst_ttc) and inst_ttc < 10.0:
                if np.isfinite(ev_min_ttc) and abs(inst_ttc - ev_min_ttc) > 0.15:
                    ttc_hud = f"Inst TTC {inst_ttc:.2f}s (Min {ev_min_ttc:.2f}s)"
                else:
                    ttc_hud = f"Inst TTC {inst_ttc:.2f}s"
            elif np.isfinite(ev_min_ttc) and ev_min_ttc < 10.0:
                ttc_hud = f"Inst TTC >10s (Min {ev_min_ttc:.2f}s)"
            else:
                ttc_hud = "Inst TTC >10s"
            hud_text = (
                f"[!] {str(top_ev.risk_level).upper()} ALERT: {tid_a_str} & {tid_b_str} "
                f"({str(top_ev.conflict_type).title()}) - Peak {top_ev.risk_peak:.0f}% | {ttc_hud}{ego_tag}"
            )
            hud_color = COLOR_HIGH if top_ev.risk_level == "high" else COLOR_MED
        elif len(conflicts):
            top_c = max(conflicts, key=lambda x: x["risk"])
            tid_a_str = _disp_label(int(top_c["a"]))
            tid_b_str = _disp_label(int(top_c["b"]))
            hud_text = f"[!] CAUTION: {tid_a_str} & {tid_b_str} - Risk {top_c['risk']:.0f}% | Inst TTC {fmt_ttc(top_c['ttc'])}{ego_tag}"
            hud_color = COLOR_HIGH if risk_tier(top_c["risk"]) == "high" else COLOR_MED
        else:
            n_active = len([tid for tid in vehicle_centers if tid not in ego_tids and tid != 0])
            hud_text = f"[OK] {n_active} Tracked{ego_tag} | Nominal Headways"
            hud_color = COLOR_SAFE

        hud_scale = 0.48 if w < 900 else 0.55
        timer_text = f"Time: {t:4.1f}s"
        (ttw, _), _ = cv2.getTextSize(timer_text, cv2.FONT_HERSHEY_SIMPLEX, hud_scale, 1)
        max_hud_w = max(120, w - ttw - 36)
        while len(hud_text) > 12 and cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, hud_scale, 2)[0][0] > max_hud_w:
            hud_text = hud_text[:-4] + "..."
        cv2.putText(frame, hud_text, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, hud_scale, hud_color, 2, cv2.LINE_AA)
        cv2.putText(frame, timer_text, (w - ttw - 14, 25), cv2.FONT_HERSHEY_SIMPLEX, hud_scale, (215, 215, 215), 1, cv2.LINE_AA)

        if use_av and stream and container:
            av_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
            for packet in stream.encode(av_frame):
                container.mux(packet)
        elif out is not None:
            out.write(frame)

        frame_idx += 1

    cap.release()
    if use_av and stream and container:
        for packet in stream.encode():
            container.mux(packet)
        container.close()
    elif out is not None:
        out.release()
