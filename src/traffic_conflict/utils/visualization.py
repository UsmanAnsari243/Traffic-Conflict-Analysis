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
                 traj: pd.DataFrame | None = None, pairs: pd.DataFrame | None = None):
    """Draw multi-vehicle tracking boxes with real-time speed and color-coded risk HUD.

    Green: Safe (nominal headways or parked cars)
    Orange: Medium Risk (proximity/closing speed warning)
    Red: High Risk (critical near-miss, short TTC)
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    # Initialize high-compatibility H.264 video writer (HTML5 web browser compatible)
    use_av = False
    container = None
    stream = None
    out = None

    try:
        import av
        container = av.open(out_path, mode="w", options={"movflags": "+faststart"})
        fps_fraction = Fraction(float(fps)).limit_denominator(1000)
        stream = container.add_stream("h264", rate=fps_fraction)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "22", "preset": "fast"}
        use_av = True
    except Exception as exc:
        print(f"[Warning] PyAV H.264 writer init failed: {exc}. Falling back to OpenCV mp4v.")
        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        use_av = False

    # Phantom host-vehicle boxes (hood / handlebars): same rule as the trajectory stage
    ego_tids = set(filter_ego_tracks(tracks, w, h)[1]) if not tracks.empty else set()
    ego_tids.add(EGO_TRACK_ID)

    by_frame = dict(tuple(tracks.groupby("frame"))) if not tracks.empty else {}

    # Trajectories and pairs exist only on the ~10 Hz resampled frames. Every video frame looks up the
    # latest sample at or before it, so 30 fps footage does not flicker on 2 of every 3 frames.
    sample_frames = sorted(set(traj.frame.astype(int))) if traj is not None and len(traj) else []
    rs = int(np.median(np.diff(sample_frames))) if len(sample_frames) > 1 else max(1, round(fps / 10))

    def key_of(f: int) -> int:
        return f - (f % rs)

    speed_map: dict[tuple[int, int], float] = {}
    if traj is not None and "speed" in traj.columns:
        for r in traj.itertuples():
            speed_map[(int(r.track_id), int(r.frame))] = round(float(r.speed) * 3.6, 1)

    pair_risk_map: dict[tuple[int, int], dict] = {}
    frame_conflicts: dict[int, list[dict]] = {}
    if pairs is not None and len(pairs) and "risk" in pairs.columns:
        for r in pairs.itertuples():
            f = int(r.frame)
            a, b = int(r.track_id_a), int(r.track_id_b)
            r_val = float(r.risk)
            ttc_val = float(getattr(r, "ttc_2d", getattr(r, "ttc_capped", getattr(r, "ttc", np.inf))))
            dist_val = float(getattr(r, "distance", 0.0))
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
        t = frame_idx / fps

        # Check for active macro events from pipeline
        # hold each alert for ALERT_HOLD_S after it ends: a fast near miss lasts 0.1-0.2 s, too short to see
        live_events = (events[(events.t_start <= t) & (events.t_end + ALERT_HOLD_S >= t)]
                       if len(events) else pd.DataFrame())
        event_levels: dict[int, tuple[str, float]] = {}
        for _, e in live_events.iterrows():
            for tid in (int(e.track_id_a), int(e.track_id_b)):
                event_levels[tid] = (str(e.risk_level).lower(), float(e.risk_peak))

        current_boxes = by_frame.get(frame_idx, pd.DataFrame())
        vehicle_centers: dict[int, tuple[int, int]] = {}
        key = key_of(frame_idx)

        # 1. Draw each tracked vehicle
        for _, r in current_boxes.iterrows():
            tid = int(r.track_id)
            if tid in ego_tids or tid == 0:
                continue

            x1, y1, x2, y2 = int(r.x1), int(r.y1), int(r.x2), int(r.y2)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            vehicle_centers[tid] = (cx, cy)
            cls_name = str(getattr(r, "cls", "car")).title()

            # Speed: None = no trajectory here (beyond the calibrated range or a flicker track)
            spd = speed_map.get((tid, key))
            if spd is None:
                spd_str = "far"
            elif spd < 2.0:
                spd_str = "0 km/h (PARKED)"
            else:
                spd_str = f"{spd:.0f} km/h"

            # Risk tier: the live pair risk (already kinematically gated) or the event it belongs to
            p_info = pair_risk_map.get((tid, key))
            instant_risk = p_info["risk"] if p_info else 0.0
            ev_tier, ev_peak = event_levels.get(tid, (None, 0.0))
            tier = risk_tier(instant_risk)

            if ev_tier == "high" or tier == "high":
                color = COLOR_HIGH
                risk_tag = f"HIGH RISK ({max(instant_risk, ev_peak):.0f}%)"
                badge_bg = (30, 30, 220)
                box_thick = 3
            elif ev_tier == "medium" or tier == "medium":
                color = COLOR_MED
                risk_tag = f"MED RISK ({max(instant_risk, ev_peak):.0f}%)"
                badge_bg = (0, 120, 240)
                box_thick = 2
            else:
                color = COLOR_SAFE
                risk_tag = "SAFE"
                badge_bg = (30, 140, 30)
                box_thick = 2

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thick)

            # Badge text: "#{tid} {cls} | {spd_str} | {risk_tag}"
            text = f"#{tid} {cls_name} | {spd_str} | {risk_tag}"
            font_scale = 0.52
            font_thick = 1
            (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)

            badge_y1 = max(0, y1 - th - 8)
            badge_y2 = y1
            badge_x2 = min(w, x1 + tw + 10)
            # Background badge
            cv2.rectangle(frame, (x1, badge_y1), (badge_x2, badge_y2), badge_bg, -1)
            # Text on badge
            cv2.putText(frame, text, (x1 + 5, badge_y2 - 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)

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

            # Midpoint tag
            mx, my = (ca[0] + cb[0]) // 2, (ca[1] + cb[1]) // 2
            mid_text = f"TTC {fmt_ttc(c['ttc'])} | {c['dist']:.1f}m"
            (mtw, mth), _ = cv2.getTextSize(mid_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(frame, (mx - mtw // 2 - 4, my - mth - 4), (mx + mtw // 2 + 4, my + 4), (0, 0, 0), -1)
            cv2.putText(frame, mid_text, (mx - mtw // 2, my), cv2.FONT_HERSHEY_SIMPLEX, 0.45, line_color, 1, cv2.LINE_AA)

        # 3. Top HUD Bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 38), (15, 15, 18), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        # Status text in HUD
        if len(live_events):
            top_ev = live_events.sort_values("risk_peak", ascending=False).iloc[0]
            tid_a_str = "Host (Learner)" if (int(top_ev.track_id_a) == 0 or int(top_ev.track_id_a) in ego_tids) else f"#{int(top_ev.track_id_a)}"
            tid_b_str = "Host (Learner)" if (int(top_ev.track_id_b) == 0 or int(top_ev.track_id_b) in ego_tids) else f"#{int(top_ev.track_id_b)}"
            hud_text = f"[!] {str(top_ev.risk_level).upper()} ALERT: {tid_a_str} & {tid_b_str} ({str(top_ev.conflict_type).title()}) - Risk {top_ev.risk_peak:.0f}% | Min TTC {top_ev.min_ttc:.2f}s"
            hud_color = COLOR_HIGH if top_ev.risk_level == "high" else COLOR_MED
        elif len(conflicts):
            top_c = max(conflicts, key=lambda x: x["risk"])
            tid_a_str = "Host" if (top_c["a"] == 0 or top_c["a"] in ego_tids) else f"#{top_c['a']}"
            tid_b_str = "Host" if (top_c["b"] == 0 or top_c["b"] in ego_tids) else f"#{top_c['b']}"
            hud_text = f"[!] CAUTION: {tid_a_str} & {tid_b_str} Proximity Conflict - Risk {top_c['risk']:.0f}% | TTC {fmt_ttc(top_c['ttc'])}"
            hud_color = COLOR_HIGH if risk_tier(top_c["risk"]) == "high" else COLOR_MED
        else:
            n_active = len([tid for tid in vehicle_centers if tid not in ego_tids and tid != 0])
            hud_text = f"[OK] ALL SAFE: {n_active} Vehicles Tracked | Nominal Headways"
            hud_color = COLOR_SAFE

        cv2.putText(frame, hud_text, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hud_color, 2, cv2.LINE_AA)
        timer_text = f"Time: {t:4.1f}s"
        cv2.putText(frame, timer_text, (w - 130, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA)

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
