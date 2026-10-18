"""Drawing boxes, track IDs, trajectories and risk overlays on frames."""
import cv2
import pandas as pd

COLORS = {"safe": (80, 160, 80), "low": (0, 200, 255), "medium": (0, 140, 255), "high": (0, 0, 230)}  # BGR


def render_video(video_path: str, tracks: pd.DataFrame, events: pd.DataFrame, out_path: str):
    """Draw every tracked box; vehicles inside a conflict event turn orange/red for its duration."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    by_frame = dict(tuple(tracks.groupby("frame")))
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_idx / fps
        live = events[(events.t_start <= t) & (events.t_end >= t)]
        level = {}
        for _, e in live.iterrows():
            for tid in (e.track_id_a, e.track_id_b):
                level[int(tid)] = e.risk_level
        for _, r in by_frame.get(frame_idx, pd.DataFrame()).iterrows():
            color = COLORS.get(level.get(int(r.track_id), "safe"))
            cv2.rectangle(frame, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), color, 2)
            cv2.putText(frame, f"#{int(r.track_id)}", (int(r.x1), int(r.y1) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        for i, (_, e) in enumerate(live.iterrows()):
            text = f"{e.risk_level.upper()} {e.risk_peak:.0f}%  {e.conflict_type}  #{e.track_id_a}-#{e.track_id_b}"
            cv2.putText(frame, text, (20, 40 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 230), 2)
        out.write(frame)
        frame_idx += 1
    cap.release()
    out.release()
