"""Turns per-frame tracks into trajectories with speed, heading, acceleration and ego-motion compensation."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from ..utils.io import TRAJ_COLUMNS
from .calibration import pixels_to_metres


def filter_ego_tracks(tracks: pd.DataFrame, frame_w: int, frame_h: int) -> tuple[pd.DataFrame, set[int]]:
    """Detect and remove phantom ego-vehicle tracks (e.g. host motorcycle windshield/handlebars or car hood).

    A track is an ego vehicle artifact if:
    - In its initial appearance, it covers > 25% of the frame and touches the bottom edge (y2 >= 0.88 * h).
    """
    if tracks.empty:
        return tracks, set()
    ego_tids = set()
    screen_area = frame_w * frame_h
    for tid, grp in tracks.groupby("track_id"):
        first = grp.iloc[0]
        w_box = first.x2 - first.x1
        h_box = first.y2 - first.y1
        area_frac = (w_box * h_box) / screen_area
        if (first.y2 >= 0.88 * frame_h and w_box >= 0.30 * frame_w) or area_frac > 0.45:
            ego_tids.add(int(tid))
    clean = tracks[~tracks.track_id.isin(ego_tids)].copy()
    return clean, ego_tids


def classify_stationary_tracks(video_path: str, tracks: pd.DataFrame, fps: float) -> set[int]:
    """Identify stationary/parked vehicles using the Independent Motion Index (IMI).

    Compares the vehicle's movement across consecutive frames with the local road background
    motion estimated via optical flow. Vehicles whose movement matches the static background
    (IMI < 0.8 px/frame) are stationary (parked/stopped).
    """
    if tracks.empty or not video_path:
        return set()
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return set()
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280

    stationary = set()
    for tid, grp in tracks.groupby("track_id"):
        if len(grp) < 8:
            continue
        frames = grp.frame.unique()
        diffs = []
        step = max(3, len(frames) // 6)
        for i in range(0, len(frames) - 4, step):
            f1, f2 = int(frames[i]), int(frames[min(i + 4, len(frames) - 1)])
            if f2 <= f1:
                continue
            r1 = grp[grp.frame == f1].iloc[0]
            r2 = grp[grp.frame == f2].iloc[0]

            cap.set(cv2.CAP_PROP_POS_FRAMES, f1)
            ok1, im1 = cap.read()
            cap.set(cv2.CAP_PROP_POS_FRAMES, f2)
            ok2, im2 = cap.read()
            if not ok1 or not ok2:
                continue

            g1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY)

            cx, cy = int((r1.x1 + r1.x2) / 2), int(r1.y2)
            y_min, y_max = max(0, cy - 60), min(h, cy + 60)
            x_min, x_max = max(0, cx - 80), min(w, cx + 80)

            mask = np.zeros_like(g1)
            mask[y_min:y_max, x_min:x_max] = 255
            mask[int(r1.y1):int(r1.y2), int(r1.x1):int(r1.x2)] = 0

            pts1 = cv2.goodFeaturesToTrack(g1, mask=mask, maxCorners=40, qualityLevel=0.01, minDistance=6)
            if pts1 is not None and len(pts1) >= 4:
                pts2, st, _ = cv2.calcOpticalFlowPyrLK(g1, g2, pts1, None)
                valid = (st == 1)
                if valid.sum() >= 4:
                    M, _ = cv2.estimateAffinePartial2D(pts1[valid], pts2[valid])
                    if M is not None:
                        p1 = np.array([[(r1.x1 + r1.x2) / 2, r1.y2, 1.0]])
                        expected_p2 = (M @ p1.T).T[0]
                        actual_p2 = np.array([(r2.x1 + r2.x2) / 2, r2.y2])
                        diff = float(np.linalg.norm(actual_p2 - expected_p2)) / max(1, f2 - f1)
                        diffs.append(diff)
        if diffs and float(np.median(diffs)) < 0.8:
            stationary.add(int(tid))
    cap.release()
    return stationary


def _smooth_derive(track: pd.DataFrame, fps: float) -> pd.DataFrame:
    n = len(track)
    win = min(int(fps * 0.5) | 1, n if n % 2 else n - 1)   # ~0.5 s odd window
    dt = 1.0 / fps
    tr = track.copy()
    tr["x"] = savgol_filter(track["x"], win, 2)
    tr["y"] = savgol_filter(track["y"], win, 2)
    tr["vx"] = savgol_filter(track["x"], win, 2, deriv=1, delta=dt)
    tr["vy"] = savgol_filter(track["y"], win, 2, deriv=1, delta=dt)
    tr["speed"] = np.hypot(tr["vx"], tr["vy"])
    tr["accel"] = savgol_filter(tr["speed"], win, 2, deriv=1, delta=dt)
    heading = np.arctan2(tr["vy"], tr["vx"])
    tr["heading"] = pd.Series(np.where(tr["speed"] > 0.5, heading, np.nan),
                              index=tr.index).ffill().bfill().fillna(0.0)
    return tr


def tracks_to_trajectories(tracks: pd.DataFrame, H: np.ndarray, fps: float,
                           out_hz: float = 10.0, min_seconds: float = 1.0,
                           video_path: str | None = None,
                           frame_dims: tuple[int, int] | None = None) -> pd.DataFrame:
    if tracks.empty:
        return pd.DataFrame(columns=TRAJ_COLUMNS)

    tracks = tracks.sort_values(["track_id", "frame"]).copy()
    w = frame_dims[0] if frame_dims else 1280
    h = frame_dims[1] if frame_dims else 720

    stationary_tids = set()
    is_dashcam = False
    v_cam_mps = 10.5  # ~38 km/h typical urban approach velocity

    if video_path and Path(video_path).exists():
        # 1. Filter ego vehicle tracks
        tracks, ego_tids = filter_ego_tracks(tracks, w, h)
        if len(ego_tids) > 0:
            is_dashcam = True

        # 2. Classify stationary / parked vehicles
        try:
            stationary_tids = classify_stationary_tracks(video_path, tracks, fps)
        except Exception:
            stationary_tids = set()

    # If it is a moving dashcam recording, synthesize the Host Ego-Vehicle (Track 0)
    if is_dashcam and not tracks.empty:
        min_f = int(tracks.frame.min())
        max_f = int(tracks.frame.max())
        ego_rows = []
        for f in range(min_f, max_f + 1):
            ego_rows.append({
                "scene_id": str(tracks.scene_id.iloc[0]),
                "frame": f,
                "track_id": 0,
                "cls": "ego_vehicle",
                "conf": 1.0,
                "x1": w * 0.45,
                "y1": h * 0.85,
                "x2": w * 0.55,
                "y2": h * 0.98,
            })
        tracks = pd.concat([pd.DataFrame(ego_rows), tracks], ignore_index=True)

    # Ground contact point = bottom-centre of box, clamped against vanishing horizon singularity
    tracks["u"] = (tracks["x1"] + tracks["x2"]) / 2
    tracks["v"] = tracks["y2"].clip(lower=h * 0.35)
    xy = pixels_to_metres(H, tracks[["u", "v"]].to_numpy())
    tracks["x"], tracks["y"] = xy[:, 0], xy[:, 1]

    out = []
    for tid, tr in tracks.groupby("track_id"):
        tid = int(tid)
        if len(tr) < fps * min_seconds:          # drop flicker tracks
            continue
        # fill frames where the detector missed the car (up to 1 s) by interpolation
        tr = tr.set_index("frame").reindex(range(int(tr.frame.min()), int(tr.frame.max()) + 1))
        tr[["x", "y", "u", "v"]] = tr[["x", "y", "u", "v"]].interpolate(limit=int(fps))
        tr = tr.ffill().rename_axis("frame").reset_index().dropna(subset=["x"])
        derived = _smooth_derive(tr, fps)

        if tid in stationary_tids:
            # Parked or stationary: zero out physical speeds
            derived["vx"] = 0.0
            derived["vy"] = 0.0
            derived["speed"] = 0.0
            derived["accel"] = 0.0
        elif tid == 0:
            # Ego vehicle: moving forward along lane
            derived["vx"] = 0.0
            derived["vy"] = v_cam_mps
            derived["speed"] = v_cam_mps
            derived["accel"] = 0.0
            derived["heading"] = np.pi / 2

        out.append(derived)

    if not out:
        return pd.DataFrame(columns=TRAJ_COLUMNS)

    traj = pd.concat(out, ignore_index=True)
    step = max(1, round(fps / out_hz))
    traj = traj[traj.frame % step == 0].copy()   # resample to ~10 Hz
    traj["t"] = traj["frame"] / fps
    traj["source"] = "video"
    traj["track_id"] = traj["track_id"].astype(int)
    return traj[TRAJ_COLUMNS].reset_index(drop=True)
