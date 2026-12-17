"""Visual odometry, camera roll estimation, pose chaining, and frame timing recovery."""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .calibration import (
    derotate_points,
    estimate_frame_roll,
    homography_horizon_y,
    pixels_to_metres,
)

MAX_SPEED_MPS = 45.0       # 162 km/h: anything faster is a projection artefact
ODOMETRY_HZ = 10.0
ROAD_ROI = (0.36, 0.90, 0.05, 0.95)   # rows/cols (fractions) used for road-surface odometry


def _rigid_2d(src: np.ndarray, dst: np.ndarray, thresh: float = 0.4):
    """Rigid (rotation + translation, no scale) fit dst ~= R src + t with RANSAC. Returns (angle, t) or None."""
    if len(src) < 8:
        return None
    M, inl = cv2.estimateAffinePartial2D(
        src.astype(np.float32),
        dst.astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=thresh,
        maxIters=500,
    )
    if M is None or inl is None or int(inl.sum()) < 6:
        return None
    a = float(np.arctan2(M[1, 0], M[0, 0]))
    c, s = np.cos(a), np.sin(a)
    m = inl.ravel() == 1
    t = np.median(dst[m] - src[m] @ np.array([[c, -s], [s, c]]).T, axis=0)
    return a, t


def _check_planar_consistency(ga: np.ndarray, gb: np.ndarray) -> bool:
    """Reject pitch-dive / perspective distortion bursts where apparent ground scale or yaw jumps unrealistically."""
    if len(ga) < 8:
        return False
    M, inl = cv2.estimateAffinePartial2D(
        ga.astype(np.float32),
        gb.astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=1.5,
        maxIters=500,
    )
    if M is None or inl is None or int(inl.sum()) < 6:
        return False
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    rot = abs(float(np.arctan2(M[1, 0], M[0, 0])))
    if not (0.80 <= scale <= 1.25) or rot > 0.35:
        return False
    return not (len(ga) >= 25 and int(inl.sum()) < max(6, int(0.15 * len(ga))))


def _grid_road_features(
    gray: np.ndarray,
    mask: np.ndarray,
    y_min: int,
    y_max: int,
    x_min: int,
    x_max: int,
    min_dist: int,
) -> np.ndarray:
    """Sample goodFeaturesToTrack across a coarse spatial grid so smooth asphalt keeps road corners."""
    rows, cols = 5, 10
    if y_max - y_min < rows * 6 or x_max - x_min < cols * 8:
        return np.empty((0, 1, 2), dtype=np.float32)
    ys = np.linspace(y_min, y_max, rows + 1).astype(int)
    xs = np.linspace(x_min, x_max, cols + 1).astype(int)
    pts_list = []
    for r in range(rows):
        ry0, ry1 = int(ys[r]), int(ys[r + 1])
        if ry1 - ry0 < 5:
            continue
        for c in range(cols):
            cx0, cx1 = int(xs[c]), int(xs[c + 1])
            if cx1 - cx0 < 5:
                continue
            sub_mask = mask[ry0:ry1, cx0:cx1]
            if not np.any(sub_mask):
                continue
            tp = cv2.goodFeaturesToTrack(
                gray[ry0:ry1, cx0:cx1],
                maxCorners=12,
                qualityLevel=0.0025,
                minDistance=max(3, min_dist),
                mask=sub_mask,
            )
            if tp is not None and len(tp):
                arr = tp.reshape(-1, 2) + np.array([cx0, ry0], dtype=np.float32)
                pts_list.append(arr)
    if not pts_list:
        return np.empty((0, 1, 2), dtype=np.float32)
    return np.vstack(pts_list).reshape(-1, 1, 2).astype(np.float32)


def _detect_frame_times(diffs, fps: float, n_frames: int, pos_msec=None) -> tuple[np.ndarray | None, str | None]:
    """Detect real capture timestamps from VFR POS_MSEC or duplicated-frame cadence."""
    if pos_msec is not None and n_frames >= 10:
        ms = np.asarray(pos_msec[:n_frames], dtype=float)
        if len(ms) >= 10 and np.isfinite(ms).all():
            ts = (ms - ms[0]) / 1000.0
            dt = np.diff(ts)
            if len(dt) >= 9 and np.all(np.isfinite(dt)) and np.all(dt > 1e-4):
                dt_nom = 1.0 / max(float(fps), 1e-6)
                t_nom = np.arange(len(ts), dtype=float) * dt_nom
                max_drift = float(np.max(np.abs(ts - t_nom)))
                p90_rel = float(np.percentile(np.abs(dt - dt_nom) / dt_nom, 90))
                if (max_drift > max(0.025, 0.75 * dt_nom) and p90_rel > 0.08) or (
                    p90_rel > 0.15 and float(np.std(dt)) > 0.005
                ):
                    if len(ts) < n_frames:
                        med_dt = float(np.median(dt))
                        ts = np.r_[ts, ts[-1] + np.arange(1, n_frames - len(ts) + 1) * med_dt]
                    return ts[:n_frames], "vfr"

    d = np.asarray(diffs, dtype=float)
    if len(d) < 10 or not np.isfinite(d).any():
        return None, None
    med = float(np.nanmedian(d))
    dup = np.nan_to_num(d, nan=med) < min(0.5, 0.03 * med)
    frac = float(dup.mean())
    if med < 0.3 or frac < 0.03 or frac > 0.5:     # static scene, or no / implausible repeat pattern
        return None, None
    step = np.where(dup, 0.0, 1.0)
    t = np.r_[0.0, np.cumsum(step)] * (len(d) / max(step.sum(), 1.0)) / fps   # same total duration
    if len(t) < n_frames:
        t = np.r_[t, t[-1] + np.arange(1, n_frames - len(t) + 1) / fps]
    return t[:n_frames], "repeated"


def frame_times(diffs, fps: float, n_frames: int, pos_msec=None) -> np.ndarray | None:
    """Capture time of every frame, or None when the clip has constant frame rate without repeats.

    Handles both duplicated-frame cadence (e.g. 25 -> 30 fps) and true variable frame-rate (VFR)
    streams via CAP_PROP_POS_MSEC when timestamps are strictly monotonic and diverge from 1/fps.
    """
    return _detect_frame_times(diffs, fps, n_frames, pos_msec=pos_msec)[0]


def _retime(frames: np.ndarray, values: np.ndarray, t_eff: np.ndarray | None, fps: float) -> np.ndarray:
    """Values measured at true capture times -> values at the nominal (evenly spaced) frame times."""
    if t_eff is None or len(frames) < 3:
        return values
    fr = np.asarray(frames, dtype=int).clip(0, len(t_eff) - 1)
    te = t_eff[fr]
    keep = np.r_[True, np.diff(te) > 1e-9]          # a repeated frame carries no new measurement
    if keep.sum() < 2:
        return values
    return np.interp(fr / fps, te[keep], np.asarray(values, dtype=float)[keep])


def _interval_dt(f0: int, f1: int, fps: float, t_eff: np.ndarray | None = None) -> float:
    if t_eff is not None and 0 <= int(f0) < int(f1) < len(t_eff):
        dt = float(t_eff[int(f1)] - t_eff[int(f0)])
        if dt > 1e-4:
            return dt
    return max(int(f1) - int(f0), 1) / max(float(fps), 1e-6)


def _reject_outlier_motions(samples, fps: float, t_eff: np.ndarray | None = None):
    """Drop isolated interval motion spikes while preserving genuine braking/swerving trajectories."""
    n = len(samples)
    if n == 0:
        return samples
    dt_arr = np.array([_interval_dt(f0, f1, fps, t_eff) for f0, f1, _ in samples], dtype=float)
    vx = np.array([float(e[1][0]) / dt_arr[i] if e is not None else np.nan for i, (_, _, e) in enumerate(samples)], dtype=float)
    vy = np.array([float(e[1][1]) / dt_arr[i] if e is not None else np.nan for i, (_, _, e) in enumerate(samples)], dtype=float)
    sp = np.hypot(vx, vy)
    if np.isfinite(sp).sum() < 5:
        return samples
    med_sp = pd.Series(sp).rolling(9, center=True, min_periods=3).median().to_numpy()
    bad = np.isfinite(sp) & np.isfinite(med_sp) & (np.abs(sp - med_sp) > np.maximum(4.5, 0.55 * med_sp))
    # Catch only single isolated vertical/pitch spikes flanked by mutually consistent neighbors
    for i in range(1, n - 1):
        if (
            not bad[i]
            and np.isfinite(vy[i])
            and np.isfinite(vy[i - 1])
            and np.isfinite(vy[i + 1])
            and abs(vy[i - 1] - vy[i + 1]) <= 3.0
            and abs(vy[i] - 0.5 * (vy[i - 1] + vy[i + 1])) > max(10.0, 28.0 * dt_arr[i])
        ):
            bad[i] = True
    return [(f0, f1, None if b else e) for (f0, f1, e), b in zip(samples, bad)]


def _chain_poses(samples, fps: float, n_frames: int, t_eff: np.ndarray | None = None) -> tuple[pd.DataFrame, float]:
    """Accumulate per-interval road motions into camera->world poses (world = camera at first sample).

    Returns (poses indexed by every frame with columns a, tx, ty; fraction of failed intervals).
    """
    if not samples:
        return pd.DataFrame(), 1.0
    fail_frac = sum(e is None for *_, e in samples) / len(samples)   # measurement failures only
    samples = _reject_outlier_motions(samples, fps, t_eff=t_eff)     # pitch-dive / outlier bursts dropped
    P = np.eye(3)
    rows = [(samples[0][0], 0.0, 0.0, 0.0)]
    last = None
    consec_fail = 0
    for _, f1, est in samples:
        if est is None:
            consec_fail += 1
            if last is None:
                est = (0.0, np.zeros(2))
            elif consec_fail <= 2:
                est = last
            else:
                decay = 0.5 ** (consec_fail - 2)
                est = (0.0, np.asarray(last[1], dtype=float) * decay)
        else:
            consec_fail = 0
            last = est
        a, t = est
        c, s = np.cos(a), np.sin(a)
        T = np.array([[c, -s, t[0]], [s, c, t[1]], [0, 0, 1.0]])   # static point: cam_f0 -> cam_f1
        P = P @ np.linalg.inv(T)
        rows.append((f1, float(np.arctan2(P[1, 0], P[0, 0])), float(P[0, 2]), float(P[1, 2])))
    poses = pd.DataFrame(rows, columns=["frame", "a", "tx", "ty"]).set_index("frame")
    poses["a"] = np.unwrap(poses["a"].to_numpy())
    for c in ("a", "tx", "ty"):
        poses[c] = _retime(poses.index.to_numpy(), poses[c].to_numpy(), t_eff, fps)
    win = 11 if len(poses) >= 11 else (len(poses) // 2) * 2 - 1   # ~1 s at 10 Hz: a vehicle cannot jerk faster
    if win >= 5:
        for c in ("a", "tx", "ty"):
            poses[c] = savgol_filter(poses[c].to_numpy(), win, 2)
    full = range(max(n_frames, int(poses.index.max()) + 1))
    poses = poses.reindex(full).interpolate(limit_area="inside").ffill().bfill()
    return poses, fail_frac


def scan_video_motion(
    video_path: str,
    tracks: pd.DataFrame,
    H: np.ndarray | None,
    fps: float,
    frame_w: int,
    frame_h: int,
    ego_tids=(),
    sample_hz: float = ODOMETRY_HZ,
    active_area: tuple[int, int, int, int] | None = None,
    ego_tracks: pd.DataFrame | None = None,
) -> dict | None:
    """One sequential pass over the video.

    Returns {"step", "samples": [(f0, f1, (angle, t) | None)], "imi": {track_id: [(f0, f1, dx, dy)]},
    "rolls": {frame: roll_rad}, "n_frames", "t_eff", "vfr", "repeated_frames", "fps_eff"}.
    samples are the road-surface rigid motions (camera frame f0 -> f1, metres); all None when H is None.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    # Keep inter-sample optical-flow displacement within PyrLK capture radius (~40-67 ms step)
    eff_hz = max(float(sample_hz), min(25.0, 0.5 * float(fps))) if fps >= 24.0 else float(sample_hz)
    step = max(1, round(fps / eff_hz))
    clean_tracks = tracks[~tracks.track_id.isin(ego_tids)] if (len(tracks) and ego_tids) else tracks
    by_frame = {int(f): g for f, g in clean_tracks.groupby("frame")} if len(clean_tracks) else {}
    # Run sparse/grid optical flow at <=640 px width for speedup on 1080p/4K videos, then scale points back
    flow_scale = min(1.0, 640.0 / max(frame_w, 1))
    fw = max(64, round(frame_w * flow_scale))
    fh = max(64, round(frame_h * flow_scale))
    fx, fy = fw / float(frame_w), fh / float(frame_h)
    cx_full, cy_full = 0.5 * float(frame_w), 0.5 * float(frame_h)
    scale = frame_w / 1280.0
    r0, r1, c0, c1 = ROAD_ROI
    v_h_full = homography_horizon_y(H, frame_w) if H is not None else None
    if v_h_full is not None and 0.0 < v_h_full < 0.70 * frame_h:
        r0 = max(0.20, min(r1 - 0.12, float(v_h_full / frame_h) + 0.04))
    road = np.zeros((fh, fw), np.uint8)
    ry0, ry1 = int(r0 * fh), int(r1 * fh)
    rx0, rx1 = int(c0 * fw), int(c1 * fw)
    road[ry0:ry1, rx0:rx1] = 1
    # Persistent host-vehicle fairing / hood / handlebar mask using median box per ego track
    ego_mask = np.full((fh, fw), 255, np.uint8)
    ego_src = ego_tracks if (ego_tracks is not None and len(ego_tracks)) else (
        tracks[tracks.track_id.isin(ego_tids)] if (ego_tids and len(tracks)) else pd.DataFrame()
    )
    if len(ego_src):
        pad_px = max(6, round(8 * flow_scale))
        min_top = int(0.65 * fh)
        med_boxes = ego_src.groupby("track_id")[["x1", "y1", "x2", "y2"]].median()
        for r in med_boxes.itertuples():
            y_top = max(min_top, int(r.y1 * fy) - pad_px)
            y_bot = min(fh, int(r.y2 * fy) + pad_px)
            if y_bot > y_top:
                ego_mask[
                    y_top:y_bot,
                    max(0, int(r.x1 * fx) - pad_px):min(fw, int(r.x2 * fx) + pad_px),
                ] = 0
    samples, imi = [], defaultdict(list)
    rolls: dict[int, float] = {}
    tile_speed_obs: dict[tuple[int, int], list[float]] = defaultdict(list)
    raw_interval_pts: list[tuple] = []
    prev, f = None, 0
    diffs, prev_small = [], None                       # frame-to-frame change, for duplicate-frame detection
    pos_msec: list[float] = []
    small_w, small_h = max(32, min(160, frame_w // 4)), max(24, min(90, frame_h // 4))
    min_pt_dist = max(3, round(5 * flow_scale))
    while cap.grab():
        raw_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
        ok, im = cap.retrieve()
        pos_msec.append(raw_ms if (ok and np.isfinite(raw_ms) and raw_ms >= 0.0) else np.nan)
        if ok:
            if active_area is not None:                # tracks are in picture coordinates (bars removed)
                ax0, ay0, ax1, ay1 = active_area
                im = im[ay0:ay1, ax0:ax1]
            small = cv2.cvtColor(cv2.resize(im, (small_w, small_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            if prev_small is not None:
                diffs.append(float(np.abs(small.astype(np.int16) - prev_small).mean()))
            prev_small = small.astype(np.int16)
        elif prev_small is not None:
            diffs.append(np.nan)
        if f % step == 0 and ok:
            im_flow = cv2.resize(im, (fw, fh), interpolation=cv2.INTER_AREA) if (im.shape[1] != fw or im.shape[0] != fh) else im
            gray = cv2.cvtColor(im_flow, cv2.COLOR_BGR2GRAY)
            vh_flow = (float(v_h_full) * fy) if (v_h_full is not None and 0.0 < v_h_full < 0.70 * frame_h) else None
            roll_f = estimate_frame_roll(gray, vp_y=vh_flow) if H is not None else 0.0
            rolls[f] = roll_f
            if prev is not None:
                f0, g0, prev_ms, roll_prev = prev
                boxes0, boxes1 = by_frame.get(f0), by_frame.get(f)
                mask = ego_mask.copy()
                if boxes0 is not None:
                    for r in boxes0.itertuples():
                        mask[
                            max(0, int(r.y1 * fy) - 4):min(fh, int(r.y2 * fy) + 4),
                            max(0, int(r.x1 * fx) - 4):min(fw, int(r.x2 * fx) + 4),
                        ] = 0
                pts_global = cv2.goodFeaturesToTrack(
                    g0,
                    maxCorners=700 if flow_scale < 1.0 else 900,
                    qualityLevel=0.005,
                    minDistance=max(4, round(6 * flow_scale)),
                    mask=mask,
                )
                pts_grid = _grid_road_features(g0, mask, ry0, ry1, rx0, rx1, min_pt_dist)
                if pts_global is not None and len(pts_global) and len(pts_grid):
                    pts = np.vstack([pts_global.reshape(-1, 2), pts_grid.reshape(-1, 2)]).reshape(-1, 1, 2)
                elif len(pts_grid):
                    pts = pts_grid
                else:
                    pts = pts_global
                est = None
                a_flow = b_flow = a = b = np.empty((0, 2), dtype=np.float32)
                if pts is not None and len(pts) >= 8:
                    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, gray, pts, None, winSize=(21, 21), maxLevel=4)
                    p0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, g0, p1, None, winSize=(21, 21), maxLevel=4)
                    fb_err = np.hypot(*(pts.reshape(-1, 2) - p0_back.reshape(-1, 2)).T)
                    good = (st.ravel() == 1) & (st_b.ravel() == 1) & (fb_err <= 2.2)
                    a_flow = pts.reshape(-1, 2)[good]
                    b_flow = p1.reshape(-1, 2)[good]
                # Sparse road texture retry inside road ROI if too few road features were found
                if H is not None:
                    ui0 = a_flow[:, 0].astype(int).clip(0, fw - 1) if len(a_flow) else np.empty(0, int)
                    vi0 = a_flow[:, 1].astype(int).clip(0, fh - 1) if len(a_flow) else np.empty(0, int)
                    road_count = int((road[vi0, ui0] == 1).sum()) if len(a_flow) else 0
                    if road_count < 8:
                        road_mask = cv2.bitwise_and(mask, road * 255)
                        pts_r = cv2.goodFeaturesToTrack(
                            g0,
                            maxCorners=400,
                            qualityLevel=0.0015,
                            minDistance=max(3, round(4 * flow_scale)),
                            mask=road_mask,
                        )
                        if pts_r is not None and len(pts_r) >= 8:
                            p1_r, st_r, _ = cv2.calcOpticalFlowPyrLK(g0, gray, pts_r, None, winSize=(21, 21), maxLevel=4)
                            p0_rb, st_rb, _ = cv2.calcOpticalFlowPyrLK(gray, g0, p1_r, None, winSize=(21, 21), maxLevel=4)
                            fb_r = np.hypot(*(pts_r.reshape(-1, 2) - p0_rb.reshape(-1, 2)).T)
                            good_r = (st_r.ravel() == 1) & (st_rb.ravel() == 1) & (fb_r <= 2.2)
                            if good_r.any():
                                ar_f = pts_r.reshape(-1, 2)[good_r]
                                br_f = p1_r.reshape(-1, 2)[good_r]
                                a_flow = np.vstack([a_flow, ar_f]) if len(a_flow) else ar_f
                                b_flow = np.vstack([b_flow, br_f]) if len(b_flow) else br_f
                if len(a_flow):
                    a = a_flow / np.array([fx, fy], dtype=np.float32)
                    b = b_flow / np.array([fx, fy], dtype=np.float32)
                    dt_ms = (raw_ms - prev_ms) / 1000.0 if (np.isfinite(raw_ms) and np.isfinite(prev_ms)) else 0.0
                    dt = dt_ms if dt_ms > 1e-3 else (f - f0) / fps
                    # Host motion from road-surface points, excluding static/vibrating cockpit clusters
                    if H is not None and len(a):
                        ui = a_flow[:, 0].astype(int).clip(0, fw - 1)
                        vi = a_flow[:, 1].astype(int).clip(0, fh - 1)
                        on_road = road[vi, ui] == 1
                        if on_road.sum() >= 8:
                            a_r = a[on_road].copy()
                            b_r = b[on_road].copy()

                            same_bank = (
                                abs(roll_prev) > 0.045
                                and abs(roll_f) > 0.045
                                and (roll_prev * roll_f > 0.0)
                                and abs(roll_f - roll_prev) <= 0.020
                                and abs(roll_prev) <= 0.22
                                and abs(roll_f) <= 0.22
                            )
                            if same_bank:
                                r_mid = 0.5 * (roll_prev + roll_f)
                                a_w = derotate_points(a_r, cx_full, cy_full, r_mid)
                                b_w = derotate_points(b_r, cx_full, cy_full, r_mid)
                            else:
                                a_w, b_w = a_r, b_r
                            if v_h_full is not None and 0.0 < v_h_full < 0.70 * frame_h:
                                min_vh = float(v_h_full) + max(8.0, 0.025 * frame_h)
                                below_h = (a_w[:, 1] >= min_vh) & (b_w[:, 1] >= min_vh)
                            else:
                                below_h = np.ones(len(a_w), dtype=bool)
                            if int(below_h.sum()) >= 8:
                                a_w, b_w = a_w[below_h], b_w[below_h]
                                a_r_sub = a_r[below_h]
                                b_r_sub = b_r[below_h]
                                ga, gb = pixels_to_metres(H, a_w), pixels_to_metres(H, b_w)
                                fin = np.isfinite(ga).all(1) & np.isfinite(gb).all(1)
                                ga, gb = ga[fin], gb[fin]
                                a_r_fin, b_r_fin = a_r_sub[fin], b_r_sub[fin]
                                if len(ga) >= 8:
                                    dy_w = ga[:, 1] - gb[:, 1]
                                    dx_w = ga[:, 0] - gb[:, 0]
                                    disp_px = np.hypot(*(b_r_fin - a_r_fin).T)
                                    tr_idx = np.clip((a_r_fin[:, 1] / max(frame_h / 10.0, 1.0)).astype(int), 0, 9)
                                    tc_idx = np.clip((a_r_fin[:, 0] / max(frame_w / 10.0, 1.0)).astype(int), 0, 9)
                                    for rr_c in set(zip(tr_idx.tolist(), tc_idx.tolist())):
                                        cm = (tr_idx == rr_c[0]) & (tc_idx == rr_c[1])
                                        if int(cm.sum()) >= 2:
                                            tile_speed_obs[rr_c].append(float(np.median(dy_w[cm])) / max(dt, 1e-4))
                                    raw_interval_pts.append((len(samples), f0, f, dt, tr_idx, tc_idx, ga, gb, dy_w, dx_w, disp_px, a_r_fin))
                                    mov_cand = (
                                        (dy_w >= 2.2 * dt)
                                        & (dy_w <= MAX_SPEED_MPS * dt)
                                        & (np.abs(dx_w) <= np.maximum(1.2, 0.85 * dy_w))
                                        & (disp_px >= 0.65 / max(flow_scale, 0.5))
                                    )
                                    n_left = int((mov_cand & (a_r_fin[:, 0] < 0.45 * frame_w)).sum())
                                    n_right = int((mov_cand & (a_r_fin[:, 0] > 0.55 * frame_w)).sum())
                                    if int(mov_cand.sum()) >= 12 and n_left >= 3 and n_right >= 3 and _check_planar_consistency(ga[mov_cand], gb[mov_cand]):
                                        ga, gb = ga[mov_cand], gb[mov_cand]
                                    near_r = (np.hypot(ga[:, 0], ga[:, 1]) <= 40.0) & (np.hypot(gb[:, 0], gb[:, 1]) <= 40.0)
                                    if int(near_r.sum()) >= 10:
                                        ga, gb = ga[near_r], gb[near_r]
                                    if len(ga) >= 8 and _check_planar_consistency(ga, gb):
                                        est = _rigid_2d(ga, gb)
                                        if est is not None:
                                            ang_e, t_e = est
                                            sp_e = float(np.hypot(*t_e)) / max(dt, 1e-4)
                                            crab = sp_e > 2.5 and abs(t_e[0]) > max(0.50 * abs(t_e[1]), 2.5 * dt)
                                            if sp_e > MAX_SPEED_MPS or abs(ang_e) / max(dt, 1e-4) > 0.72 or crab:
                                                est = None
                    # each vehicle against its local background
                    if boxes0 is not None and boxes1 is not None and len(a):
                        cur = {int(r.track_id): r for r in boxes1.itertuples()}
                        for r in boxes0.itertuples():
                            tid = int(r.track_id)
                            if tid in ego_tids or tid not in cur:
                                continue
                            pad = max(30 * scale, 0.6 * max(r.x2 - r.x1, r.y2 - r.y1))
                            ring = (
                                (a[:, 0] > r.x1 - pad)
                                & (a[:, 0] < r.x2 + pad)
                                & (a[:, 1] > r.y1 - pad)
                                & (a[:, 1] < r.y2 + pad)
                            )
                            if ring.sum() < 5:
                                continue
                            M, _ = cv2.estimateAffinePartial2D(
                                a[ring], b[ring], method=cv2.RANSAC, ransacReprojThreshold=1.5
                            )
                            if M is None:
                                continue
                            expected = M @ np.array([(r.x1 + r.x2) / 2, r.y2, 1.0])
                            r2 = cur[tid]
                            actual = np.array([(r2.x1 + r2.x2) / 2, r2.y2])
                            dx, dy = actual - expected
                            imi[tid].append((f0, f, float(dx), float(dy)))
                samples.append((f0, f, est))
            prev = (f, gray, raw_ms if np.isfinite(raw_ms) and raw_ms >= 0.0 else np.nan, roll_f)
        f += 1
    cap.release()

    ego_motion_conf = 0.85
    camera_stability = 0.88
    if raw_interval_pts and tile_speed_obs:
        tile_med = {rc: float(np.median(vals)) for rc, vals in tile_speed_obs.items() if len(vals) >= 3}
        fast_left = sum(1 for (_rr, cc), v in tile_med.items() if v >= 4.0 and cc <= 3)
        fast_right = sum(1 for (_rr, cc), v in tile_med.items() if v >= 4.0 and cc >= 6)
        slow_cockpit = {rc for rc, v in tile_med.items() if v < 2.8}
        if fast_left >= 2 and fast_right >= 2 and len(slow_cockpit) >= 3:
            for s_idx, f0, f1, dt_s, tr_idx, tc_idx, ga_i, gb_i, dy_i, dx_i, disp_i, a_fin_i in raw_interval_pts:
                open_m = np.array([(r, c) not in slow_cockpit for r, c in zip(tr_idx.tolist(), tc_idx.tolist())], dtype=bool)
                n_open = int(open_m.sum())
                if n_open < 6:
                    continue
                mov_m = (
                    open_m
                    & (dy_i >= 2.2 * dt_s)
                    & (dy_i <= MAX_SPEED_MPS * dt_s)
                    & (np.abs(dx_i) <= np.maximum(1.2, 0.85 * dy_i))
                    & (disp_i >= 0.65 / max(flow_scale, 0.5))
                )
                n_mov = int(mov_m.sum())
                open_med_v = float(np.median(dy_i[open_m])) / max(dt_s, 1e-4)
                open_p75_v = float(np.percentile(dy_i[open_m], 75)) / max(dt_s, 1e-4)
                open_med_disp = float(np.median(disp_i[open_m]))
                left_open = open_m & (a_fin_i[:, 0] < 0.38 * frame_w)
                right_open = open_m & (a_fin_i[:, 0] > 0.62 * frame_w)
                if open_med_v < 0.8 and open_p75_v < 1.4 and open_med_disp < 0.45 and n_mov < 4:
                    samples[s_idx] = (f0, f1, (0.0, np.zeros(2, dtype=float)))
                    continue
                if int(left_open.sum()) >= 3 and int(right_open.sum()) >= 3:
                    lat_div = float(np.median(dx_i[left_open]) - np.median(dx_i[right_open])) / max(dt_s, 1e-4)
                    if open_med_v < 1.0 and open_p75_v < 1.8 and lat_div < 0.15 and n_mov < 5:
                        samples[s_idx] = (f0, f1, (0.0, np.zeros(2, dtype=float)))
                        continue
                use_m = mov_m if n_mov >= 6 else open_m
                near_m = use_m & (np.hypot(ga_i[:, 0], ga_i[:, 1]) <= 40.0) & (np.hypot(gb_i[:, 0], gb_i[:, 1]) <= 40.0)
                if int(near_m.sum()) >= 10:
                    use_m = near_m
                if int(use_m.sum()) >= 8 and _check_planar_consistency(ga_i[use_m], gb_i[use_m]):
                    est_clean = _rigid_2d(ga_i[use_m], gb_i[use_m])
                    if est_clean is not None:
                        ang_c, t_c = est_clean
                        sp_c = float(np.hypot(*t_c)) / max(dt_s, 1e-4)
                        crab_c = sp_c > 2.5 and abs(t_c[0]) > max(0.50 * abs(t_c[1]), 2.5 * dt_s)
                        if sp_c <= MAX_SPEED_MPS and abs(ang_c) / max(dt_s, 1e-4) <= 0.72 and not crab_c:
                            samples[s_idx] = (f0, f1, est_clean)
    if samples:
        valid_cnt = sum(e is not None for *_, e in samples)
        ego_motion_conf = float(np.clip(valid_cnt / max(len(samples), 1), 0.0, 1.0))
    if rolls:
        r_vals = np.array(list(rolls.values()), dtype=float)
        r_std = float(np.std(r_vals)) if len(r_vals) > 1 else 0.0
        camera_stability = float(np.clip(np.exp(-4.0 * r_std), 0.15, 1.0))
    t_eff, t_mode = _detect_frame_times(diffs, fps, f, pos_msec=pos_msec)
    is_vfr = t_mode == "vfr"
    fps_eff = float((f - 1) / max(t_eff[-1] - t_eff[0], 1e-6)) if (is_vfr and t_eff is not None and len(t_eff) >= 2) else float(fps)
    return {
        "step": step,
        "samples": samples,
        "imi": dict(imi),
        "rolls": rolls,
        "n_frames": f,
        "t_eff": t_eff,
        "vfr": is_vfr,
        "repeated_frames": t_mode == "repeated",
        "fps_eff": fps_eff,
        "ego_motion_confidence": round(ego_motion_conf, 3),
        "camera_stability": round(camera_stability, 3),
    }
