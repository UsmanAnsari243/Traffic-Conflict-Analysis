"""Turns per-frame tracks into ground-plane trajectories (speed, heading, acceleration).

Moving cameras (dashcams) are handled with ground-plane visual odometry: road-surface features are
tracked with optical flow, projected through the homography, and a rigid 2D transform per sampling
interval gives the host vehicle's own motion. Every detection is then mapped into ONE fixed world
frame, so differentiating positions gives true ground speeds (a parked car reads ~0 km/h instead of
-v_camera) and the host vehicle is represented as track 0 with its estimated speed. If odometry is
not possible, vehicles that are visibly static against their local background (Independent Motion
Index) are used as the reference; failing that, everything stays in the camera frame (relative
speeds, which still give correct TTC) and a warning is reported.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from ..utils.io import TRAJ_COLUMNS
from .calibration import pixels_to_metres

EGO_TRACK_ID = 0
HORIZON_FRAC = 0.40        # top calibrated row of default_homography: above it, metres are extrapolated
LEGACY_CLAMP_FRAC = 0.35   # used only when frame size is unknown (calibrated CLI path)
MAX_SPEED_MPS = 45.0       # 162 km/h: anything faster is a projection artefact
IMI_THRESH_PX = 0.8        # px/frame (never lower; scaled up for frames wider than 1280 px)
PARKED_MAX_MPS = 2.0       # an IMI-static vehicle must also be slow on the ground to be locked to 0 ...
IMI_STRONG_PX = 0.3        # ... unless it is clearly glued to its background (then ground speed is just odometry noise)
MIN_PARKED_S = 0.6
MOVING_CAMERA_MPS = 1.0    # median host speed above this -> moving camera
ODOMETRY_HZ = 10.0
MIN_TRACK_S = 0.5          # shorter tracks are detector flicker
MIN_COVERAGE = 0.5         # ... or tracks detected on fewer than half the frames of their span
ROAD_ROI = (0.50, 0.87, 0.05, 0.95)   # rows/cols (fractions) used for road-surface odometry


# --------------------------------------------------------------------------- letterbox
def detect_active_area(video_path: str, n_samples: int = 12, dark: int = 18,
                       min_trim_frac: float = 0.03) -> tuple[int, int, int, int] | None:
    """Picture area (x0, y0, x1, y1) inside black letterbox / pillarbox bars, or None if there are none.

    Clips re-shared through messaging apps are often padded with black bars. Every frame-fraction rule
    (default homography, horizon, road ROI, host-vehicle box) must apply to the picture, not the padding:
    otherwise a box bottom clipped by the bar reads as a ground contact point and distances are wrong.
    """
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    acc = None
    for i in np.linspace(0, max(n - 1, 0), n_samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, im = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        acc = g if acc is None else np.maximum(acc, g)   # a pixel is picture if it is ever bright
    cap.release()
    if acc is None:
        return None
    h, w = acc.shape
    rows = np.flatnonzero(np.percentile(acc, 90, axis=1) > dark)
    cols = np.flatnonzero(np.percentile(acc, 90, axis=0) > dark)
    if not len(rows) or not len(cols):
        return None
    x0, x1, y0, y1 = int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1
    if (x1 - x0) < 0.5 * w or (y1 - y0) < 0.5 * h:          # a dark scene, not bars
        return None
    if x0 + (w - x1) < min_trim_frac * w and y0 + (h - y1) < min_trim_frac * h:
        return None
    return x0, y0, x1, y1


# --------------------------------------------------------------------------- metric scale
VEHICLE_WIDTH_M = {"car": 1.8, "truck": 2.5, "bus": 2.55, "motorcycle": 0.8}
SCALE_LIMITS = (0.1, 2.5)


def estimate_metric_scale(tracks: pd.DataFrame, H: np.ndarray, w: int, h: int) -> float | None:
    """Correction factor for an uncalibrated homography, from the known widths of the vehicles in view.

    The generic road perspective assumes one camera height and lens; a helmet camera or a phone sees the
    road much closer, so every distance and speed would be several times too large. A car is ~1.8 m wide:
    comparing that with the width its box spans on the assumed ground plane gives the true scale.
    Uses each track's median (one odd frame or a side-on view cannot dominate) and the median over tracks.
    Returns None when there are too few usable vehicles.
    """
    if tracks.empty or "cls" not in tracks:
        return None
    t = tracks[tracks.cls.isin(VEHICLE_WIDTH_M)]
    t = t[(t.x1 > 2) & (t.x2 < w - 2) & (t.y2 < h - 2) & (t.y2 > (HORIZON_FRAC + 0.05) * h)
          & (t.x2 - t.x1 > max(12.0, 0.02 * w))]
    if len(t) < 5:
        return None
    a = pixels_to_metres(H, t[["x1", "y2"]].to_numpy(dtype=float))
    b = pixels_to_metres(H, t[["x2", "y2"]].to_numpy(dtype=float))
    span = np.hypot(*(a - b).T)
    s = t.cls.map(VEHICLE_WIDTH_M).to_numpy() / np.where(span > 1e-6, span, np.nan)
    per_track = pd.Series(s, index=t.index).groupby(t.track_id).median().dropna()
    if per_track.empty:
        return None
    return float(np.clip(per_track.median(), *SCALE_LIMITS))


# --------------------------------------------------------------------------- ego (host) boxes
def is_ego_box(x1, y1, x2, y2, frame_w: int, frame_h: int) -> bool:
    """Host-vehicle hood / windshield / handlebars: a huge box glued to the bottom of the frame."""
    w_box, h_box = x2 - x1, y2 - y1
    area_frac = (w_box * h_box) / float(frame_w * frame_h)
    return bool((y2 >= 0.88 * frame_h and w_box >= 0.30 * frame_w) or area_frac > 0.45)


def filter_ego_tracks(tracks: pd.DataFrame, frame_w: int, frame_h: int) -> tuple[pd.DataFrame, set[int]]:
    """Remove phantom host-vehicle tracks. Uses the track's median box so one odd frame cannot flip it.

    The host's hood / handlebars are fixed to the camera, so their box bottom barely moves. A real vehicle
    that comes close enough to fill the bottom of the picture (a car pulling out right in front) moves
    across the image and is kept: it is exactly the one the conflict is with.
    """
    if tracks.empty:
        return tracks, set()
    g = tracks.groupby("track_id")
    med = g[["x1", "y1", "x2", "y2"]].median()
    y2_std = g["y2"].std().fillna(0.0)
    n = g.size()
    glued = (n < 5) | (y2_std < 0.06 * frame_h)
    ego_tids = {int(tid) for tid, r in med.iterrows()
                if glued[tid] and is_ego_box(r.x1, r.y1, r.x2, r.y2, frame_w, frame_h)}
    clean = tracks[~tracks.track_id.isin(ego_tids)].copy()
    return clean, ego_tids


# --------------------------------------------------------------------------- video motion scan
def _rigid_2d(src: np.ndarray, dst: np.ndarray, thresh: float = 0.4):
    """Rigid (rotation + translation, no scale) fit dst ~= R src + t with RANSAC. Returns (angle, t) or None."""
    import cv2
    if len(src) < 8:
        return None
    M, inl = cv2.estimateAffinePartial2D(src.astype(np.float32), dst.astype(np.float32), method=cv2.RANSAC,
                                         ransacReprojThreshold=thresh, maxIters=500)
    if M is None or inl is None or int(inl.sum()) < 6:
        return None
    a = float(np.arctan2(M[1, 0], M[0, 0]))
    c, s = np.cos(a), np.sin(a)
    m = inl.ravel() == 1
    t = np.median(dst[m] - src[m] @ np.array([[c, -s], [s, c]]).T, axis=0)
    return a, t


def scan_video_motion(video_path: str, tracks: pd.DataFrame, H: np.ndarray | None, fps: float,
                      frame_w: int, frame_h: int, ego_tids=(), sample_hz: float = ODOMETRY_HZ,
                      active_area: tuple[int, int, int, int] | None = None) -> dict | None:
    """One sequential pass over the video.

    Returns {"step", "samples": [(f0, f1, (angle, t) | None)], "imi": {track_id: [(f0, f1, dx, dy)]}}.
    samples are the road-surface rigid motions (camera frame f0 -> f1, metres); all None when H is None.
    imi holds each vehicle's displacement relative to its local background (pixels, f0 -> f1): the raw
    material of the Independent Motion Index.
    """
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    step = max(1, int(round(fps / sample_hz)))
    by_frame = {int(f): g for f, g in tracks.groupby("frame")} if len(tracks) else {}
    scale = frame_w / 1280.0
    r0, r1, c0, c1 = ROAD_ROI
    road = np.zeros((frame_h, frame_w), np.uint8)
    road[int(r0 * frame_h):int(r1 * frame_h), int(c0 * frame_w):int(c1 * frame_w)] = 1
    samples, imi = [], defaultdict(list)
    prev, f = None, 0
    diffs, prev_small = [], None                       # frame-to-frame change, for duplicate-frame detection
    while cap.grab():
        ok, im = cap.retrieve()
        if ok:
            if active_area is not None:                # tracks are in picture coordinates (bars removed)
                ax0, ay0, ax1, ay1 = active_area
                im = im[ay0:ay1, ax0:ax1]
            small = cv2.cvtColor(cv2.resize(im, (max(1, frame_w // 4), max(1, frame_h // 4))), cv2.COLOR_BGR2GRAY)
            if prev_small is not None:
                diffs.append(float(np.abs(small.astype(np.int16) - prev_small).mean()))
            prev_small = small.astype(np.int16)
        elif prev_small is not None:
            diffs.append(np.nan)
        if f % step == 0:
            if ok:
                if im.shape[1] != frame_w or im.shape[0] != frame_h:
                    im = cv2.resize(im, (frame_w, frame_h))
                gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                if prev is not None:
                    f0, g0 = prev
                    boxes0, boxes1 = by_frame.get(f0), by_frame.get(f)
                    mask = np.full((frame_h, frame_w), 255, np.uint8)
                    if boxes0 is not None:
                        for r in boxes0.itertuples():
                            mask[max(0, int(r.y1) - 4):int(r.y2) + 4, max(0, int(r.x1) - 4):int(r.x2) + 4] = 0
                    pts = cv2.goodFeaturesToTrack(g0, maxCorners=1200, qualityLevel=0.005, minDistance=6, mask=mask)
                    est = None
                    if pts is not None and len(pts) >= 8:
                        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, gray, pts, None, winSize=(21, 21), maxLevel=3)
                        good = st.ravel() == 1
                        a, b = pts.reshape(-1, 2)[good], p1.reshape(-1, 2)[good]
                        dt = (f - f0) / fps
                        # host motion from road-surface points
                        if H is not None and len(a):
                            ui = a[:, 0].astype(int).clip(0, frame_w - 1)
                            vi = a[:, 1].astype(int).clip(0, frame_h - 1)
                            on_road = road[vi, ui] == 1
                            if on_road.sum() >= 8:
                                ga, gb = pixels_to_metres(H, a[on_road]), pixels_to_metres(H, b[on_road])
                                fin = np.isfinite(ga).all(1) & np.isfinite(gb).all(1)
                                est = _rigid_2d(ga[fin], gb[fin])
                                if est is not None and np.hypot(*est[1]) / dt > MAX_SPEED_MPS:
                                    est = None
                        # each vehicle against its local background
                        if boxes0 is not None and boxes1 is not None and len(a):
                            cur = {int(r.track_id): r for r in boxes1.itertuples()}
                            for r in boxes0.itertuples():
                                tid = int(r.track_id)
                                if tid in ego_tids or tid not in cur:
                                    continue
                                pad = max(30 * scale, 0.6 * max(r.x2 - r.x1, r.y2 - r.y1))
                                ring = ((a[:, 0] > r.x1 - pad) & (a[:, 0] < r.x2 + pad) &
                                        (a[:, 1] > r.y1 - pad) & (a[:, 1] < r.y2 + pad))
                                if ring.sum() < 5:
                                    continue
                                M, _ = cv2.estimateAffinePartial2D(a[ring], b[ring], method=cv2.RANSAC,
                                                                   ransacReprojThreshold=1.5)
                                if M is None:
                                    continue
                                expected = M @ np.array([(r.x1 + r.x2) / 2, r.y2, 1.0])
                                r2 = cur[tid]
                                actual = np.array([(r2.x1 + r2.x2) / 2, r2.y2])
                                dx, dy = actual - expected
                                imi[tid].append((f0, f, float(dx), float(dy)))
                    samples.append((f0, f, est))
                prev = (f, gray)
        f += 1
    cap.release()
    return {"step": step, "samples": samples, "imi": dict(imi), "n_frames": f,
            "t_eff": frame_times(diffs, fps, f)}


def frame_times(diffs, fps: float, n_frames: int) -> np.ndarray | None:
    """Capture time of every frame, or None when the clip has no repeated frames.

    Frame-rate conversion (e.g. 25 -> 30 fps when a clip is re-shared) repeats every 6th frame. Motion then
    arrives in lumps (nothing on the repeat, catch-up after), which reads as speed jumping up and down by
    ~20% even for a car at constant speed. Repeats are frames identical to the previous one.
    """
    d = np.asarray(diffs, dtype=float)
    if len(d) < 10 or not np.isfinite(d).any():
        return None
    med = float(np.nanmedian(d))
    dup = np.nan_to_num(d, nan=med) < min(0.5, 0.03 * med)
    frac = float(dup.mean())
    if med < 0.3 or frac < 0.03 or frac > 0.5:     # static scene, or no / implausible repeat pattern
        return None
    step = np.where(dup, 0.0, 1.0)
    t = np.r_[0.0, np.cumsum(step)] * (len(d) / max(step.sum(), 1.0)) / fps   # same total duration
    if len(t) < n_frames:
        t = np.r_[t, t[-1] + np.arange(1, n_frames - len(t) + 1) / fps]
    return t[:n_frames]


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


def classify_stationary_tracks(video_path: str, tracks: pd.DataFrame, fps: float) -> set[int]:
    """Track ids whose median Independent Motion Index is below the threshold (parked for most of the clip)."""
    if tracks.empty or not video_path:
        return set()
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return set()
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    cap.release()
    scan = scan_video_motion(video_path, tracks, None, fps, w, h)
    if not scan:
        return set()
    thr = _imi_threshold(w)
    out = set()
    for tid, vals in scan["imi"].items():
        series = _imi_series(vals)
        if len(series) and float(np.median(series["imi"])) < thr:
            out.add(tid)
    return out


# --------------------------------------------------------------------------- poses
def _chain_poses(samples, fps: float, n_frames: int, t_eff: np.ndarray | None = None) -> tuple[pd.DataFrame, float]:
    """Accumulate per-interval road motions into camera->world poses (world = camera at first sample).

    Returns (poses indexed by every frame with columns a, tx, ty; fraction of failed intervals).
    """
    if not samples:
        return pd.DataFrame(), 1.0
    fail_frac = sum(e is None for *_, e in samples) / len(samples)   # measurement failures only
    samples = _reject_outlier_motions(samples, fps)                  # outliers are replaced, not 'failed'
    P = np.eye(3)
    rows = [(samples[0][0], 0.0, 0.0, 0.0)]
    last = None
    for _, f1, est in samples:
        if est is None:
            est = last if last is not None else (0.0, np.zeros(2))
        else:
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
    full = range(0, max(n_frames, int(poses.index.max()) + 1))
    poses = poses.reindex(full).interpolate(limit_area="inside").ffill().bfill()
    return poses, fail_frac


def _reject_outlier_motions(samples, fps: float):
    """Drop interval motions whose speed is far from the local median (compression artefacts, vibration,
    a passing truck filling the road ROI). Dropped intervals reuse the previous good motion when chained."""
    sp = np.array([np.hypot(*e[1]) * fps / max(f1 - f0, 1) if e is not None else np.nan for f0, f1, e in samples])
    if np.isfinite(sp).sum() < 5:
        return samples
    med = pd.Series(sp).rolling(9, center=True, min_periods=3).median().to_numpy()
    bad = np.isfinite(sp) & np.isfinite(med) & (np.abs(sp - med) > np.maximum(3.0, 0.4 * med))
    return [(f0, f1, None if b else e) for (f0, f1, e), b in zip(samples, bad)]


def _to_world(x: np.ndarray, y: np.ndarray, frames: np.ndarray, poses: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    p = poses.reindex(frames).ffill().bfill()
    c, s = np.cos(p.a.to_numpy()), np.sin(p.a.to_numpy())
    return c * x - s * y + p.tx.to_numpy(), s * x + c * y + p.ty.to_numpy()


# --------------------------------------------------------------------------- per-track derivation
def _smooth_derive(track: pd.DataFrame, fps: float) -> pd.DataFrame:
    n = len(track)
    win = min(int(fps * 0.5) | 1, n if n % 2 else n - 1)   # ~0.5 s odd window
    dt = 1.0 / fps
    tr = track.copy()
    if win < 3:
        tr["vx"] = np.gradient(track["x"].to_numpy(dtype=float), dt) if n > 1 else 0.0
        tr["vy"] = np.gradient(track["y"].to_numpy(dtype=float), dt) if n > 1 else 0.0
    else:
        tr["x"] = savgol_filter(track["x"], win, 2)
        tr["y"] = savgol_filter(track["y"], win, 2)
        tr["vx"] = savgol_filter(track["x"], win, 2, deriv=1, delta=dt)
        tr["vy"] = savgol_filter(track["y"], win, 2, deriv=1, delta=dt)
    tr["speed"] = np.hypot(tr["vx"], tr["vy"])
    # physical plausibility: a 1-2 px jitter far away must not become a 200 km/h car
    over = tr["speed"] > MAX_SPEED_MPS
    if over.any():
        k = MAX_SPEED_MPS / tr.loc[over, "speed"]
        tr.loc[over, "vx"] *= k
        tr.loc[over, "vy"] *= k
        tr.loc[over, "speed"] = MAX_SPEED_MPS
    tr["accel"] = savgol_filter(tr["speed"], win, 2, deriv=1, delta=dt) if win >= 3 else 0.0
    heading = np.arctan2(tr["vy"], tr["vx"])
    tr["heading"] = pd.Series(np.where(tr["speed"] > 0.5, heading, np.nan),
                              index=tr.index).ffill().bfill().fillna(np.pi / 2)
    return tr


def _unclip_contact_points(tracks: pd.DataFrame, w: int, h: int, margin: float = 2.0) -> pd.DataFrame:
    """Fix the ground contact point of boxes cut off by the picture edge.

    A car leaving the view (or the camera turning away from it) gets a box that shrinks against the
    edge, so its bottom-centre slides even though the car is standing still: that is read as speed.
    The hidden side is rebuilt from the box size the same track had when it was last fully visible.
    """
    if tracks.empty:
        return tracks
    t = tracks.sort_values(["track_id", "frame"]).copy()
    left, right = t.x1 <= margin, t.x2 >= w - margin
    bottom = t.y2 >= h - margin
    clipped_x, ok_x = left ^ right, ~(left | right)
    bw = (t.x2 - t.x1).where(ok_x)
    bh = (t.y2 - t.y1).where(~bottom)
    g = t.track_id
    ref_w = bw.groupby(g).transform(lambda s: s.ffill().bfill())
    ref_h = bh.groupby(g).transform(lambda s: s.ffill().bfill())
    fix_l = left & ~right & ref_w.notna()
    fix_r = right & ~left & ref_w.notna()
    t.loc[fix_l, "u"] = t.x2[fix_l] - np.maximum(ref_w[fix_l], (t.x2 - t.x1)[fix_l]) / 2
    t.loc[fix_r, "u"] = t.x1[fix_r] + np.maximum(ref_w[fix_r], (t.x2 - t.x1)[fix_r]) / 2
    fix_b = bottom & ref_h.notna()
    t.loc[fix_b, "v"] = np.maximum(t.y1[fix_b] + ref_h[fix_b], t.v[fix_b])
    t["clipped"] = clipped_x | bottom
    return t


def _prepare_track(tr: pd.DataFrame, H: np.ndarray, fps: float, t_eff: np.ndarray | None = None) -> pd.DataFrame:
    """Fill detector dropouts (<= 1 s), suppress box jitter in pixel space, then project to metres."""
    tr = tr.drop_duplicates("frame").set_index("frame")
    tr = tr.reindex(range(int(tr.index.min()), int(tr.index.max()) + 1))
    tr[["u", "v"]] = tr[["u", "v"]].interpolate(limit=int(fps), limit_area="inside")
    tr = tr.ffill().rename_axis("frame").reset_index().dropna(subset=["u", "v"])
    for c in ("u", "v"):
        tr[c] = _retime(tr["frame"].to_numpy(), tr[c].to_numpy(), t_eff, fps)
    if len(tr) >= 5:   # a 5-frame running median kills single-frame box jumps before they are amplified
        tr["u"] = tr["u"].rolling(5, center=True, min_periods=1).median()
        tr["v"] = tr["v"].rolling(5, center=True, min_periods=1).median()
    xy = pixels_to_metres(H, tr[["u", "v"]].to_numpy())
    tr["x"], tr["y"] = xy[:, 0], xy[:, 1]
    return tr


def _imi_threshold(frame_w: int) -> float:
    return IMI_THRESH_PX * max(1.0, frame_w / 1280.0)


def _imi_series(vals, window: int = 5) -> pd.DataFrame:
    """Independent Motion Index (px/frame) at each sample, from displacement summed over ~0.5 s.

    Summing the residual VECTORS lets real motion accumulate while box jitter cancels out, so a parked
    car with 1-2 px of detector jitter is not mistaken for a slowly moving one.
    """
    if not vals:
        return pd.DataFrame(columns=["frame", "imi"])
    s = pd.DataFrame(vals, columns=["f0", "f1", "dx", "dy"]).sort_values("f0").reset_index(drop=True)
    s["n"] = s.f1 - s.f0
    r = s[["dx", "dy", "n"]].rolling(window, center=True, min_periods=1).sum()
    return pd.DataFrame({"frame": (s.f0 + s.f1) / 2, "imi": np.hypot(r.dx, r.dy) / r.n.clip(lower=1)})


def _imi_per_frame(frames: np.ndarray, vals, step: int) -> np.ndarray:
    """IMI (px/frame) for every frame of a track, from the sparse samples (NaN where unknown)."""
    if not vals:
        return np.full(len(frames), np.nan)
    s = _imi_series(vals)
    q = pd.DataFrame({"frame": frames.astype(float)})
    m = pd.merge_asof(q, s, on="frame", direction="nearest")
    # frames far from any sample (track ends, horizon) inherit the nearest known state: a parked car stays
    # parked through a measurement gap
    return m["imi"].to_numpy()


def _debounce_static(static: np.ndarray, fps: float, max_gap_s: float = 0.7, max_edge_s: float = 1.0) -> np.ndarray:
    """Fill short 'moving' blips in a parked state.

    - a moving run shorter than max_gap_s BETWEEN two static runs is a detector/occlusion glitch
    - a moving run shorter than max_edge_s at the START or END of a track is a box being clipped as the car
      enters/leaves the view (or crosses the horizon), not a car driving off
    A real pull-out keeps moving for longer than that, so it is never swallowed.
    """
    s = static.copy()
    n = len(s)
    edges = np.flatnonzero(np.r_[True, s[1:] != s[:-1], True])
    for a, b in zip(edges[:-1], edges[1:]):
        if s[a]:
            continue
        length = b - a
        before = a > 0 and bool(s[a - 1])
        after = b < n and bool(s[b])
        inner_glitch = before and after and length < max_gap_s * fps
        edge_glitch = ((a == 0 and after) or (b == n and before)) and length < max_edge_s * fps
        if inner_glitch or edge_glitch:
            s[a:b] = True
    return s


def _lock_parked(derived: pd.DataFrame, static: np.ndarray, fps: float) -> tuple[pd.DataFrame, bool]:
    """Zero velocity and freeze position over every static run lasting >= MIN_PARKED_S.

    Per run, not per track: a car that is parked and then pulls out keeps its real motion afterwards.
    """
    if not static.any():
        return derived, False
    static = _debounce_static(static, fps)
    run_id = np.cumsum(np.r_[True, static[1:] != static[:-1]])
    locked = False
    for rid in np.unique(run_id[static]):
        idx = np.flatnonzero(run_id == rid)
        if len(idx) < MIN_PARKED_S * fps:
            continue
        rows = derived.index[idx]
        derived.loc[rows, ["vx", "vy", "speed", "accel"]] = 0.0
        derived.loc[rows, "x"] = float(derived.loc[rows, "x"].median())
        derived.loc[rows, "y"] = float(derived.loc[rows, "y"].median())
        locked = True
    return derived, locked


def tracks_to_trajectories(tracks: pd.DataFrame, H: np.ndarray, fps: float,
                           out_hz: float = 10.0, min_seconds: float = MIN_TRACK_S,
                           video_path: str | None = None,
                           frame_dims: tuple[int, int] | None = None,
                           horizon_frac: float | None = None,
                           info: dict | None = None,
                           active_area: tuple[int, int, int, int] | None = None,
                           auto_scale: bool = False) -> pd.DataFrame:
    """Tracks (pixels) -> 10 Hz ground-plane trajectories (metres, m/s).

    video_path + frame_dims enable the dashcam handling (host filter, odometry, parked detection).
    active_area (x0, y0, x1, y1): the picture inside black bars (see detect_active_area). H must then map
    picture coordinates (origin at x0, y0); the returned u, v stay in full-frame pixels.
    auto_scale: H is a generic guess (no calibration), so rescale it from the vehicles' known widths.
    info (optional dict) is filled with what was found: camera type, ego-motion method, host speed, warnings.
    """
    info = info if info is not None else {}
    info.update({"camera": "static", "ego_motion": "none", "ego_speed_kmh": None,
                 "parked_tracks": [], "warnings": []})
    if tracks.empty:
        return pd.DataFrame(columns=TRAJ_COLUMNS)

    tracks = tracks.sort_values(["track_id", "frame"]).copy()
    w, h = frame_dims if frame_dims else (1280, 720)
    off_x = off_y = 0
    if active_area is not None:
        off_x, off_y = active_area[0], active_area[1]
        w, h = active_area[2] - off_x, active_area[3] - off_y
        tracks[["x1", "x2"]] = (tracks[["x1", "x2"]] - off_x).clip(0, w)
        tracks[["y1", "y2"]] = (tracks[["y1", "y2"]] - off_y).clip(0, h)
        info["active_area"] = list(active_area)
    have_video = bool(video_path) and Path(video_path).exists()
    raw_tracks = tracks

    ego_tids: set[int] = set()
    if have_video:
        tracks, ego_tids = filter_ego_tracks(tracks, w, h)
    tracks = tracks[tracks.track_id != EGO_TRACK_ID]   # id 0 is reserved for the synthetic host vehicle

    if auto_scale:
        s = estimate_metric_scale(tracks, H, w, h)
        if s is not None:
            H = np.diag([s, s, 1.0]) @ H
            info["metric_scale"] = round(s, 3)

    # Ground contact point = bottom-centre of the box. Near the horizon a pixel is worth many metres,
    # so detections above the calibrated region are dropped (they are > 40 m away anyway).
    if horizon_frac is None and frame_dims:
        horizon_frac = HORIZON_FRAC
    if horizon_frac is not None:
        tracks = tracks[tracks.y2 >= horizon_frac * h].copy()
        clamp = horizon_frac * h
    else:
        clamp = LEGACY_CLAMP_FRAC * h
    tracks["u"] = (tracks["x1"] + tracks["x2"]) / 2
    tracks["v"] = tracks["y2"].clip(lower=clamp)
    if frame_dims:
        tracks = _unclip_contact_points(tracks, w, h)

    scan = None
    if have_video:
        try:
            scan = scan_video_motion(video_path, raw_tracks, H, fps, w, h, ego_tids, active_area=active_area)
        except Exception as exc:   # odometry is an enhancement: never lose the analysis over it
            info["warnings"].append(f"Video motion scan failed ({exc}); speeds are camera-relative.")
    t_eff = scan.get("t_eff") if scan else None
    if t_eff is not None:
        info["repeated_frames"] = True

    prepared = {}
    for tid, tr in tracks.groupby("track_id"):
        # Drop flicker tracks, judged by time span + detection coverage (not raw count): a fast oncoming car
        # may be visible for only ~1 s with detector gaps, and it is exactly the one that matters.
        span_s = (tr.frame.max() - tr.frame.min() + 1) / fps
        if span_s < min_seconds or len(tr) < MIN_COVERAGE * span_s * fps:
            continue
        prepared[int(tid)] = _prepare_track(tr, H, fps, t_eff)

    step = scan["step"] if scan else 1
    imi_thr = _imi_threshold(w)
    imi_values = {tid: _imi_per_frame(tr.frame.to_numpy(), scan["imi"].get(tid, []), step)
                  for tid, tr in prepared.items()} if scan else {}
    imi_static = {tid: v < imi_thr for tid, v in imi_values.items()}

    # ---- ego motion: visual odometry -> parked-vehicle reference -> camera frame
    poses = None
    if scan and scan["samples"]:
        p, fail_frac = _chain_poses(scan["samples"], fps, scan["n_frames"], t_eff)
        if len(p) and fail_frac <= 0.3:
            sp = np.hypot(p.tx.diff(), p.ty.diff()) * fps
            if float(np.nanmedian(sp)) > MOVING_CAMERA_MPS:
                poses, info["camera"], info["ego_motion"] = p, "moving", "visual_odometry"
            else:
                info["ego_motion"] = "static_camera"
        elif len(p):
            info["warnings"].append(f"Camera motion could not be measured on {fail_frac:.0%} of the clip "
                                    "(too little road texture); a fixed camera was assumed unless parked "
                                    "vehicles or a visible hood show otherwise.")

    if poses is None and info["ego_motion"] != "static_camera" and scan:
        # Reference: vehicles that do not move against their own background are parked, so their
        # camera-frame velocity is -v_host.
        vel = []
        for tid, tr in prepared.items():
            st = imi_static.get(tid)
            if st is not None and np.nanmean(st) > 0.7:
                d = _smooth_derive(tr, fps)
                vel.append([d.vx.median(), d.vy.median()])
        if vel:
            v_host = -np.median(np.array(vel), axis=0)
            if np.hypot(*v_host) > MOVING_CAMERA_MPS:
                frames = np.arange(scan["n_frames"])
                poses = pd.DataFrame({"a": 0.0, "tx": v_host[0] * frames / fps, "ty": v_host[1] * frames / fps},
                                     index=frames)
                info["camera"], info["ego_motion"] = "moving", "parked_reference"
        if poses is None and ego_tids:
            info["camera"] = "moving"
            info["warnings"].append("Host-vehicle motion could not be estimated; speeds are relative to the "
                                    "host vehicle (TTC and distances are still valid).")

    # ---- host vehicle as an explicit participant (track 0)
    if (info["camera"] == "moving" or ego_tids) and prepared:
        f_min = min(int(tr.frame.min()) for tr in prepared.values())
        f_max = max(int(tr.frame.max()) for tr in prepared.values())
        frames = np.arange(f_min, f_max + 1)
        ex, ey = pixels_to_metres(H, [[w / 2, h]])[0]
        prepared[EGO_TRACK_ID] = pd.DataFrame({
            "frame": frames, "scene_id": str(tracks.scene_id.iloc[0]), "track_id": EGO_TRACK_ID,
            "cls": "ego_vehicle", "u": w / 2, "v": float(h), "x": ex, "y": ey})

    out = []
    for tid, tr in prepared.items():
        tr = tr.copy()
        if poses is not None:
            tr["x"], tr["y"] = _to_world(tr.x.to_numpy(), tr.y.to_numpy(), tr.frame.to_numpy(), poses)
        derived = _smooth_derive(tr, fps).reset_index(drop=True)
        st = imi_static.get(tid)
        if st is not None and tid != EGO_TRACK_ID:
            static = np.nan_to_num(st.astype(float), nan=0.0).astype(bool)
            if poses is not None or info["ego_motion"] == "static_camera":
                strong = np.nan_to_num(imi_values[tid], nan=np.inf) < IMI_STRONG_PX
                static = (static & (derived["speed"].to_numpy() < PARKED_MAX_MPS)) | strong
            elif info["camera"] == "moving":
                static[:] = False   # camera-frame speeds: zeroing a parked car would break its TTC
            derived, locked = _lock_parked(derived, static, fps)
            if locked:
                info["parked_tracks"].append(tid)
        out.append(derived)

    if not out:
        return pd.DataFrame(columns=TRAJ_COLUMNS)

    traj = pd.concat(out, ignore_index=True)
    rs = max(1, round(fps / out_hz))
    traj = traj[traj.frame % rs == 0].copy()   # resample to ~10 Hz
    traj["t"] = traj["frame"] / fps
    traj["source"] = "video"
    traj["track_id"] = traj["track_id"].astype(int)
    traj["u"] = traj["u"] + off_x
    traj["v"] = traj["v"] + off_y
    if EGO_TRACK_ID in prepared:
        info["ego_speed_kmh"] = round(float(traj.loc[traj.track_id == EGO_TRACK_ID, "speed"].median()) * 3.6, 1)
    return traj[TRAJ_COLUMNS].reset_index(drop=True)
