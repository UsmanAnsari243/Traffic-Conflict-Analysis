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
from .calibration import (
    derotate_points,
    estimate_ego_hood_mask,
    estimate_frame_roll,
    homography_horizon_y,
    pixels_to_metres,
)
from .uncertainty import (
    UNCERTAINTY_COLUMNS,
    apparent_size_depth_and_sigma,
    compute_measurement_validity,
    fuse_ground_and_size_depth,
    homography_jacobian_sigma,
    pinhole_ground_depth_and_sigma,
)

EGO_TRACK_ID = 0
HORIZON_FRAC = 0.36        # top calibrated row of default_homography: above it, metres are extrapolated
LEGACY_CLAMP_FRAC = 0.35   # used only when frame size is unknown (calibrated CLI path)
MAX_SPEED_MPS = 45.0       # 162 km/h: anything faster is a projection artefact
IMI_THRESH_PX = 0.8        # px/frame (never lower; scaled up for frames wider than 1280 px)
PARKED_MAX_MPS = 2.0       # an IMI-static vehicle must also be slow on the ground to be locked to 0 ...
IMI_STRONG_PX = 0.3        # ... unless it is clearly glued to its background (then ground speed is just odometry noise)
MIN_PARKED_S = 0.6
MAX_RANGE_M = 120.0        # beyond this distance from the camera a ground-plane pixel is too coarse to measure
MOVING_CAMERA_MPS = 1.0    # median host speed above this -> moving camera
ODOMETRY_HZ = 10.0
MIN_TRACK_S = 0.5          # shorter tracks are detector flicker
MIN_COVERAGE = 0.5         # ... or tracks detected on fewer than half the frames of their span
ROAD_ROI = (0.36, 0.90, 0.05, 0.95)   # rows/cols (fractions) used for road-surface odometry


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
VEHICLE_WIDTH_M = {"car": 1.8, "truck": 2.5, "bus": 2.55, "motorcycle": 0.8, "bicycle": 0.65, "person": 0.55}
SCALE_LIMITS = (0.30, 2.5)
_STRICT_AR_BOUNDS = {
    "car": (0.72, 1.35),
    "truck": (0.75, 1.65),
    "bus": (0.75, 1.65),
    "motorcycle": (1.05, 2.60),
    "bicycle": (1.05, 2.60),
    "person": (1.55, 4.00),
}
_FALLBACK_AR_BOUNDS = {
    "car": (0.50, 1.50),
    "truck": (0.55, 1.80),
    "bus": (0.55, 1.80),
    "motorcycle": (0.75, 2.80),
    "bicycle": (0.75, 2.80),
    "person": (1.55, 4.00),
}


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w)
    cutoff = 0.5 * cum[-1]
    return float(v[int(np.searchsorted(cum, cutoff, side="left"))])


def estimate_metric_scale(tracks: pd.DataFrame, H: np.ndarray, w: int, h: int) -> float | None:
    """Correction factor for an uncalibrated homography, from the known widths of the vehicles in view.

    The generic road perspective assumes one camera height and lens; a helmet camera or a phone sees the
    road much closer, so every distance and speed would be several times too large. A car is ~1.8 m wide:
    comparing that with the width its box spans on the assumed ground plane gives the true scale.
    Restricts reference boxes to near-frontal/rear aspect ratios and heading-aligned trajectories so
    3/4-view oblique cars (mixing width + length) do not shrink estimated distances/speeds.
    """
    if tracks.empty or "cls" not in tracks:
        return None
    v_h = homography_horizon_y(H, w)
    min_y2 = (HORIZON_FRAC + 0.05) * h
    if v_h is not None and 0.0 < v_h < 0.70 * h:
        min_y2 = max(min_y2, float(v_h) + 0.05 * h)
    t = tracks[tracks.cls.isin(VEHICLE_WIDTH_M)]
    t = t[(t.x1 > 4) & (t.x2 < w - 4) & (t.y2 < h - 4) & (t.y2 > min_y2)
          & (t.x2 - t.x1 > max(12.0, 0.02 * w))].copy()
    if len(t) < 3:
        return None
    t_mid = t[(t.x2 - t.x1) >= max(18.0, 0.025 * w)]
    if len(t_mid) >= 3:
        t = t_mid

    bw_px = (t.x2 - t.x1).clip(lower=1.0)
    bh_px = (t.y2 - t.y1).clip(lower=1.0)
    ar = bh_px / bw_px

    # Per-track motion direction: longitudinal trajectories (|du| <= 0.35*|dv|) confirm end-on viewing
    track_weights: dict[int, float] = {}
    is_oblique_move = pd.Series(False, index=t.index)
    is_side_move = pd.Series(False, index=t.index)
    if "track_id" in t.columns:
        has_frame = "frame" in t.columns
        for tid, grp in t.groupby("track_id"):
            if len(grp) >= 2:
                g = grp.sort_values("frame") if has_frame else grp
                uc = ((g.x1 + g.x2) * 0.5).to_numpy(dtype=float)
                vc = g.y2.to_numpy(dtype=float)
                du = abs(float(uc[-1] - uc[0]))
                dv = abs(float(vc[-1] - vc[0]))
                disp = float(np.hypot(du, dv))
                if disp >= 6.0:
                    ratio = du / max(dv, 1.0)
                    if ratio > 0.65:
                        is_oblique_move.loc[grp.index] = True
                    if ratio > 0.35:
                        is_side_move.loc[grp.index] = True
                    track_weights[int(tid)] = 1.0 if ratio <= 0.35 else 0.45
                else:
                    track_weights[int(tid)] = 1.0
            else:
                track_weights[int(tid)] = 1.0

    lo_s = t.cls.map(lambda c: _STRICT_AR_BOUNDS[c][0])
    hi_s = t.cls.map(lambda c: _STRICT_AR_BOUNDS[c][1])
    strict_mask = (ar >= lo_s) & (ar <= hi_s) & ~is_oblique_move
    strict_motor = t[strict_mask & (t.cls != "person")]
    if len(strict_motor) >= 3:
        t_sel = strict_motor
    elif int(strict_mask.sum()) >= 3:
        t_sel = t[strict_mask]
    else:
        # Fallback bounds allow slightly wider stationary/vertical-moving frontal boxes (e.g. synthetic clips),
        # while still excluding oblique sideways movers whose horizontal span mixes length + width.
        lo_f = t.cls.map(lambda c: _FALLBACK_AR_BOUNDS[c][0])
        hi_f = t.cls.map(lambda c: _FALLBACK_AR_BOUNDS[c][1])
        fb_mask = (ar >= lo_f) & (ar <= hi_f) & ~is_side_move
        fb_motor = t[fb_mask & (t.cls != "person")]
        if len(fb_motor) >= 3:
            t_sel = fb_motor
        elif int(fb_mask.sum()) >= 3:
            t_sel = t[fb_mask]
        else:
            return None

    a = pixels_to_metres(H, t_sel[["x1", "y2"]].to_numpy(dtype=float))
    b = pixels_to_metres(H, t_sel[["x2", "y2"]].to_numpy(dtype=float))
    span = np.hypot(*(a - b).T)
    s = t_sel.cls.map(VEHICLE_WIDTH_M).to_numpy() / np.where(span > 1e-6, span, np.nan)
    per_track = pd.Series(s, index=t_sel.index).groupby(t_sel.track_id).median().dropna()
    if per_track.empty:
        return None
    w_arr = np.array([track_weights.get(int(tid), 1.0) for tid in per_track.index], dtype=float)
    med_s = _weighted_median(per_track.to_numpy(dtype=float), w_arr)
    return float(np.clip(med_s, *SCALE_LIMITS))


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
    xc_std = (0.5 * (tracks["x1"] + tracks["x2"])).groupby(tracks["track_id"]).std().fillna(0.0)
    n = g.size()
    glued = (n < 5) | ((y2_std < 0.06 * frame_h) & (xc_std < 0.05 * frame_w))
    # Camera-mounted motorcycle fairings/handlebars sit right on the bottom border with <1.5% height jitter
    # even when slightly narrower (<0.30 W) than a car hood.
    bottom_fairing = (
        (n >= 5)
        & (y2_std < 0.015 * frame_h)
        & (med["y2"] >= 0.95 * frame_h)
        & ((med["x2"] - med["x1"]) >= 0.16 * frame_w)
    )
    ego_tids = {
        int(tid)
        for tid, r in med.iterrows()
        if bottom_fairing[tid] or (glued[tid] and is_ego_box(r.x1, r.y1, r.x2, r.y2, frame_w, frame_h))
    }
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


def _check_planar_consistency(ga: np.ndarray, gb: np.ndarray) -> bool:
    """Reject pitch-dive / perspective distortion bursts where apparent ground scale or yaw jumps unrealistically."""
    import cv2
    if len(ga) < 8:
        return False
    M, inl = cv2.estimateAffinePartial2D(
        ga.astype(np.float32), gb.astype(np.float32),
        method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=500,
    )
    if M is None or inl is None or int(inl.sum()) < 6:
        return False
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    rot = abs(float(np.arctan2(M[1, 0], M[0, 0])))
    if not (0.80 <= scale <= 1.25) or rot > 0.35:
        return False
    if len(ga) >= 25 and int(inl.sum()) < max(6, int(0.15 * len(ga))):
        return False
    return True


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
    import cv2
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
                gray[ry0:ry1, cx0:cx1], maxCorners=12, qualityLevel=0.0025,
                minDistance=max(3, min_dist), mask=sub_mask,
            )
            if tp is not None and len(tp):
                arr = tp.reshape(-1, 2) + np.array([cx0, ry0], dtype=np.float32)
                pts_list.append(arr)
    if not pts_list:
        return np.empty((0, 1, 2), dtype=np.float32)
    return np.vstack(pts_list).reshape(-1, 1, 2).astype(np.float32)


def scan_video_motion(video_path: str, tracks: pd.DataFrame, H: np.ndarray | None, fps: float,
                      frame_w: int, frame_h: int, ego_tids=(), sample_hz: float = ODOMETRY_HZ,
                      active_area: tuple[int, int, int, int] | None = None,
                      ego_tracks: pd.DataFrame | None = None) -> dict | None:
    """One sequential pass over the video.

    Returns {"step", "samples": [(f0, f1, (angle, t) | None)], "imi": {track_id: [(f0, f1, dx, dy)]},
    "rolls": {frame: roll_rad}, "n_frames", "t_eff", "vfr", "repeated_frames", "fps_eff"}.
    samples are the road-surface rigid motions (camera frame f0 -> f1, metres); all None when H is None.
    """
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    # Keep inter-sample optical-flow displacement within PyrLK capture radius (~40-67 ms step)
    eff_hz = max(float(sample_hz), min(25.0, 0.5 * float(fps))) if fps >= 24.0 else float(sample_hz)
    step = max(1, int(round(fps / eff_hz)))
    clean_tracks = tracks[~tracks.track_id.isin(ego_tids)] if (len(tracks) and ego_tids) else tracks
    by_frame = {int(f): g for f, g in clean_tracks.groupby("frame")} if len(clean_tracks) else {}
    # Run sparse/grid optical flow at <=640 px width for speedup on 1080p/4K videos, then scale points back
    flow_scale = min(1.0, 640.0 / max(frame_w, 1))
    fw = max(64, int(round(frame_w * flow_scale)))
    fh = max(64, int(round(frame_h * flow_scale)))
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
        if f % step == 0:
            if ok:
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
                        g0, maxCorners=700 if flow_scale < 1.0 else 900,
                        qualityLevel=0.005, minDistance=max(4, round(6 * flow_scale)), mask=mask,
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
                                g0, maxCorners=400, qualityLevel=0.0015,
                                minDistance=max(3, round(4 * flow_scale)), mask=road_mask,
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

                                # Un-tilt persistent banked camera horizon using a shared mid-roll angle only when both
                                # frames agree stably (never rotate a & b by different noisy Hough estimates).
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
                                # Guard points against horizon blowup after roll normalization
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
                                        # Record per-tile median apparent speed (10x10 grid) to discover wobbling cockpits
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
                prev = (f, gray, raw_ms if np.isfinite(raw_ms) and raw_ms >= 0.0 else np.nan, roll_f)
        f += 1
    cap.release()

    # Post-pass: when a persistent cockpit cluster (median speed < 2.8 m/s) coexists with bilateral
    # moving road tiles (>= 4.0 m/s on left + right road columns), re-solve samples from open road tiles only.
    ego_motion_conf = 0.85
    camera_stability = 0.88
    if raw_interval_pts and tile_speed_obs:
        tile_med = {rc: float(np.median(vals)) for rc, vals in tile_speed_obs.items() if len(vals) >= 3}
        fast_left = sum(1 for (rr, cc), v in tile_med.items() if v >= 4.0 and cc <= 3)
        fast_right = sum(1 for (rr, cc), v in tile_med.items() if v >= 4.0 and cc >= 6)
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
                # Stopping / shoulder pull-over detection: only trigger when open-road features are genuinely
                # near-static (< 0.8 m/s median, < 1.4 m/s 75th pct, < 0.45 px flow, and < 4 fast road points)
                if open_med_v < 0.8 and open_p75_v < 1.4 and open_med_disp < 0.45 and n_mov < 4:
                    samples[s_idx] = (f0, f1, (0.0, np.zeros(2, dtype=float)))
                    continue
                if int(left_open.sum()) >= 3 and int(right_open.sum()) >= 3:
                    # True forward translation produces outward perspective expansion (dx_w right < dx_w left)
                    # whereas pure camera pan/tilt after stopping translates left & right road identically.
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


def _resample_rows(traj: pd.DataFrame, fps: float, out_hz: float) -> pd.DataFrame:
    """Rows at ``out_hz``. Every n-th frame where that gives the rate, else interpolation onto a common time grid."""
    step = max(1, round(fps / out_hz))
    if fps < out_hz or abs(fps / step - out_hz) <= 0.1:
        out = traj[traj.frame % step == 0].copy()
        out["t"] = out["frame"] / fps
        return out

    dt = 1.0 / out_hz
    pieces = []
    for _, track in traj.groupby("track_id", sort=False):
        track = track.sort_values("frame")
        for _, run in track.groupby((track.frame.diff() > 1).cumsum()):     # never across a gap
            frames = run.frame.to_numpy(dtype=float)
            k = np.arange(np.ceil(frames[0] / fps / dt - 1e-6), np.floor(frames[-1] / fps / dt + 1e-6) + 1)
            if not len(k):
                continue
            at = k * dt * fps                                               # grid times, in source frames
            nearest = np.clip(np.searchsorted(frames, at - 0.5), 0, len(frames) - 1)
            rows = run.iloc[nearest].copy()                                 # labels and flags: the nearest frame
            for col in run.columns:
                if col in ("frame", "track_id") or run[col].dtype.kind != "f":
                    continue
                values = run[col].to_numpy(dtype=float)
                if col == "heading":
                    rows[col] = np.angle(np.exp(1j * np.interp(at, frames, np.unwrap(values))))
                else:
                    rows[col] = np.interp(at, frames, values)
            rows["t"] = k * dt
            pieces.append(rows)
    return pd.concat(pieces, ignore_index=True) if pieces else traj.iloc[:0].assign(t=[])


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
    full = range(0, max(n_frames, int(poses.index.max()) + 1))
    poses = poses.reindex(full).interpolate(limit_area="inside").ffill().bfill()
    return poses, fail_frac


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
        if not bad[i] and np.isfinite(vy[i]) and np.isfinite(vy[i - 1]) and np.isfinite(vy[i + 1]):
            if abs(vy[i - 1] - vy[i + 1]) <= 3.0 and abs(vy[i] - 0.5 * (vy[i - 1] + vy[i + 1])) > max(10.0, 28.0 * dt_arr[i]):
                bad[i] = True
    return [(f0, f1, None if b else e) for (f0, f1, e), b in zip(samples, bad)]


def _to_world(x: np.ndarray, y: np.ndarray, frames: np.ndarray, poses: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    p = poses.reindex(frames).ffill().bfill()
    c, s = np.cos(p.a.to_numpy()), np.sin(p.a.to_numpy())
    return c * x - s * y + p.tx.to_numpy(), s * x + c * y + p.ty.to_numpy()


def _wrap_pi(angles: np.ndarray | pd.Series) -> np.ndarray:
    """Wrap finite angles cleanly into [-pi, pi]."""
    arr = np.asarray(angles, dtype=float)
    out = arr.copy()
    fin = np.isfinite(arr)
    out[fin] = (arr[fin] + np.pi) % (2.0 * np.pi) - np.pi
    return out


# --------------------------------------------------------------------------- per-track derivation
def _rts_smooth_1d(
    z: np.ndarray,
    dt_steps: np.ndarray,
    obs_sigma: np.ndarray,
    q_accel: float = 3.2,
    return_cov: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """1D Constant-Velocity Kalman Filter + Rauch-Tung-Striebel backward smoother.

    Uses Huber residual gating during measurement updates so isolated perspective/box jumps do not
    trigger boundary velocity spikes while genuine braking/acceleration curves remain crisp.
    """
    n = len(z)
    if n == 0:
        empty = np.empty(0, dtype=float)
        return (empty, empty, empty, empty) if return_cov else (empty, empty)
    if n == 1:
        p0_s = np.array([max(float(obs_sigma[0]), 0.25)], dtype=float)
        v0_s = np.array([1.5], dtype=float)
        return (z.copy(), np.zeros(1, dtype=float), p0_s, v0_s) if return_cov else (z.copy(), np.zeros(1, dtype=float))

    m_init = min(n, 10)
    t_init = np.r_[0.0, np.cumsum(dt_steps[: m_init - 1])]
    if m_init >= 3 and t_init[-1] > 1e-3:
        t_c = t_init - t_init.mean()
        z_c = z[:m_init] - z[:m_init].mean()
        denom_i = float(np.dot(t_c, t_c))
        v0 = float(np.dot(t_c, z_c) / denom_i) if denom_i > 1e-9 else 0.0
    else:
        v0 = float(z[1] - z[0]) / max(float(dt_steps[0]), 1e-3)
    v0 = float(np.clip(v0, -MAX_SPEED_MPS, MAX_SPEED_MPS))
    x_filt = np.zeros((n, 2), dtype=float)
    P_filt = np.zeros((n, 2, 2), dtype=float)
    x_pred = np.zeros((n, 2), dtype=float)
    P_pred = np.zeros((n, 2, 2), dtype=float)
    Fs = np.zeros((max(n - 1, 1), 2, 2), dtype=float)

    x_cur = np.array([float(z[0]), v0], dtype=float)
    vel_var = 16.0 if n < 12 else 36.0
    P_cur = np.array([[max(float(obs_sigma[0]), 0.25) ** 2, 0.0], [0.0, vel_var]], dtype=float)
    x_filt[0] = x_cur
    P_filt[0] = P_cur
    q2 = float(q_accel) ** 2

    for k in range(1, n):
        dt = max(float(dt_steps[k - 1]), 1e-4)
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=float)
        Fs[k - 1] = F
        Q = q2 * np.array(
            [
                [0.25 * dt ** 4, 0.5 * dt ** 3],
                [0.5 * dt ** 3, dt ** 2],
            ],
            dtype=float,
        )
        xp = F @ x_cur
        Pp = F @ P_cur @ F.T + Q
        x_pred[k] = xp
        P_pred[k] = Pp

        R = max(float(obs_sigma[k]), 0.18) ** 2
        innov = float(z[k] - xp[0])
        S = float(Pp[0, 0] + R)
        # Huber inflation: suppress isolated single-frame homography/bbox teleports cleanly
        if S > 1e-9 and (innov * innov) > 6.25 * S:
            R *= min(25.0, (innov * innov) / (6.25 * S))
            S = float(Pp[0, 0] + R)
        K = Pp[:, 0] / max(S, 1e-9)
        x_cur = xp + K * innov
        I_KH = np.array([[1.0 - K[0], 0.0], [-K[1], 1.0]], dtype=float)
        P_cur = I_KH @ Pp
        x_filt[k] = x_cur
        P_filt[k] = P_cur

    x_sm = x_filt.copy()
    P_sm = P_filt.copy()
    for k in range(n - 2, -1, -1):
        F = Fs[k]
        Pp_next = P_pred[k + 1]
        C = np.linalg.solve(Pp_next.T + 1e-9 * np.eye(2), (P_filt[k] @ F.T).T).T
        x_sm[k] = x_filt[k] + C @ (x_sm[k + 1] - x_pred[k + 1])
        if return_cov:
            P_sm[k] = P_filt[k] + C @ (P_sm[k + 1] - Pp_next) @ C.T

    if return_cov:
        pos_sig = np.sqrt(np.clip(P_sm[:, 0, 0], 0.01, 100.0))
        vel_sig = np.sqrt(np.clip(P_sm[:, 1, 1], 0.02, 100.0))
        return x_sm[:, 0], x_sm[:, 1], pos_sig, vel_sig
    return x_sm[:, 0], x_sm[:, 1]


def _smooth_derive_segment(track: pd.DataFrame, fps: float, fill_unresolved: bool = True) -> pd.DataFrame:
    n = len(track)
    dt_nom = 1.0 / max(float(fps), 1e-6)
    tr = track.copy()
    if n < 3:
        t_arr = track["frame"].to_numpy(dtype=float) * dt_nom
        tr["vx"] = np.gradient(track["x"].to_numpy(dtype=float), t_arr) if n > 1 else 0.0
        tr["vy"] = np.gradient(track["y"].to_numpy(dtype=float), t_arr) if n > 1 else 0.0
        tr["speed"] = np.hypot(tr["vx"], tr["vy"])
        tr["accel"] = np.gradient(tr["speed"].to_numpy(dtype=float), t_arr) if n > 1 else 0.0
        base_s = tr["obs_sigma"].to_numpy(dtype=float) if "obs_sigma" in tr.columns else np.full(n, 0.5, dtype=float)
        tr["x_sigma_m"] = tr["x_sigma_m"] if "x_sigma_m" in tr.columns else base_s
        tr["y_sigma_m"] = tr["y_sigma_m"] if "y_sigma_m" in tr.columns else base_s
        tr["pos_sigma_m"] = np.hypot(tr["x_sigma_m"], tr["y_sigma_m"])
        tr["vel_sigma_mps"] = np.full(n, 1.8, dtype=float)
    else:
        raw_x = track["x"].to_numpy(dtype=float)
        raw_y = track["y"].to_numpy(dtype=float)
        fr = track["frame"].to_numpy(dtype=float)
        dt_steps = np.maximum(np.diff(fr) * dt_nom, 1e-4)

        # Depth-aware observation noise sigma: near cars are tight (~0.32m), distant horizon cars wider
        if "obs_sigma" in track.columns:
            base_sig = np.clip(track["obs_sigma"].to_numpy(dtype=float), 0.22, 4.5)
        else:
            d2x = np.diff(raw_x, n=2)
            d2y = np.diff(raw_y, n=2)
            sig_x_est = max(0.28, 1.4826 * float(np.median(np.abs(d2x))) / 2.45) if len(d2x) else 0.35
            sig_y_est = max(0.32, 1.4826 * float(np.median(np.abs(d2y))) / 2.45) if len(d2y) else 0.45
            base_sig = np.full(n, 0.5 * (sig_x_est + sig_y_est), dtype=float)

        sx, vx, post_sx, post_vx_sig = _rts_smooth_1d(raw_x, dt_steps, np.minimum(base_sig, 2.2), q_accel=3.4, return_cov=True)
        sy, vy, post_sy, post_vy_sig = _rts_smooth_1d(raw_y, dt_steps, base_sig, q_accel=3.4, return_cov=True)
        tr["x"] = sx
        tr["y"] = sy
        tr["vx"] = vx
        tr["vy"] = vy
        tr["speed"] = np.hypot(vx, vy)
        jac_sx = track["x_sigma_m"].to_numpy(dtype=float) if "x_sigma_m" in track.columns else post_sx
        jac_sy = track["y_sigma_m"].to_numpy(dtype=float) if "y_sigma_m" in track.columns else post_sy
        tr["x_sigma_m"] = np.round(0.5 * (post_sx + jac_sx), 4)
        tr["y_sigma_m"] = np.round(0.5 * (post_sy + jac_sy), 4)
        tr["pos_sigma_m"] = np.round(np.hypot(tr["x_sigma_m"], tr["y_sigma_m"]), 4)
        tr["vel_sigma_mps"] = np.round(np.hypot(post_vx_sig, post_vy_sig), 4)
        t_arr = fr * dt_nom
        win_a = min(int(fps * 0.4) | 1, n if n % 2 else n - 1)
        if win_a >= 5:
            ax = savgol_filter(vx, win_a, 1, deriv=1, delta=dt_nom)
            ay = savgol_filter(vy, win_a, 1, deriv=1, delta=dt_nom)
            spd_a = savgol_filter(tr["speed"].to_numpy(dtype=float), win_a, 1, deriv=1, delta=dt_nom)
        else:
            ax = np.gradient(vx, t_arr)
            ay = np.gradient(vy, t_arr)
            spd_a = np.gradient(tr["speed"].to_numpy(dtype=float), t_arr)
        lon_a = (vx * ax + vy * ay) / np.maximum(tr["speed"].to_numpy(dtype=float), 0.35)
        tr["accel"] = np.where(tr["speed"].to_numpy(dtype=float) > 0.35, lon_a, spd_a)
    # physical plausibility: a 1-2 px jitter far away must not become a 200 km/h car
    over = tr["speed"] > MAX_SPEED_MPS
    if over.any():
        k = MAX_SPEED_MPS / tr.loc[over, "speed"]
        tr.loc[over, "vx"] *= k
        tr.loc[over, "vy"] *= k
        tr.loc[over, "speed"] = MAX_SPEED_MPS
    tr["accel"] = np.clip(tr["accel"], -12.0, 8.0)
    raw_heading = _wrap_pi(np.arctan2(tr["vy"].to_numpy(dtype=float), tr["vx"].to_numpy(dtype=float)))
    h_ser = pd.Series(np.where(tr["speed"] > 0.5, raw_heading, np.nan), index=tr.index).ffill().bfill()
    if fill_unresolved and h_ser.isna().any():
        fallback = 0.0
        if len(tr) >= 2:
            dx = float(tr["x"].iloc[-1] - tr["x"].iloc[0])
            dy = float(tr["y"].iloc[-1] - tr["y"].iloc[0])
            if np.hypot(dx, dy) > 0.35:
                fallback = float(np.arctan2(dy, dx))
            elif float(tr["speed"].max()) > 0.15:
                fallback = float(raw_heading[int(np.argmax(tr["speed"].to_numpy(dtype=float)))])
        h_ser = h_ser.fillna(float(_wrap_pi(np.array([fallback]))[0]))
    tr["heading"] = _wrap_pi(h_ser.to_numpy(dtype=float))
    return tr


def _smooth_derive(track: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Smooth and differentiate per contiguous frame segment so unbridged occlusions never spike."""
    if len(track) <= 1:
        return _smooth_derive_segment(track, fps, fill_unresolved=True)
    seg_id = (track["frame"].diff().fillna(1) > 1).cumsum()
    if seg_id.nunique() <= 1:
        return _smooth_derive_segment(track, fps, fill_unresolved=True)
    parts = [_smooth_derive_segment(g, fps, fill_unresolved=False) for _, g in track.groupby(seg_id)]
    out = pd.concat(parts).sort_index()
    # Propagate heading across occlusion gaps from non-stationary segments before any fallback
    h_ser = out["heading"].ffill().bfill()
    if h_ser.isna().any():
        fallback = 0.0
        dx = float(out["x"].iloc[-1] - out["x"].iloc[0])
        dy = float(out["y"].iloc[-1] - out["y"].iloc[0])
        if np.hypot(dx, dy) > 0.35:
            fallback = float(np.arctan2(dy, dx))
        elif float(out["speed"].max()) > 0.15:
            idx_max = int(np.argmax(out["speed"].to_numpy(dtype=float)))
            fallback = float(np.arctan2(out["vy"].iloc[idx_max], out["vx"].iloc[idx_max]))
        h_ser = h_ser.fillna(float(_wrap_pi(np.array([fallback]))[0]))
    out["heading"] = _wrap_pi(h_ser.to_numpy(dtype=float))
    return out


def _unclip_contact_points(tracks: pd.DataFrame, w: int, h: int, margin: float = 2.0) -> pd.DataFrame:
    """Fix the ground contact point of boxes cut off by the picture edge.

    A car leaving the view (or the camera turning away from it) gets a box that shrinks against the
    edge, so its bottom-centre slides even though the car is standing still: that is read as speed.
    The hidden side is rebuilt from the box size the same track had when it was last fully visible,
    scaled proportionally when its visible height grows as it approaches closer.
    """
    if tracks.empty:
        return tracks
    t = tracks.sort_values(["track_id", "frame"]).copy()
    left, right = t.x1 <= margin, t.x2 >= w - margin
    bottom = t.y2 >= h - margin
    clipped_x, ok_x = left ^ right, ~(left | right)
    bw = (t.x2 - t.x1).where(ok_x)
    bh_full = (t.y2 - t.y1).where(~bottom)
    bh_ok_x = (t.y2 - t.y1).where(ok_x & ~bottom)
    g = t.track_id
    ref_w = bw.groupby(g).transform(lambda s: s.ffill().bfill())
    ref_h = bh_full.groupby(g).transform(lambda s: s.ffill().bfill())
    ref_h_x = bh_ok_x.groupby(g).transform(lambda s: s.ffill().bfill())
    scale_w = np.where(
        (~bottom) & ref_h_x.notna() & (ref_h_x > 6.0) & (bh_full > 1.15 * ref_h_x),
        np.clip(bh_full / np.maximum(ref_h_x, 1.0), 1.0, 2.4),
        1.0,
    )
    est_w = ref_w * scale_w
    fix_l = left & ~right & ref_w.notna()
    fix_r = right & ~left & ref_w.notna()
    t.loc[fix_l, "u"] = t.x2[fix_l] - np.maximum(est_w[fix_l], (t.x2 - t.x1)[fix_l]) / 2
    t.loc[fix_r, "u"] = t.x1[fix_r] + np.maximum(est_w[fix_r], (t.x2 - t.x1)[fix_r]) / 2
    fix_b = bottom & ref_h.notna()
    t.loc[fix_b, "v"] = np.maximum(t.y1[fix_b] + ref_h[fix_b], t.v[fix_b])
    t["clipped"] = clipped_x | bottom
    return t


def _prepare_track(
    tr: pd.DataFrame,
    H: np.ndarray,
    fps: float,
    t_eff: np.ndarray | None = None,
    rolls: dict[int, float] | None = None,
    frame_center: tuple[float, float] | None = None,
    pinhole: bool = False,
) -> pd.DataFrame:
    """Fill short detector dropouts (<= 1.5 s), suppress box jitter in pixel space, then project to metres.

    Metadata columns are forward/backward-filled onto interpolated frames, while (u, v) are only
    interpolated across gaps <= 1.5 s so long occlusions neither freeze nor create partial-ramp spikes.
    Computes analytical homography Jacobian uncertainties (x_sigma_m, y_sigma_m) and apparent-size
    precision-weighted depth cues (y_size_m, y_fused_m, scale_rate_rps).
    """
    tr = tr.drop_duplicates("frame").set_index("frame")
    tr = tr.reindex(range(int(tr.index.min()), int(tr.index.max()) + 1))
    max_gap = max(1, int(fps * 1.5))
    is_na = tr["u"].isna()
    run_id = (is_na != is_na.shift()).cumsum()
    gap_len = is_na.groupby(run_id).transform("sum")
    box_cols = [c for c in ("u", "v", "x1", "y1", "x2", "y2") if c in tr.columns]
    interp = tr[box_cols].interpolate(method="linear", limit_area="inside")
    tr[box_cols] = interp.where(~(is_na & (gap_len > max_gap)), np.nan)
    meta_cols = [c for c in ("scene_id", "track_id", "cls") if c in tr.columns]
    if meta_cols:
        tr[meta_cols] = tr[meta_cols].ffill().bfill()
    if "clipped" in tr.columns:
        tr["clipped"] = tr["clipped"].ffill().bfill().fillna(False)
    tr = tr.rename_axis("frame").reset_index().dropna(subset=["u", "v"])
    for c in box_cols:
        tr[c] = _retime(tr["frame"].to_numpy(), tr[c].to_numpy(), t_eff, fps)
    if len(tr) >= 5:   # a 5-frame running median kills single-frame box jumps before they are amplified
        tr["u"] = tr["u"].rolling(5, center=True, min_periods=1).median()
        tr["v"] = tr["v"].rolling(5, center=True, min_periods=1).median()

    uv = tr[["u", "v"]].to_numpy(dtype=float)
    if rolls and frame_center is not None and any(abs(v) > 0.025 for v in rolls.values()):
        roll_keys = np.array(sorted(rolls.keys()), dtype=float)
        roll_vals = np.array([rolls[int(k)] for k in roll_keys], dtype=float)
        # Mild rolling median on roll sequence removes spurious high-frequency flicker
        if len(roll_vals) >= 5:
            roll_vals = pd.Series(roll_vals).rolling(5, center=True, min_periods=1).median().to_numpy()
        tr_rolls = np.interp(tr["frame"].to_numpy(dtype=float), roll_keys, roll_vals)
        uv_proj = derotate_points(uv, frame_center[0], frame_center[1], tr_rolls)
    else:
        uv_proj = uv

    xy = pixels_to_metres(H, uv_proj)
    xy_dv = pixels_to_metres(H, np.column_stack([uv_proj[:, 0], uv_proj[:, 1] + 1.0]))
    px_m = np.linalg.norm(xy_dv - xy, axis=1)
    tr["x"], tr["y"] = xy[:, 0], xy[:, 1]
    tr["x_cam"], tr["y_cam"] = xy[:, 0].copy(), xy[:, 1].copy()

    clip_arr = tr["clipped"].fillna(False).to_numpy(dtype=bool) if "clipped" in tr.columns else np.zeros(len(tr), dtype=bool)
    clip_mult = np.where(clip_arr, 2.2, 1.0)
    tr["obs_sigma"] = np.where(np.isfinite(px_m), np.clip(1.25 * px_m * clip_mult, 0.22, 5.5), 1.8)

    sig_x_jac, sig_y_jac = homography_jacobian_sigma(
        H, uv_proj, sigma_u_px=1.5 * clip_mult, sigma_v_px=1.5 * clip_mult, sigma_vp_px=2.2,
    )
    tr["x_sigma_m"] = sig_x_jac
    tr["y_sigma_m"] = sig_y_jac
    tr["geom_inconsistent"] = False

    if {"x1", "x2", "y1", "y2"}.issubset(tr.columns):
        bw_raw = np.maximum((tr["x2"] - tr["x1"]).to_numpy(dtype=float), 2.0)
        bh_raw = np.maximum((tr["y2"] - tr["y1"]).to_numpy(dtype=float), 2.0)
        if len(tr) >= 5:
            bw_sm = pd.Series(bw_raw).rolling(5, center=True, min_periods=1).median().to_numpy(dtype=float)
            bh_sm = pd.Series(bh_raw).rolling(5, center=True, min_periods=1).median().to_numpy(dtype=float)
        else:
            bw_sm, bh_sm = bw_raw, bh_raw
        tr["bw_px"] = bw_sm
        tr["bh_px"] = bh_sm
        img_w_est = float(frame_center[0] * 2.0) if frame_center is not None else 1280.0
        focal_est = 0.78 * max(img_w_est, 320.0)
        cls_s = str(tr["cls"].iloc[0]) if "cls" in tr.columns and len(tr) else "car"
        y_sz, sig_y_sz = apparent_size_depth_and_sigma(
            bw_sm, focal_px=focal_est, cls_name=cls_s, box_h_px=bh_sm, sigma_du_px=2.0, clipped=clip_arr,
        )
        # The size cue assumes the focal length that only the automatic pinhole homography is built with,
        # and that homography has the camera at the world origin, so both depths are measured from it.
        if pinhole:
            fused = fuse_ground_and_size_depth(tr["y_cam"].to_numpy(dtype=float), sig_y_jac, y_sz, sig_y_sz)
            tr["y_size_m"] = y_sz
            tr["y_fused_m"] = fused["y_fused"]
            tr["geom_inconsistent"] = fused["geometrically_inconsistent"] & (fused["z_disagreement"] > 4.2)
        # Scale-rate expansion cue: (dw / dt) / w
        if len(tr) >= 3:
            t_s = tr["frame"].to_numpy(dtype=float) / max(float(fps), 1.0)
            dw_dt = np.gradient(bw_sm, t_s)
            tr["scale_rate_rps"] = dw_dt / np.maximum(bw_sm, 4.0)
        else:
            tr["scale_rate_rps"] = 0.0
    else:
        tr["scale_rate_rps"] = 0.0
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


def _debounce_static(static: np.ndarray, fps: float, max_gap_s: float = 0.7, max_edge_s: float = 1.0,
                     imi: np.ndarray | None = None, imi_thr: float = IMI_THRESH_PX) -> np.ndarray:
    """Fill short 'moving' blips in a parked state.

    - a moving run shorter than max_gap_s BETWEEN two static runs is a detector/occlusion glitch
    - a moving run shorter than max_edge_s at the START or END of a track is a box being clipped as the car
      enters/leaves the view (or crosses the horizon), not a car driving off
    A real pull-out or high-speed oncoming pass keeps high IMI (>> imi_thr) and is never swallowed.
    """
    s = static.copy()
    n = len(s)
    edges = np.flatnonzero(np.r_[True, s[1:] != s[:-1], True])
    for a, b in zip(edges[:-1], edges[1:]):
        if s[a]:
            continue
        length = b - a
        # Never swallow a run whose optical-flow-residual IMI clearly proves strong real motion (e.g. fast pass)
        if imi is not None and length >= 3:
            run_imi = imi[a:b]
            fin_imi = run_imi[np.isfinite(run_imi)]
            if len(fin_imi) and float(np.percentile(fin_imi, 75)) >= max(3.2, 4.0 * float(imi_thr)):
                continue
        before = a > 0 and bool(s[a - 1])
        after = b < n and bool(s[b])
        inner_glitch = before and after and length < max_gap_s * fps
        edge_glitch = ((a == 0 and after) or (b == n and before)) and length < max_edge_s * fps
        if inner_glitch or edge_glitch:
            s[a:b] = True
    # Distant horizon runs whose tail explodes into high foreground IMI (>= 5x threshold) are fast
    # approaching/overtaken vehicles along the optical ray, not parked cars
    if imi is not None and s.any():
        fin_all = imi[np.isfinite(imi)]
        if len(fin_all) and float(np.percentile(fin_all, 90)) >= max(4.5, 5.5 * float(imi_thr)):
            run_edges = np.flatnonzero(np.r_[True, s[1:] != s[:-1], True])
            for a, b in zip(run_edges[:-1], run_edges[1:]):
                if not s[a] or b >= n:
                    continue
                tail_imi = imi[b:]
                fin_tail = tail_imi[np.isfinite(tail_imi)]
                if len(fin_tail) and (
                    float(np.max(fin_tail)) >= max(4.5, 6.0 * float(imi_thr))
                    or float(np.percentile(fin_tail, 75)) >= max(3.5, 4.2 * float(imi_thr))
                ):
                    s[a:b] = False
    return s


def _classify_motion_regimes(
    derived: pd.DataFrame,
    tid: int,
    locked_static: np.ndarray,
    poses: pd.DataFrame | None,
    ego_derived: pd.DataFrame | None,
    camera_mode: str,
) -> np.ndarray:
    """Classify per-frame motion_regime for a trajectory."""
    n = len(derived)
    if tid == EGO_TRACK_ID:
        return np.full(n, "ego_camera", dtype=object)

    regimes = np.full(n, "moving_general", dtype=object)
    sp = derived["speed"].to_numpy(dtype=float)
    stat_mask = (locked_static if len(locked_static) == n else np.zeros(n, dtype=bool)) | (sp < 0.5)

    if camera_mode != "moving" or ego_derived is None or ego_derived.empty:
        regimes[stat_mask] = "stationary_world"
        return regimes

    ego_idx = ego_derived.set_index("frame")
    fr = derived["frame"].to_numpy()
    ego_sub = ego_idx.reindex(fr).ffill().bfill()
    v_ego = ego_sub["speed"].to_numpy(dtype=float)
    hd_ego = ego_sub["heading"].to_numpy(dtype=float)
    hd_trk = derived["heading"].to_numpy(dtype=float)
    hd_diff_deg = np.degrees(np.abs(_wrap_pi(hd_trk - hd_ego)))

    for i in range(n):
        if stat_mask[i]:
            regimes[i] = "stationary_world"
            continue
        ve = float(v_ego[i]) if np.isfinite(v_ego[i]) else 0.0
        vt = float(sp[i])
        hdiff = float(hd_diff_deg[i]) if np.isfinite(hd_diff_deg[i]) else 0.0
        if hdiff >= 135.0:
            regimes[i] = "oncoming"
        elif 45.0 <= hdiff < 135.0:
            regimes[i] = "crossing_or_turning"
        elif ve >= 1.5:
            dv_rel = vt - ve
            if abs(dv_rel) <= max(1.8, 0.22 * ve):
                regimes[i] = "same_speed_lead"
            elif dv_rel < 0.0:
                regimes[i] = "slower_lead"
            else:
                regimes[i] = "faster_lead"
        else:
            regimes[i] = "moving_general"
    return regimes


def _refine_moving_camera_lead_kinematics(
    derived: pd.DataFrame,
    tr_cam: pd.DataFrame,
    ego_derived: pd.DataFrame | None,
    fps: float,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Ensure physically consistent world velocity & heading for lead vehicles on a moving camera.

    Separates relative vs. world velocity (v_world = v_ego + v_rel) and checks camera-relative distance
    rate dY_cam/dt and apparent bounding-box scale expansion (1/w)*(dw/dt):
      - Case 1 (Same-Speed Lead): dY_cam/dt ~ 0 and (dw/dt)/w ~ 0 -> v_world ~ v_ego (NOT parked!)
      - Case 2 (Stationary / Parked in World): dY_cam/dt ~ -v_ego and (dw/dt)/w ~ +v_ego / Y_cam -> v_world ~ 0
      - Case 3 (Slower / Faster Lead): v_{rel,Y} fuses dY_cam/dt and -Y_cam*(dw/dt)/w -> v_world = v_ego + v_rel
    Returns (updated_derived, not_parked_mask) where not_parked_mask prevents false parked locking.
    """
    n = len(derived)
    not_parked = np.zeros(n, dtype=bool)
    if n < 3 or ego_derived is None or ego_derived.empty or "y_cam" not in tr_cam.columns:
        return derived, not_parked

    ego_idx = ego_derived.set_index("frame")
    fr = derived["frame"].to_numpy()
    ego_sub = ego_idx.reindex(fr).ffill().bfill()
    vx_ego = ego_sub["vx"].to_numpy(dtype=float)
    vy_ego = ego_sub["vy"].to_numpy(dtype=float)
    sp_ego = ego_sub["speed"].to_numpy(dtype=float)
    hd_ego = ego_sub["heading"].to_numpy(dtype=float)

    t_s = fr.astype(float) / max(float(fps), 1.0)
    x_cam_raw = tr_cam["x_cam"].to_numpy(dtype=float)
    y_cam_raw = tr_cam["y_cam"].to_numpy(dtype=float)
    x_ego_cam = float(ego_derived["x_cam"].iloc[0]) if "x_cam" in ego_derived.columns else 0.0
    y_ego_cam = float(ego_derived["y_cam"].iloc[0]) if "y_cam" in ego_derived.columns else 0.0
    x_cam = x_cam_raw - x_ego_cam
    y_cam_gp = y_cam_raw - y_ego_cam
    if "y_fused_m" in tr_cam.columns:
        y_fused = tr_cam["y_fused_m"].to_numpy(dtype=float)
        y_cam = np.where(np.isfinite(y_fused) & (y_fused > 0.5), 0.55 * y_cam_gp + 0.45 * y_fused, y_cam_gp)
    else:
        y_cam = y_cam_gp
    vy_rel_gp = np.gradient(y_cam, t_s)
    vx_rel_gp = np.gradient(x_cam, t_s)

    scale_rate = tr_cam["scale_rate_rps"].to_numpy(dtype=float) if "scale_rate_rps" in tr_cam.columns else np.zeros(n, dtype=float)
    vy_rel_scale = -np.abs(y_cam) * scale_rate

    # Evaluate approach kinematics primarily on the unclipped lead portion (y_cam_gp >= 3.2 m)
    # before peripheral lens-border clipping distorts bottom-edge contact points.
    unclipped_lead = y_cam_gp >= 3.2
    eval_mask = unclipped_lead if int(unclipped_lead.sum()) >= 3 else np.ones(n, dtype=bool)

    med_ve = float(np.nanmedian(sp_ego[eval_mask]))
    if med_ve < 2.0:
        return derived, not_parked

    med_y_cam = float(np.nanmedian(y_cam[eval_mask]))
    med_x_cam = float(np.nanmedian(np.abs(x_cam[eval_mask])))
    med_vy_rel = float(np.nanmedian(vy_rel_gp[eval_mask]))
    med_scale_vy = float(np.nanmedian(vy_rel_scale[eval_mask]))

    # Fuse ground-plane relative longitudinal velocity and scale-rate relative velocity
    has_boxes = "bw_px" in tr_cam.columns
    if has_boxes:
        vy_rel_fused = 0.55 * vy_rel_gp + 0.45 * np.clip(vy_rel_scale, -MAX_SPEED_MPS, MAX_SPEED_MPS)
    else:
        vy_rel_fused = vy_rel_gp
    med_vy_fused = float(np.nanmedian(vy_rel_fused[eval_mask]))

    # Check if vehicle is in the forward road corridor ahead of camera (y_cam > 2 m, |x_cam| < 6.5 m)
    # and moving forward with traffic: relative closing speed |dY_cam/dt| must be smaller
    # than stationary ground flow (vy_rel > -0.82 * v_ego).
    expected_static_closing = -med_ve
    cur_sp_all = derived["speed"].to_numpy(dtype=float)
    cur_hd_all = derived["heading"].to_numpy(dtype=float)
    v_lon_raw_all = derived["vx"].to_numpy(dtype=float) * np.cos(hd_ego) + derived["vy"].to_numpy(dtype=float) * np.sin(hd_ego)
    hd_err_all = np.degrees(np.abs(_wrap_pi(cur_hd_all - hd_ego)))
    approach_idx = np.flatnonzero(eval_mask & (y_cam_gp >= 4.5))
    if len(approach_idx) >= 4:
        early_head = approach_idx[: max(4, min(8, len(approach_idx) // 2 + 2))]
    else:
        early_head = np.flatnonzero(eval_mask)[: max(4, min(6, int(eval_mask.sum())))]
    early_forward = (
        len(early_head) >= 4
        and float(np.nanmedian(v_lon_raw_all[early_head])) > 0.25
        and float(np.nanmedian(hd_err_all[early_head])) < 75.0
    )
    is_forward_lead = (
        med_y_cam >= 2.0
        and med_x_cam <= 6.5
        and (
            early_forward
            or med_vy_rel > 0.72 * expected_static_closing
            or med_vy_fused > 0.78 * expected_static_closing
            or (
                has_boxes
                and med_vy_rel > 0.90 * expected_static_closing
                and med_scale_vy > 0.58 * expected_static_closing
            )
        )
    )
    if is_forward_lead:
        not_parked[:] = True
        corrupted = (cur_sp_all < np.maximum(2.2, 0.30 * sp_ego)) | (hd_err_all > 55.0) | (v_lon_raw_all < 0.2)
        if np.mean(corrupted) >= 0.25 and (early_forward or med_vy_fused > -0.85 * med_ve):
            # Reconstruct physically consistent world velocity: v_world = v_ego + R(heading_ego) * v_rel
            dir_x = np.cos(hd_ego)
            dir_y = np.sin(hd_ego)
            lat_x = -dir_y
            lat_y = dir_x
            v_floor = np.maximum(float(np.nanmedian(v_lon_raw_all[early_head])) if early_forward else 2.4, 0.35 * sp_ego)
            v_lon_est = sp_ego + np.clip(vy_rel_gp, -0.78 * sp_ego, MAX_SPEED_MPS) if early_forward else (sp_ego + vy_rel_fused)
            v_lon_world = np.clip(v_lon_est, v_floor, MAX_SPEED_MPS)
            v_lat_world = np.clip(vx_rel_gp * 0.20, -1.5, 1.5)
            vx_new = v_lon_world * dir_x + v_lat_world * lat_x
            vy_new = v_lon_world * dir_y + v_lat_world * lat_y
            sp_new = np.hypot(vx_new, vy_new)
            hd_new = _wrap_pi(np.arctan2(vy_new, vx_new))
            derived = derived.copy()
            derived["vx"] = vx_new
            derived["vy"] = vy_new
            derived["speed"] = sp_new
            derived["heading"] = hd_new
            if len(t_s) >= 3:
                derived["accel"] = np.clip(np.gradient(sp_new, t_s), -12.0, 8.0)

            # Correct FOE lever-arm lateral crossing distortion when overtaking a lead vehicle on the left or right flank
            if "u" in tr_cam.columns and len(tr_cam) >= 4:
                u_arr = tr_cam["u"].to_numpy(dtype=float)
                du_net = float(u_arr[-1] - u_arr[0])
                ego_u0 = float(ego_derived["u"].iloc[0]) if "u" in ego_derived.columns else 384.0
                if abs(du_net) >= 45.0 and abs(float(u_arr[-1]) - ego_u0) >= 80.0 and float(np.min(y_cam_gp)) < 4.5:
                    # Vehicle is being passed in an adjacent lane on the left (du_net < 0) or right (du_net > 0)
                    pass_sign = 1.0 if du_net < 0 else -1.0  # +lat_x is left of ego heading
                    ego_x = ego_sub["x"].to_numpy(dtype=float)
                    ego_y = ego_sub["y"].to_numpy(dtype=float)
                    dx_w = derived["x"].to_numpy(dtype=float) - ego_x
                    dy_w = derived["y"].to_numpy(dtype=float) - ego_y
                    lon_w = dx_w * dir_x + dy_w * dir_y
                    lat_w = dx_w * lat_x + dy_w * lat_y
                    min_adj_lane_m = 2.45
                    lat_fixed = np.where(
                        pass_sign > 0,
                        np.maximum(lat_w, min_adj_lane_m),
                        np.minimum(lat_w, -min_adj_lane_m),
                    )
                    derived["x"] = ego_x + lon_w * dir_x + lat_fixed * lat_x
                    derived["y"] = ego_y + lon_w * dir_y + lat_fixed * lat_y

    return derived, not_parked


def _lock_parked(derived: pd.DataFrame, static: np.ndarray, fps: float,
                 imi: np.ndarray | None = None, imi_thr: float = IMI_THRESH_PX) -> tuple[pd.DataFrame, bool]:
    """Zero velocity and freeze position over every static run lasting >= MIN_PARKED_S.

    Per run, not per track: a car that is parked and then pulls out keeps its real motion afterwards.
    """
    if not static.any():
        return derived, False
    static = _debounce_static(static, fps, imi=imi, imi_thr=imi_thr)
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
                           auto_scale: bool = False,
                           ego_anchor_frac: tuple[float, float] = (0.5, 1.0)) -> pd.DataFrame:
    """Tracks (pixels) -> 10 Hz ground-plane trajectories (metres, m/s).

    video_path + frame_dims enable the dashcam handling (host filter, odometry, parked detection).
    active_area (x0, y0, x1, y1): the picture inside black bars (see detect_active_area). H must then map
    picture coordinates (origin at x0, y0); the returned u, v stay in full-frame pixels.
    auto_scale: H is a generic guess (no calibration), so rescale it from the vehicles' known widths.
    ego_anchor_frac: (u_frac, v_frac) normalized position for synthetic ego vehicle track 0.
    info (optional dict) is filled with what was found: camera type, ego-motion method, host speed, warnings.
    """
    info = info if info is not None else {}
    info.update({"camera": "static", "ego_motion": "none", "ego_speed_kmh": None,
                 "ego_speed_known": False, "parked_tracks": [], "warnings": []})
    if tracks.empty:
        return pd.DataFrame(columns=TRAJ_COLUMNS)

    if "scene_id" in tracks.columns and tracks["scene_id"].nunique() > 1:
        raise ValueError("tracks_to_trajectories takes one scene at a time: ids and camera motion are per scene")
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
        v_h = homography_horizon_y(H, w)
        if v_h is not None and 0.0 < v_h < 0.70 * h:
            horizon_frac = max(0.08, min(0.68, float(v_h / h) + 0.035))
        else:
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
            ego_raw = raw_tracks[raw_tracks.track_id.isin(ego_tids)] if ego_tids else None
            scan = scan_video_motion(
                video_path, tracks, H, fps, w, h, ego_tids,
                active_area=active_area, ego_tracks=ego_raw,
            )
        except Exception as exc:   # odometry is an enhancement: never lose the analysis over it
            info["warnings"].append(f"Video motion scan failed ({exc}); speeds are camera-relative.")
    t_eff = scan.get("t_eff") if scan else None
    rolls = scan.get("rolls") if scan else None
    eff_fps = float(scan.get("fps_eff", fps)) if (scan and scan.get("vfr")) else float(fps)
    if scan and scan.get("vfr"):
        info["vfr"] = True
        info["effective_fps"] = round(eff_fps, 2)
    elif t_eff is not None:
        info["repeated_frames"] = True

    prepared = {}
    track_box_stats: dict[int, tuple[float, float, float, float, float]] = {}
    has_conf_col = "conf" in tracks.columns
    for tid, tr in tracks.groupby("track_id"):
        # Drop flicker tracks, judged by time span + detection coverage: fast highway passes can
        # cleanly span 0.25-0.45 s at high confidence while brief single-frame sparks are skipped.
        span_s = (tr.frame.max() - tr.frame.min() + 1) / eff_fps
        med_conf = float(tr["conf"].median()) if has_conf_col else 1.0
        med_y2 = float(tr["y2"].median())
        med_bw = float((tr["x2"] - tr["x1"]).median())
        n_unclipped = int(((tr["x1"] > 2.0) & (tr["x2"] < w - 2.0)).sum()) if frame_dims else len(tr)
        near_foreground = (
            med_y2 >= max(clamp + 0.16 * h, 0.52 * h)
            and med_bw >= max(24.0, 0.06 * w)
            and n_unclipped >= 3
        )
        eff_min_s = min(min_seconds, 0.25) if (len(tr) >= max(5, int(round(0.25 * eff_fps))) and med_conf >= 0.35 and near_foreground) else min_seconds
        if span_s < eff_min_s or len(tr) < MIN_COVERAGE * span_s * eff_fps:
            continue
        med_u = float(tr["u"].median())
        u_spread = float(tr["u"].quantile(0.90) - tr["u"].quantile(0.10)) if len(tr) >= 4 else 999.0
        v_spread = float(tr["v"].quantile(0.90) - tr["v"].quantile(0.10)) if len(tr) >= 4 else 999.0
        u_net = float(abs(tr["u"].iloc[-1] - tr["u"].iloc[0])) if len(tr) >= 2 else 999.0
        v_net = float(abs(tr["v"].iloc[-1] - tr["v"].iloc[0])) if len(tr) >= 2 else 999.0
        track_box_stats[int(tid)] = (med_bw, med_y2, med_u, u_spread, v_spread, float(np.hypot(u_net, v_net)))
        prepared[int(tid)] = _prepare_track(
            tr, H, eff_fps, t_eff, rolls=rolls, frame_center=(0.5 * w, 0.5 * h),
            pinhole=info.get("calibration_mode") == "auto_vp_pinhole",
        )

    step = scan["step"] if scan else 1
    imi_thr = _imi_threshold(w)
    imi_values = {tid: _imi_per_frame(tr.frame.to_numpy(), scan["imi"].get(tid, []), step)
                  for tid, tr in prepared.items()} if scan else {}
    imi_static = {tid: v < imi_thr for tid, v in imi_values.items()}

    # ---- ego motion: visual odometry -> parked-vehicle reference -> camera frame
    poses = None
    if scan and scan["samples"]:
        p, fail_frac = _chain_poses(scan["samples"], eff_fps, scan["n_frames"], t_eff)
        rejected = _reject_outlier_motions(scan["samples"], eff_fps, t_eff=t_eff)
        eff_fail_frac = sum(e is None for *_, e in rejected) / len(rejected)
        measured_sp = np.array([
            np.hypot(*e[1]) / _interval_dt(f0, f1, eff_fps, t_eff)
            for f0, f1, e in rejected if e is not None
        ], dtype=float)
        borderline_noisy = False
        if fail_frac > 0.22 and len(measured_sp):
            med_m = float(np.median(measured_sp))
            iqr_m = float(np.percentile(measured_sp, 75) - np.percentile(measured_sp, 25)) if len(measured_sp) >= 4 else 0.0
            local_jump = float(np.median(np.abs(np.diff(measured_sp)))) if len(measured_sp) >= 3 else 0.0
            if len(measured_sp) < 5 or med_m > 35.0 or (iqr_m > max(8.0, 1.35 * med_m) and local_jump > max(4.0, 0.50 * med_m)):
                borderline_noisy = True
        if len(p) and fail_frac <= 0.30 and not borderline_noisy:
            sp = np.hypot(p.tx.diff(), p.ty.diff()) * eff_fps
            if float(np.nanmedian(sp)) > MOVING_CAMERA_MPS:
                poses, info["camera"], info["ego_motion"] = p, "moving", "visual_odometry"
            else:
                info["ego_motion"] = "static_camera"
        elif len(p):
            info["warnings"].append(f"Camera motion could not be measured reliably ({fail_frac:.0%} missing); "
                                    "a fixed camera was assumed unless parked vehicles or a visible hood show otherwise.")

    if poses is None and info["ego_motion"] != "static_camera" and scan:
        # Reference: sizable near/mid-range non-horizon vehicles that do not move against local background
        ref_frames: dict[int, list[tuple[float, float]]] = defaultdict(list)
        vel_med = []
        min_ref_bw = max(24.0, 0.03 * w)
        min_ref_y2 = clamp + 0.07 * h
        for tid, tr in prepared.items():
            bw_m, y2_m, _, _, _, _ = track_box_stats.get(tid, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            if bw_m < min_ref_bw or y2_m < min_ref_y2 or len(tr) < max(8, int(0.75 * eff_fps)):
                continue
            st = imi_static.get(tid)
            if st is not None and np.nanmean(st) > 0.7:
                d = _smooth_derive(tr, eff_fps)
                med_sp = float(d["speed"].median()) if len(d) else 0.0
                if not np.isfinite(med_sp) or med_sp > 32.0 or float(d["speed"].max()) > 38.0:
                    continue
                vel_med.append([d.vx.median(), d.vy.median()])
                for row_f, row_vx, row_vy, row_st in zip(d.frame, d.vx, d.vy, st):
                    if row_st and np.isfinite(row_vx) and np.isfinite(row_vy):
                        ref_frames[int(row_f)].append((-float(row_vx), -float(row_vy)))
        if vel_med:
            frames = np.arange(scan["n_frames"])
            if len(ref_frames) >= 10:
                vx_s = pd.Series({fr: float(np.median([v[0] for v in vs])) for fr, vs in ref_frames.items()})
                vy_s = pd.Series({fr: float(np.median([v[1] for v in vs])) for fr, vs in ref_frames.items()})
                vx_full = vx_s.reindex(frames).interpolate(limit_area="inside").ffill().bfill().fillna(0.0).to_numpy()
                vy_full = vy_s.reindex(frames).interpolate(limit_area="inside").ffill().bfill().fillna(0.0).to_numpy()
                if float(np.hypot(np.median(vx_full), np.median(vy_full))) > MOVING_CAMERA_MPS:
                    poses = pd.DataFrame({
                        "a": 0.0,
                        "tx": np.cumsum(vx_full) / eff_fps - vx_full[0] / eff_fps,
                        "ty": np.cumsum(vy_full) / eff_fps - vy_full[0] / eff_fps,
                    }, index=frames)
                    info["camera"], info["ego_motion"] = "moving", "parked_reference"
            else:
                v_host = -np.median(np.array(vel_med), axis=0)
                if np.hypot(*v_host) > MOVING_CAMERA_MPS:
                    poses = pd.DataFrame({"a": 0.0, "tx": v_host[0] * frames / eff_fps, "ty": v_host[1] * frames / eff_fps},
                                         index=frames)
                    info["camera"], info["ego_motion"] = "moving", "parked_reference"
        if poses is None and ego_tids:
            info["camera"] = "moving"
            info["warnings"].append("Host-vehicle motion could not be estimated; speeds are relative to the "
                                    "host vehicle (TTC and distances are still valid).")

    info["ego_speed_known"] = info["ego_motion"] in ("visual_odometry", "parked_reference")

    # Purge screen-pinned cockpit accessories (speedometer/mirror/phone/glove) when camera moves forward
    if info["camera"] == "moving" and info["ego_speed_known"] and poses is not None:
        ego_med_sp = float(np.nanmedian(np.hypot(poses["tx"].diff(), poses["ty"].diff()) * eff_fps))
        if ego_med_sp > 2.8:
            pinned_drop: list[int] = []
            for tid, tr_cand in list(prepared.items()):
                if tid == EGO_TRACK_ID:
                    continue
                _, y2_m, u_m, u_sp, v_sp, net_uv = track_box_stats.get(tid, (0.0, 0.0, 0.0, 999.0, 999.0, 999.0))
                dur_s = float(tr_cand["frame"].max() - tr_cand["frame"].min()) / max(eff_fps, 1.0)
                st_arr = imi_static.get(tid)
                st_frac = float(np.nanmean(st_arr)) if st_arr is not None and len(st_arr) else 0.0
                cam_drv = _smooth_derive(tr_cand, eff_fps)
                cam_sp = float(cam_drv["speed"].median()) if len(cam_drv) else ego_med_sp
                net_world_disp = float(np.hypot(tr_cand["x"].iloc[-1] - tr_cand["x"].iloc[0], tr_cand["y"].iloc[-1] - tr_cand["y"].iloc[0])) if len(tr_cand) >= 2 else 999.0
                low_world_drift = dur_s >= 1.0 and (net_world_disp / max(dur_s * ego_med_sp, 1e-6)) < 0.30
                screen_pinned = (u_sp < 0.08 * w and v_sp < 0.08 * h)
                glued_to_cockpit = (
                    (st_frac >= 0.55 and y2_m >= 0.50 * h and cam_sp < 0.35 * ego_med_sp)
                    or (st_frac >= 0.28 and y2_m >= 0.68 * h and (low_world_drift or cam_sp < 0.35 * ego_med_sp))
                    or (y2_m >= 0.78 * h and low_world_drift and (screen_pinned or net_uv < 0.14 * max(w, h)))
                )
                if glued_to_cockpit:
                    pinned_drop.append(tid)
            for tid in pinned_drop:
                prepared.pop(tid, None)
                imi_static.pop(tid, None)
                imi_values.pop(tid, None)

    # ---- host vehicle as an explicit participant (track 0)
    ego_derived_ref: pd.DataFrame | None = None
    if (info["camera"] == "moving" or ego_tids) and prepared:
        f_min = min(int(tr.frame.min()) for tr in prepared.values())
        f_max = max(int(tr.frame.max()) for tr in prepared.values())
        frames = np.arange(f_min, f_max + 1)
        ax_f, ay_f = float(ego_anchor_frac[0]), float(ego_anchor_frac[1])
        ego_u, ego_v = ax_f * w, ay_f * h
        ex, ey = pixels_to_metres(H, [[ego_u, ego_v]])[0]
        if not (np.isfinite(ex) and np.isfinite(ey)):
            ego_u, ego_v = w * 0.5, h * 0.95
            ex, ey = pixels_to_metres(H, [[ego_u, ego_v]])[0]
        prepared[EGO_TRACK_ID] = pd.DataFrame({
            "frame": frames, "scene_id": str(tracks.scene_id.iloc[0]), "track_id": EGO_TRACK_ID,
            "cls": "ego_vehicle", "u": ego_u, "v": ego_v, "x": ex, "y": ey,
            "x_cam": ex, "y_cam": ey, "x_sigma_m": 0.20, "y_sigma_m": 0.25, "obs_sigma": 0.25,
            "geom_inconsistent": False,
        })
        ego_tr_tmp = prepared[EGO_TRACK_ID].copy()
        if poses is not None:
            ego_tr_tmp["x"], ego_tr_tmp["y"] = _to_world(
                ego_tr_tmp.x.to_numpy(), ego_tr_tmp.y.to_numpy(), ego_tr_tmp.frame.to_numpy(), poses,
            )
        ego_derived_ref = _smooth_derive(ego_tr_tmp, eff_fps).reset_index(drop=True)

    if scan:
        info["ego_motion_confidence"] = scan.get("ego_motion_confidence", 0.85)
        info["camera_stability"] = scan.get("camera_stability", 0.88)

    # the caller states which homography it passed; nothing is assumed to be a calibration
    calib_status = {
        "manual_4pt_homography": "calibrated",
        "auto_vp_pinhole": "auto_calibrated",
        "default_perspective": "default_uncalibrated",
    }.get(info.get("calibration_mode"), "not_stated")
    if info.get("metric_scale") is not None:
        calib_status = "metric_scaled"
    info["calibration_status"] = calib_status
    est_method = (
        f"kalman_rts_vo_fused"
        if info["ego_motion"] == "visual_odometry"
        else (f"kalman_rts_{info['ego_motion']}" if info["ego_motion"] != "none" else "kalman_rts_homography")
    )

    # Range is measured from the camera (the ground point at the bottom centre of the picture), not from the
    # world origin: a moving camera leaves the origin behind, and a calibration may place it anywhere.
    cam_x, cam_y = pixels_to_metres(H, [[0.5 * w, float(h)]])[0]
    if not (np.isfinite(cam_x) and np.isfinite(cam_y)):
        cam_x, cam_y = 0.0, 0.0
    far_tracks = 0

    out = []
    for tid, tr in prepared.items():
        tr = tr.copy()
        if poses is not None:
            tr["x"], tr["y"] = _to_world(tr.x.to_numpy(), tr.y.to_numpy(), tr.frame.to_numpy(), poses)
        derived = _smooth_derive(tr, eff_fps).reset_index(drop=True)
        not_parked_lead = np.zeros(len(derived), dtype=bool)
        if tid != EGO_TRACK_ID and poses is not None and info["camera"] == "moving" and ego_derived_ref is not None:
            derived, not_parked_lead = _refine_moving_camera_lead_kinematics(
                derived, tr, ego_derived_ref, eff_fps,
            )
        st = imi_static.get(tid)
        locked_mask = np.zeros(len(derived), dtype=bool)
        if st is not None and tid != EGO_TRACK_ID:
            imi_v = imi_values.get(tid)
            derived_sp = derived["speed"].to_numpy()
            static = np.nan_to_num(st.astype(float), nan=0.0).astype(bool)
            if poses is not None or info["ego_motion"] == "static_camera":
                strong = (np.nan_to_num(imi_v, nan=np.inf) < IMI_STRONG_PX) & (derived_sp < 2.0 * PARKED_MAX_MPS)
                static = ((static & (derived_sp < PARKED_MAX_MPS)) | strong) & (~not_parked_lead)
            elif info["camera"] == "moving":
                static[:] = False   # camera-frame speeds: zeroing a parked car would break its TTC
            derived, locked = _lock_parked(derived, static, eff_fps, imi=imi_v, imi_thr=imi_thr)
            if locked:
                info["parked_tracks"].append(tid)
                locked_mask = derived["speed"].to_numpy(dtype=float) == 0.0

        derived["motion_regime"] = _classify_motion_regimes(
            derived, tid, locked_mask, poses, ego_derived_ref, info["camera"],
        )
        derived["parked"] = (locked_mask if tid != EGO_TRACK_ID else np.zeros(len(derived), dtype=bool))
        geom_inc = tr["geom_inconsistent"].to_numpy(dtype=bool) if "geom_inconsistent" in tr.columns else False
        rng = np.hypot(derived["x_cam"].to_numpy(dtype=float) - cam_x, derived["y_cam"].to_numpy(dtype=float) - cam_y)
        derived["range_m"] = np.round(rng, 2)
        oor = rng > MAX_RANGE_M
        far_tracks += int(tid != EGO_TRACK_ID and bool(oor.any()))
        pos_conf, vel_conf, validity = compute_measurement_validity(
            derived["pos_sigma_m"].to_numpy(dtype=float),
            derived["vel_sigma_mps"].to_numpy(dtype=float),
            n_obs=len(tr),
            calibration_status=calib_status,
            geometrically_inconsistent=geom_inc,
            out_of_range=oor,
        )
        derived["pos_confidence"] = pos_conf
        derived["vel_confidence"] = vel_conf
        derived["measurement_validity"] = validity
        derived["estimation_method"] = est_method
        derived["calibration_status"] = calib_status
        out.append(derived)

    if not out:
        return pd.DataFrame(columns=TRAJ_COLUMNS + ["motion_regime", "parked"] + UNCERTAINTY_COLUMNS)

    if far_tracks:
        info["warnings"].append(f"{far_tracks} road user(s) were more than {MAX_RANGE_M:.0f} m from the camera for "
                                "part of the clip; those moments were not evaluated for conflicts.")

    traj = pd.concat(out, ignore_index=True)
    traj = _resample_rows(traj, eff_fps, out_hz)
    traj["source"] = "video"
    traj["track_id"] = traj["track_id"].astype(int)
    traj["u"] = traj["u"] + off_x
    traj["v"] = traj["v"] + off_y
    box_cols = [c for c in ("x1", "y1", "x2", "y2") if c in traj.columns]
    for c in box_cols:
        traj[c] = traj[c] + (off_x if c.startswith("x") else off_y)
    if EGO_TRACK_ID in prepared and info["ego_speed_known"]:
        info["ego_speed_kmh"] = round(float(traj.loc[traj.track_id == EGO_TRACK_ID, "speed"].median()) * 3.6, 1)
    extra_cols = [c for c in (["motion_regime", "parked", "range_m"] + UNCERTAINTY_COLUMNS) if c in traj.columns]
    return traj[TRAJ_COLUMNS + box_cols + extra_cols].reset_index(drop=True)


build_trajectories = tracks_to_trajectories
flag_parked_tracks = classify_stationary_tracks

