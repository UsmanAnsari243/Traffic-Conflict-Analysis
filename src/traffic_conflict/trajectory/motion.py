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
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from ..utils.io import EGO_TRACK_ID, TRAJ_COLUMNS
from .calibration import (
    derotate_points,
    homography_horizon_y,
    pixels_to_metres,
)
from .odometry import (
    MAX_SPEED_MPS,
    ODOMETRY_HZ,  # noqa: F401
    ROAD_ROI,  # noqa: F401
    _chain_poses,
    _check_planar_consistency,  # noqa: F401
    _detect_frame_times,  # noqa: F401
    _grid_road_features,  # noqa: F401
    _interval_dt,
    _reject_outlier_motions,
    _retime,
    _rigid_2d,  # noqa: F401
    frame_times,  # noqa: F401
    scan_video_motion,
)
from .uncertainty import (
    UNCERTAINTY_COLUMNS,
    apparent_size_depth_and_sigma,
    compute_measurement_validity,
    fuse_ground_and_size_depth,
    homography_jacobian_sigma,
)

HORIZON_FRAC = 0.36        # top calibrated row of default_homography: above it, metres are extrapolated
LEGACY_CLAMP_FRAC = 0.35   # used only when frame size is unknown (calibrated CLI path)
IMI_THRESH_PX = 0.8        # px/frame (never lower; scaled up for frames wider than 1280 px)
PARKED_MAX_MPS = 2.0       # an IMI-static vehicle must also be slow on the ground to be locked to 0 ...
IMI_STRONG_PX = 0.3        # ... unless it is clearly glued to its background (then ground speed is just odometry noise)
MIN_PARKED_S = 0.6
MAX_RANGE_M = 120.0        # beyond this distance from the camera a ground-plane pixel is too coarse to measure
MOVING_CAMERA_MPS = 1.0    # median host speed above this -> moving camera
MIN_TRACK_S = 0.5          # shorter tracks are detector flicker
MIN_COVERAGE = 0.5         # ... or tracks detected on fewer than half the frames of their span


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
    for a, b in pairwise(edges):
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
            for a, b in pairwise(run_edges):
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


def _has_reversing_ego(v_fwd: np.ndarray) -> bool:
    """Return True if host vehicle reverses (median < -1 m/s or >= 2 consecutive frames < -1 m/s)."""
    arr = np.asarray(v_fwd, dtype=float)
    fin = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return False
    if float(np.median(fin)) < -1.0:
        return True
    rev = np.isfinite(arr) & (arr < -1.0)
    return bool(len(rev) >= 2 and np.any(rev[:-1] & rev[1:]))


def _refine_moving_camera_lead_kinematics(
    derived: pd.DataFrame,
    tr_cam: pd.DataFrame,
    ego_derived: pd.DataFrame | None,
    fps: float,
    *,
    poses: pd.DataFrame | None = None,
    info: dict | None = None,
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

    if not {"frame", "vx", "vy"}.issubset(ego_derived.columns):
        return derived, not_parked

    ego_idx = ego_derived.set_index("frame")
    fr = derived["frame"].to_numpy()
    ego_sub = ego_idx.reindex(fr).ffill().bfill()
    vx_ego = ego_sub["vx"].to_numpy(dtype=float)
    vy_ego = ego_sub["vy"].to_numpy(dtype=float)

    if poses is not None and "a" in poses.columns:
        a_ego = poses.reindex(fr).ffill().bfill()["a"].to_numpy(dtype=float)
        v_ego_fwd = vx_ego * (-np.sin(a_ego)) + vy_ego * np.cos(a_ego)
    else:
        v_ego_fwd = vy_ego
    if _has_reversing_ego(v_ego_fwd):
        if info is not None:
            info["ego_reversing"] = True
        return derived, not_parked

    if not {"vx", "vy", "speed", "heading"}.issubset(derived.columns):
        return derived, not_parked

    sp_ego = ego_sub["speed"].to_numpy(dtype=float) if "speed" in ego_sub.columns else np.hypot(vx_ego, vy_ego)
    hd_ego = ego_sub["heading"].to_numpy(dtype=float) if "heading" in ego_sub.columns else np.arctan2(vy_ego, vx_ego)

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
        except Exception as exc:   # noqa: BLE001 — odometry is an enhancement: never lose the analysis over it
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
        eff_min_s = min(min_seconds, 0.25) if (len(tr) >= max(5, round(0.25 * eff_fps)) and med_conf >= 0.35 and near_foreground) else min_seconds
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
                _, y2_m, _, u_sp, v_sp, net_uv = track_box_stats.get(tid, (0.0, 0.0, 0.0, 999.0, 999.0, 999.0))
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
        if poses is not None and info["camera"] == "moving" and len(ego_derived_ref):
            a_ego = poses.reindex(ego_derived_ref["frame"].to_numpy()).ffill().bfill()["a"].to_numpy(dtype=float)
            v_ego_fwd = ego_derived_ref["vx"].to_numpy(dtype=float) * (-np.sin(a_ego)) + ego_derived_ref["vy"].to_numpy(dtype=float) * np.cos(a_ego)
            if _has_reversing_ego(v_ego_fwd):
                info["ego_reversing"] = True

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
        "kalman_rts_vo_fused"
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
                derived, tr, ego_derived_ref, eff_fps, poses=poses, info=info,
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
