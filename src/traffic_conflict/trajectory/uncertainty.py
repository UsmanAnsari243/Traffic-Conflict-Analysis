"""First-class measurement quality, analytical pinhole/size depth fusion, and uncertainty propagation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

MeasurementValidity = Literal[
    "valid",
    "low_confidence",
    "uncalibrated",
    "out_of_range",
    "insufficient_observations",
    "geometrically_inconsistent",
]

VEHICLE_WIDTH_PRIOR_M: dict[str, tuple[float, float]] = {
    "car": (1.80, 0.16),
    "truck": (2.50, 0.25),
    "bus": (2.55, 0.22),
    "motorcycle": (0.80, 0.12),
    "bicycle": (0.65, 0.10),
    "person": (0.55, 0.12),
    "ego_vehicle": (0.85, 0.10),
}

VEHICLE_HEIGHT_PRIOR_M: dict[str, tuple[float, float]] = {
    "car": (1.48, 0.15),
    "truck": (2.95, 0.35),
    "bus": (3.05, 0.30),
    "motorcycle": (1.25, 0.15),
    "bicycle": (1.25, 0.15),
    "person": (1.70, 0.15),
    "ego_vehicle": (1.30, 0.15),
}

VEHICLE_LENGTH_PRIOR_M: dict[str, float] = {
    "car": 4.5,
    "truck": 9.5,
    "bus": 11.5,
    "motorcycle": 2.1,
    "bicycle": 1.75,
    "person": 0.55,
    "ego_vehicle": 4.5,
}

UNCERTAINTY_COLUMNS: list[str] = [
    "pos_sigma_m",
    "x_sigma_m",
    "y_sigma_m",
    "vel_sigma_mps",
    "pos_confidence",
    "vel_confidence",
    "measurement_validity",
    "estimation_method",
    "calibration_status",
]


@dataclass(frozen=True)
class MeasurementEstimate:
    """Structured first-class representation of a physical kinematic measurement and its quality."""

    value: float
    unit: str
    confidence: float
    uncertainty: float
    validity: MeasurementValidity
    estimation_method: str
    calibration_status: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["value"] = float(self.value) if np.isfinite(self.value) else None
        d["confidence"] = float(np.clip(self.confidence, 0.0, 1.0)) if np.isfinite(self.confidence) else 0.0
        d["uncertainty"] = float(self.uncertainty) if np.isfinite(self.uncertainty) else None
        return d


def pinhole_ground_depth_and_sigma(
    v: np.ndarray | float,
    vp_y: float,
    focal_px: float,
    cam_height_m: float,
    sigma_v_px: np.ndarray | float = 1.5,
    sigma_vp_px: float = 2.5,
    sigma_h_m: float = 0.12,
    min_dv_px: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical ground-plane pinhole longitudinal distance Y_gp and 1st-order Jacobian sigma_{Y,gp}.

    Formula:
        Y_gp = (f * h_cam) / (v - v_vp)
        sigma_{Y,gp} = (f * h_cam / (v - v_vp)^2) * sqrt(sigma_v^2 + sigma_vp^2 + ((v - v_vp)/h_cam * sigma_h)^2)
    Notice how sigma_{Y,gp} grows quadratically with distance (Y^2 / (f * h_cam)) and explodes as v -> v_vp.
    """
    v_arr = np.asarray(v, dtype=float)
    f = max(float(focal_px), 50.0)
    h_cam = max(float(cam_height_m), 0.5)
    dv_raw = v_arr - float(vp_y)
    dv = np.maximum(dv_raw, float(min_dv_px))

    y_gp = (f * h_cam) / dv
    sv = np.asarray(sigma_v_px, dtype=float)
    svp = float(sigma_vp_px)
    sh = float(sigma_h_m)

    dY_dv = (f * h_cam) / (dv ** 2)
    radicand = (sv ** 2) + (svp ** 2) + ((dv / h_cam) * sh) ** 2
    sigma_y_gp = dY_dv * np.sqrt(np.maximum(radicand, 1e-9))
    # Inflate uncertainty when pixel row is clamped at or above the horizon margin
    near_horizon = dv_raw < float(min_dv_px)
    if np.any(near_horizon):
        sigma_y_gp = np.where(near_horizon, sigma_y_gp * 3.0 + 10.0, sigma_y_gp)
    return y_gp, sigma_y_gp


def apparent_size_depth_and_sigma(
    box_w_px: np.ndarray | float,
    focal_px: float,
    cls_name: str | np.ndarray | pd.Series = "car",
    box_h_px: np.ndarray | float | None = None,
    sigma_du_px: np.ndarray | float = 2.0,
    clipped: np.ndarray | bool = False,
    heading_rad: np.ndarray | float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apparent physical size depth Y_size = f * span_m / Delta_u_px and its analytical uncertainty.

    Blends the effective physical horizontal span `span_m` between class width `W_class`
    (for frontal/rear aspect ratios `ar = box_w_px / box_h_px <= 1.25`) and class length `L_class`
    (for side-profile aspect ratios `ar >= 2.1`), with optional heading orientation blending,
    and widens relative depth uncertainty on wide/oblique aspect ratios (`ar > 1.45`) so
    side-profile vehicles at intersections are not falsely flagged as `geometrically_inconsistent`.
    """
    du = np.maximum(np.asarray(box_w_px, dtype=float), 2.0)
    f = max(float(focal_px), 50.0)

    if isinstance(cls_name, str):
        c_key = cls_name.lower()
        w_cls_val, sig_w_val = VEHICLE_WIDTH_PRIOR_M.get(c_key, (1.80, 0.20))
        l_cls_val = VEHICLE_LENGTH_PRIOR_M.get(c_key, 4.5)
        w_cls = np.full_like(du, w_cls_val, dtype=float)
        sig_w = np.full_like(du, sig_w_val, dtype=float)
        l_cls = np.full_like(du, l_cls_val, dtype=float)
    else:
        cls_ser = pd.Series(cls_name).astype(str).str.lower()
        w_cls = cls_ser.map(lambda c: VEHICLE_WIDTH_PRIOR_M.get(c, (1.80, 0.20))[0]).to_numpy(dtype=float)
        sig_w = cls_ser.map(lambda c: VEHICLE_WIDTH_PRIOR_M.get(c, (1.80, 0.20))[1]).to_numpy(dtype=float)
        l_cls = cls_ser.map(lambda c: VEHICLE_LENGTH_PRIOR_M.get(c, 4.5)).to_numpy(dtype=float)

    span_m = w_cls.copy()
    ar_mult = np.ones_like(du, dtype=float)
    if box_h_px is not None:
        bh = np.maximum(np.asarray(box_h_px, dtype=float), 1.0)
        ar = du / bh  # width-to-height aspect ratio (<= 1.25 frontal/rear, >= 2.1 side profile)
        alpha = np.clip((ar - 1.25) / (2.1 - 1.25), 0.0, 1.0)
        span_m = (1.0 - alpha) * w_cls + alpha * l_cls
        if heading_rad is not None:
            th = np.asarray(heading_rad, dtype=float)
            proj_span = w_cls * np.abs(np.cos(th)) + l_cls * np.abs(np.sin(th))
            span_m = 0.5 * span_m + 0.5 * np.clip(proj_span, np.minimum(w_cls, l_cls), np.maximum(w_cls, l_cls))
        oblique_or_wide = (ar > 1.45) | (ar < 0.54)
        ar_mult = np.where(oblique_or_wide, 2.2 + 0.6 * alpha, 1.0)
    elif heading_rad is not None:
        th = np.asarray(heading_rad, dtype=float)
        span_m = w_cls * np.abs(np.cos(th)) + l_cls * np.abs(np.sin(th))
        ar_mult = np.full_like(du, 1.5, dtype=float)

    clip_mask = np.asarray(clipped, dtype=bool)
    clip_mult = np.where(clip_mask, 2.75, 1.0)

    y_size = (f * span_m) / du
    s_du = np.asarray(sigma_du_px, dtype=float) * clip_mult
    rel_du = s_du / du
    rel_w = (sig_w * ar_mult) / np.maximum(w_cls, 0.25)
    sigma_y_size = y_size * np.sqrt(rel_du ** 2 + rel_w ** 2)
    return y_size, sigma_y_size


def fuse_ground_and_size_depth(
    y_gp: np.ndarray | float,
    sigma_y_gp: np.ndarray | float,
    y_size: np.ndarray | float,
    sigma_y_size: np.ndarray | float,
    disagreement_z_thresh: float = 3.0,
) -> dict[str, np.ndarray]:
    """Inverse-variance precision-weighted depth fusion between ground-plane and apparent-size depth cues.

    Formulas:
        w_gp = 1 / sigma_{Y,gp}^2
        w_size = 1 / sigma_{Y,size}^2
        Y_fused = (w_gp * Y_gp + w_size * Y_size) / (w_gp + w_size)
        sigma_{Y,fused} = 1 / sqrt(w_gp + w_size)

    When |Y_gp - Y_size| > 3 * sqrt(sigma_{Y,gp}^2 + sigma_{Y,size}^2) (e.g., road pitch bounce or curved slope),
    inflates sigma_{Y,fused} and flags geometrically_inconsistent / low_confidence.
    """
    yg = np.asarray(y_gp, dtype=float)
    sg = np.maximum(np.asarray(sigma_y_gp, dtype=float), 0.10)
    ys = np.asarray(y_size, dtype=float)
    ss = np.maximum(np.asarray(sigma_y_size, dtype=float), 0.15)

    valid_g = np.isfinite(yg) & (yg > 0.0) & np.isfinite(sg)
    valid_s = np.isfinite(ys) & (ys > 0.0) & np.isfinite(ss)

    w_gp = np.where(valid_g, 1.0 / (np.where(valid_g, sg, 1.0) ** 2), 0.0)
    w_size = np.where(valid_s, 1.0 / (np.where(valid_s, ss, 1.0) ** 2), 0.0)
    w_tot = np.maximum(w_gp + w_size, 1e-12)

    yg_safe = np.where(valid_g, yg, np.where(valid_s, ys, 15.0))
    ys_safe = np.where(valid_s, ys, np.where(valid_g, yg, 15.0))

    y_fused = (w_gp * yg_safe + w_size * ys_safe) / w_tot
    y_fused = np.where(valid_g | valid_s, y_fused, 15.0)
    sigma_fused = np.where(valid_g | valid_s, 1.0 / np.sqrt(w_tot), 25.0)

    both_valid = valid_g & valid_s
    diff = np.where(both_valid, np.abs(yg_safe - ys_safe), 0.0)
    sg_safe = np.where(valid_g, sg, 25.0)
    ss_safe = np.where(valid_s, ss, 25.0)
    joint_sigma = np.sqrt(sg_safe ** 2 + ss_safe ** 2)
    z_score = np.where(both_valid, diff / np.maximum(joint_sigma, 1e-6), 0.0)

    inconsistent = (z_score > float(disagreement_z_thresh)) | (~(valid_g | valid_s))
    mild_disagree = (z_score > 2.0) & (~inconsistent) | (valid_g ^ valid_s)

    # Inflate uncertainty proportionally to discrepancy when cues disagree beyond 3-sigma
    inflation = np.where(
        inconsistent,
        np.clip(z_score / float(disagreement_z_thresh), 1.35, 4.0),
        np.where(mild_disagree, 1.15, 1.0),
    )
    sigma_fused = sigma_fused * inflation + np.where(inconsistent, 0.35 * diff, 0.0)

    gp_weight_frac = w_gp / w_tot
    return {
        "y_fused": y_fused,
        "sigma_y_fused": sigma_fused,
        "gp_weight": gp_weight_frac,
        "size_weight": 1.0 - gp_weight_frac,
        "z_disagreement": z_score,
        "geometrically_inconsistent": inconsistent,
        "low_confidence": mild_disagree,
    }


def homography_jacobian_sigma(
    H: np.ndarray,
    uv: np.ndarray,
    sigma_u_px: np.ndarray | float = 1.5,
    sigma_v_px: np.ndarray | float = 1.5,
    sigma_vp_px: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical 2x2 Jacobian J = d(X, Y)/d(u, v) of planar perspective homography H at pixel points uv.

    Returns (sigma_x_m, sigma_y_m) per point by propagating pixel & horizon uncertainty through J * Cov_uv * J^T.
    """
    pts = np.asarray(uv, dtype=float).reshape(-1, 2)
    n = len(pts)
    if n == 0 or H is None or H.shape != (3, 3):
        return np.full(n, 0.5, dtype=float), np.full(n, 0.5, dtype=float)

    u = pts[:, 0]
    v = pts[:, 1]
    h00, h01, h02 = float(H[0, 0]), float(H[0, 1]), float(H[0, 2])
    h10, h11, h12 = float(H[1, 0]), float(H[1, 1]), float(H[1, 2])
    h20, h21, h22 = float(H[2, 0]), float(H[2, 1]), float(H[2, 2])

    nx = h00 * u + h01 * v + h02
    ny = h10 * u + h11 * v + h12
    w = h20 * u + h21 * v + h22
    w_safe = np.where(np.abs(w) < 1e-6, np.where(w >= 0, 1e-6, -1e-6), w)
    w2 = w_safe ** 2

    dx_du = (h00 * w_safe - nx * h20) / w2
    dx_dv = (h01 * w_safe - nx * h21) / w2
    dy_du = (h10 * w_safe - ny * h20) / w2
    dy_dv = (h11 * w_safe - ny * h21) / w2

    su2 = np.asarray(sigma_u_px, dtype=float) ** 2
    sv2 = np.asarray(sigma_v_px, dtype=float) ** 2 + float(sigma_vp_px) ** 2

    sig_x = np.sqrt(np.maximum((dx_du ** 2) * su2 + (dx_dv ** 2) * sv2, 0.01))
    sig_y = np.sqrt(np.maximum((dy_du ** 2) * su2 + (dy_dv ** 2) * sv2, 0.015))
    return np.clip(sig_x, 0.08, 25.0), np.clip(sig_y, 0.10, 35.0)


def compute_measurement_validity(
    pos_sigma_m: np.ndarray,
    vel_sigma_mps: np.ndarray,
    n_obs: int,
    calibration_status: str = "auto_calibrated",
    geometrically_inconsistent: np.ndarray | bool = False,
    out_of_range: np.ndarray | bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (pos_confidence, vel_confidence, measurement_validity) arrays for a trajectory."""
    n = len(pos_sigma_m)
    ps = np.asarray(pos_sigma_m, dtype=float)
    vs = np.asarray(vel_sigma_mps, dtype=float)

    calib_penalty = {
        "calibrated": 1.0,
        "auto_calibrated": 0.92,
        "metric_scaled": 0.85,
        "default_uncalibrated": 0.60,
        "uncalibrated": 0.50,
    }.get(str(calibration_status), 0.78)

    pos_conf = np.clip(calib_penalty * np.exp(-0.35 * np.maximum(ps - 0.18, 0.0)), 0.05, 0.99)
    vel_conf = np.clip(calib_penalty * np.exp(-0.38 * np.maximum(vs - 0.25, 0.0)), 0.05, 0.99)
    if n_obs < 5:
        vel_conf *= 0.65

    inc_arr = np.broadcast_to(np.asarray(geometrically_inconsistent, dtype=bool), (n,))
    oor_arr = np.broadcast_to(np.asarray(out_of_range, dtype=bool), (n,))

    validity = np.full(n, "valid", dtype=object)
    if str(calibration_status) in ("uncalibrated", "default_uncalibrated"):
        validity[:] = "uncalibrated"
    low_c = (pos_conf < 0.45) | (vel_conf < 0.45) | (ps > 3.2) | (vs > 3.5)
    validity = np.where(low_c, "low_confidence", validity)
    validity = np.where(inc_arr, "geometrically_inconsistent", validity)
    validity = np.where(oor_arr, "out_of_range", validity)
    if n_obs < 4:
        validity[:] = "insufficient_observations"

    return np.round(pos_conf, 3), np.round(vel_conf, 3), validity


def summarize_track_measurement(track_df: pd.DataFrame) -> dict[str, MeasurementEstimate]:
    """Build structured MeasurementEstimate summaries for a single track's position and speed."""
    if track_df is None or track_df.empty:
        empty_est = MeasurementEstimate(
            value=0.0,
            unit="m/s",
            confidence=0.0,
            uncertainty=99.0,
            validity="insufficient_observations",
            estimation_method="none",
            calibration_status="uncalibrated",
        )
        return {"position": empty_est, "speed": empty_est}

    spd = float(track_df["speed"].median()) if "speed" in track_df.columns else 0.0
    dist = float(np.hypot(track_df["x"], track_df["y"]).median()) if {"x", "y"} <= set(track_df.columns) else 0.0
    pos_sig = float(track_df["pos_sigma_m"].median()) if "pos_sigma_m" in track_df.columns else 0.5
    vel_sig = float(track_df["vel_sigma_mps"].median()) if "vel_sigma_mps" in track_df.columns else 0.8
    pos_conf = float(track_df["pos_confidence"].median()) if "pos_confidence" in track_df.columns else 0.75
    vel_conf = float(track_df["vel_confidence"].median()) if "vel_confidence" in track_df.columns else 0.75
    val_mode = (
        str(track_df["measurement_validity"].mode().iloc[0])
        if ("measurement_validity" in track_df.columns and len(track_df["measurement_validity"].mode()))
        else "valid"
    )
    est_method = (
        str(track_df["estimation_method"].iloc[0])
        if "estimation_method" in track_df.columns
        else "kalman_rts_homo"
    )
    calib_st = (
        str(track_df["calibration_status"].iloc[0])
        if "calibration_status" in track_df.columns
        else "auto_calibrated"
    )
    return {
        "position": MeasurementEstimate(
            value=dist,
            unit="m",
            confidence=pos_conf,
            uncertainty=pos_sig,
            validity=val_mode,  # type: ignore[arg-type]
            estimation_method=est_method,
            calibration_status=calib_st,
        ),
        "speed": MeasurementEstimate(
            value=spd,
            unit="m/s",
            confidence=vel_conf,
            uncertainty=vel_sig,
            validity=val_mode,  # type: ignore[arg-type]
            estimation_method=est_method,
            calibration_status=calib_st,
        ),
    }
