"""Multi-horizon kinematic, CTRV turn-aware, and lane-constrained trajectory prediction."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _wrap_pi(theta: float) -> float:
    return float((theta + math.pi) % (2.0 * math.pi) - math.pi)


def _point_ahead(lane: np.ndarray, x: float, y: float, lookahead_m: float) -> np.ndarray:
    """Point `lookahead_m` further along the lane than (x, y), carried on straight past the lane's last point."""
    seg = np.diff(lane, axis=0)
    length = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-9)
    frac = np.clip(((np.array([x, y]) - lane[:-1]) * seg).sum(axis=1) / length**2, 0.0, 1.0)
    near = lane[:-1] + frac[:, None] * seg
    i = int(np.argmin(np.hypot(near[:, 0] - x, near[:, 1] - y)))
    start = np.concatenate([[0.0], np.cumsum(length)])
    s = start[i] + frac[i] * length[i] + lookahead_m
    j = int(np.clip(np.searchsorted(start, s, side="right") - 1, 0, len(seg) - 1))
    return lane[j] + seg[j] / length[j] * (s - start[j])


def _extract_xy(state: dict[str, Any] | None) -> tuple[float, float] | None:
    """Return finite (x, y) coordinates from `state`, or None when missing/non-finite."""
    if not isinstance(state, dict) or "x" not in state or "y" not in state:
        return None
    rx, ry = state.get("x"), state.get("y")
    if rx is None or ry is None:
        return None
    try:
        x, y = float(rx), float(ry)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


def predict_single_trajectory(
    state: dict[str, Any],
    *,
    horizon_s: float = 2.0,
    dt_s: float = 0.25,
    mode: str = "kinematic_damped",
    lane_polylines: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Predict future 2D trajectory over `horizon_s` with growing Gaussian uncertainty cones.

    Supported modes:
    - ``constant_velocity``: baseline straight-line CV model.
    - ``kinematic_damped``: CV + exponentially damped braking/acceleration (stops cleanly at v=0).
    - ``ctrv``: constant turn-rate & velocity when significant yaw_rate is present.
    - ``lane_constrained``: kinematic + gentle lateral attraction toward nearest matched lane centerline.
    """
    xy0 = _extract_xy(state)
    if xy0 is None:
        return {
            "model": mode,
            "horizon_s": float(horizon_s),
            "is_prediction": False,
            "points": [],
        }
    x0, y0 = xy0
    vx0 = float(state.get("vx", 0.0))
    vy0 = float(state.get("vy", 0.0))
    spd0 = float(state.get("speed", math.hypot(vx0, vy0)))
    hdg0 = float(state.get("heading", math.atan2(vy0, vx0) if spd0 > 0.2 else 0.0))
    acc0 = float(np.clip(float(state.get("accel", 0.0)), -7.5, 4.0))
    yaw_rate = float(np.clip(float(state.get("yaw_rate", 0.0)), -1.4, 1.4))
    sig_p0 = max(0.15, float(state.get("pos_sigma_m", 0.45)))
    sig_v0 = max(0.15, float(state.get("vel_sigma_mps", 0.40)))

    n_steps = max(1, round(float(horizon_s) / max(float(dt_s), 0.05)))
    pts: list[dict[str, float]] = []

    cx, cy, c_hdg, c_spd = x0, y0, hdg0, max(0.0, spd0)
    used_mode = mode

    # The lane to follow: the nearest one running the same way
    lane = None
    if mode == "lane_constrained" and lane_polylines:
        best_d = 4.5
        for poly in lane_polylines:
            if poly is None or len(poly) < 2:
                continue
            dists = np.hypot(poly[:, 0] - x0, poly[:, 1] - y0)
            idx = min(int(np.argmin(dists)), len(poly) - 2)
            tang = poly[idx + 1] - poly[idx]
            if (
                dists[idx] < best_d
                and np.hypot(*tang) > 0.1
                and abs(_wrap_pi(math.atan2(float(tang[1]), float(tang[0])) - hdg0)) < math.radians(50.0)
            ):
                best_d, lane = float(dists[idx]), np.asarray(poly, dtype=float)
        if lane is None:
            used_mode = "kinematic_damped"

    for k in range(1, n_steps + 1):
        tk = k * dt_s
        if used_mode == "constant_velocity":
            cx = x0 + vx0 * tk
            cy = y0 + vy0 * tk
            vx_k, vy_k = vx0, vy0
        else:
            damp = math.exp(-tk / 1.4)
            a_eff = acc0 * damp if used_mode != "ctrv" else 0.35 * acc0 * damp
            c_spd = max(0.0, c_spd + a_eff * dt_s)
            if used_mode in ("ctrv", "lane_constrained") and abs(yaw_rate) > 0.06 and c_spd > 0.8:
                c_hdg = _wrap_pi(c_hdg + yaw_rate * dt_s * math.exp(-tk / 2.0))
            elif lane is not None and c_spd > 0.8:
                aim = _point_ahead(lane, cx, cy, max(5.0, c_spd))
                to_lane = math.atan2(float(aim[1]) - cy, float(aim[0]) - cx)
                c_hdg = _wrap_pi(c_hdg + 0.25 * _wrap_pi(to_lane - c_hdg))
            vx_k = c_spd * math.cos(c_hdg)
            vy_k = c_spd * math.sin(c_hdg)
            cx += vx_k * dt_s
            cy += vy_k * dt_s

        # Process noise grows quadratically with prediction time (acceleration maneuver uncertainty)
        sigma_t = math.sqrt(sig_p0**2 + (sig_v0 * tk) ** 2 + (0.35 * (tk**2)) ** 2)
        pts.append({
            "t_offset": round(tk, 2),
            "x": round(cx, 3),
            "y": round(cy, 3),
            "vx": round(vx_k, 3),
            "vy": round(vy_k, 3),
            "sigma_m": round(sigma_t, 3),
        })

    return {
        "model": used_mode,
        "horizon_s": float(horizon_s),
        "is_prediction": True,
        "points": pts,
    }


def predict_pair_interaction(
    state_a: dict[str, Any],
    state_b: dict[str, Any],
    *,
    horizon_s: float = 2.0,
    dt_s: float = 0.2,
    collision_radius_m: float = 2.1,
    lane_polylines: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate predicted minimum separation, time-to-closest, collision locus, and encroachment heuristic."""
    xy_a = _extract_xy(state_a)
    xy_b = _extract_xy(state_b)
    if xy_a is None or xy_b is None:
        return {
            "is_prediction": False,
            "min_predicted_dist_m": None,
            "t_min_dist_s": None,
            "predicted_locus_xy": None,
            "combined_sigma_m": None,
            "encroachment_score": None,
            "predicted_conflict_prob": None,
            "score_semantics": "unavailable_missing_coordinates",
            "horizon_s": float(horizon_s),
        }

    mode_a = "lane_constrained" if lane_polylines else ("ctrv" if abs(float(state_a.get("yaw_rate", 0.0))) > 0.1 else "kinematic_damped")
    mode_b = "lane_constrained" if lane_polylines else ("ctrv" if abs(float(state_b.get("yaw_rate", 0.0))) > 0.1 else "kinematic_damped")

    pred_a = predict_single_trajectory(state_a, horizon_s=horizon_s, dt_s=dt_s, mode=mode_a, lane_polylines=lane_polylines)
    pred_b = predict_single_trajectory(state_b, horizon_s=horizon_s, dt_s=dt_s, mode=mode_b, lane_polylines=lane_polylines)

    best_dist = float("inf")
    best_t = float("inf")
    best_locus = (0.0, 0.0)
    best_prob = 0.0
    best_sigma = 0.5

    def now(state: dict[str, Any], xy: tuple[float, float]) -> dict[str, float]:
        return {"t_offset": 0.0, "x": xy[0], "y": xy[1],
                "sigma_m": max(0.15, float(state.get("pos_sigma_m", 0.45)))}

    for pa, pb in zip([now(state_a, xy_a), *pred_a["points"]], [now(state_b, xy_b), *pred_b["points"]]):
        d = math.hypot(pb["x"] - pa["x"], pb["y"] - pa["y"])
        sig = max(0.35, math.hypot(pa["sigma_m"], pb["sigma_m"]))
        clearance = max(0.0, d - collision_radius_m)
        # Gaussian clearance encroachment attenuated over horizon
        p_t = math.exp(-0.5 * (clearance / sig) ** 2) * math.exp(-pa["t_offset"] / 2.8)
        if d < best_dist:
            best_dist = d
            best_t = pa["t_offset"]
            best_locus = (round(0.5 * (pa["x"] + pb["x"]), 2), round(0.5 * (pa["y"] + pb["y"]), 2))
            best_sigma = sig
        best_prob = max(best_prob, p_t)

    score = round(float(np.clip(best_prob, 0.0, 1.0)), 3)
    return {
        "model_a": pred_a["model"],
        "model_b": pred_b["model"],
        "min_predicted_dist_m": round(best_dist, 2) if math.isfinite(best_dist) else None,
        "t_min_dist_s": round(best_t, 2) if math.isfinite(best_t) else None,
        "predicted_locus_xy": list(best_locus),
        "combined_sigma_m": round(best_sigma, 2),
        "encroachment_score": score,
        "predicted_conflict_prob": score,  # uncalibrated heuristic compatibility alias
        "score_semantics": "gaussian_clearance_encroachment_heuristic",
        "horizon_s": float(horizon_s),
        "is_prediction": True,
    }
