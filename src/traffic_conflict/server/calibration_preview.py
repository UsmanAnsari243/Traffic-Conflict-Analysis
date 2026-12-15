"""Preview of a manual road calibration: fit, reprojection error and an overlay grid."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from traffic_conflict.trajectory.calibration import (
    fit_homography,
    pixels_to_metres,
    reprojection_error_m,
)


def _compute_calibration_preview(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Validate 4+ point correspondence, fit perspective homography, and project overlays & 5 m world grid."""
    px_raw = payload.get("pixel_pts")
    wd_raw = payload.get("world_pts")
    if not isinstance(px_raw, list) or not isinstance(wd_raw, list) or len(px_raw) < 4 or len(wd_raw) < 4:
        return {"error": "At least 4 pixel_pts and 4 world_pts are required"}, 400
    if len(px_raw) != len(wd_raw):
        return {"error": "pixel_pts and world_pts must have the same length"}, 400

    try:
        px_arr = np.asarray(px_raw, dtype=float)
        wd_arr = np.asarray(wd_raw, dtype=float)
    except (TypeError, ValueError):
        return {"error": "pixel_pts and world_pts must be numeric [x, y] pairs"}, 400

    if px_arr.ndim != 2 or wd_arr.ndim != 2 or px_arr.shape[1] != 2 or wd_arr.shape[1] != 2:
        return {"error": "Each point must have exactly 2 coordinates [x, y]"}, 400
    if not (np.isfinite(px_arr).all() and np.isfinite(wd_arr).all()):
        return {"error": "Calibration points must be finite numbers"}, 400

    H = fit_homography(px_arr, wd_arr)
    if H is None or H.shape != (3, 3) or not np.isfinite(H).all():
        return {"error": "Failed to fit homography from provided points"}, 400
    det = abs(float(np.linalg.det(H)))
    cond = float(np.linalg.cond(H))
    if det < 1e-12 or not math.isfinite(cond) or cond > 1e10:
        return {"error": "Singular or degenerate homography (points may be collinear)"}, 400
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return {"error": "Singular homography matrix"}, 400

    err = float(reprojection_error_m(H, px_arr, wd_arr))
    if not math.isfinite(err):
        return {"error": "Non-finite reprojection error from calibration points"}, 400

    try:
        img_w = max(64, int(payload.get("img_w") or 1280))
        img_h = max(64, int(payload.get("img_h") or 720))
    except (TypeError, ValueError):
        img_w, img_h = 1280, 720

    zone_world: list[list[float]] = []
    zone_raw = payload.get("zone_pts")
    if isinstance(zone_raw, list) and len(zone_raw) >= 3:
        try:
            z_arr = np.asarray(zone_raw, dtype=float)
        except (TypeError, ValueError):
            return {"error": "zone_pts must contain numeric [u, v] pairs"}, 400
        if z_arr.ndim != 2 or z_arr.shape[1] != 2 or not np.isfinite(z_arr).all():
            return {"error": "zone_pts must be Nx2 finite coordinates"}, 400
        z_m = pixels_to_metres(H, z_arr)
        if not np.isfinite(z_m).all():
            return {"error": "Zone polygon projected outside valid ground plane"}, 400
        zone_world = [[round(float(x), 3), round(float(y), 3)] for x, y in z_m]

    tripwires_world: list[dict[str, Any]] = []
    tw_raw = payload.get("tripwires_px")
    if isinstance(tw_raw, list):
        for idx, item in enumerate(tw_raw):
            if isinstance(item, dict):
                p1, p2 = item.get("p1"), item.get("p2")
                name = str(item.get("name") or f"Gate {idx + 1}")
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                p1, p2 = item[0], item[1]
                name = f"Gate {idx + 1}"
            else:
                continue
            try:
                pts = np.asarray([p1[:2], p2[:2]], dtype=float)
            except (TypeError, ValueError, IndexError):
                continue
            if pts.shape != (2, 2) or not np.isfinite(pts).all():
                continue
            pts_m = pixels_to_metres(H, pts)
            if np.isfinite(pts_m).all():
                tripwires_world.append({
                    "name": name,
                    "p1": [round(float(pts_m[0, 0]), 3), round(float(pts_m[0, 1]), 3)],
                    "p2": [round(float(pts_m[1, 0]), 3), round(float(pts_m[1, 1]), 3)],
                })

    step = 5.0
    wx_min, wy_min = float(wd_arr[:, 0].min()), float(wd_arr[:, 1].min())
    wx_max, wy_max = float(wd_arr[:, 0].max()), float(wd_arr[:, 1].max())
    span = max(wx_max - wx_min, wy_max - wy_min, step)
    while span / step > 16:
        step *= 2.0
    gx_lo = math.floor(wx_min / step) * step
    gx_hi = math.ceil(wx_max / step) * step
    gy_lo = math.floor(wy_min / step) * step
    gy_hi = math.ceil(wy_max / step) * step

    cx_w, cy_w = float(wd_arr[:, 0].mean()), float(wd_arr[:, 1].mean())
    w_ref = float((H_inv @ np.array([cx_w, cy_w, 1.0]))[2])
    w_sign = 1.0 if w_ref >= 0 else -1.0

    def _project_world_segment(x0: float, y0: float, x1: float, y1: float) -> list[list[float]] | None:
        ts = np.linspace(0.0, 1.0, 17)
        xs = x0 + ts * (x1 - x0)
        ys = y0 + ts * (y1 - y0)
        pts_h = np.column_stack([xs, ys, np.ones(len(ts))])
        hom = (H_inv @ pts_h.T).T
        valid = (hom[:, 2] * w_sign) > 1e-5
        if int(valid.sum()) < 2:
            return None
        uv = hom[valid, :2] / hom[valid, 2:3]
        in_bounds = (
            np.isfinite(uv).all(axis=1)
            & (uv[:, 0] >= -0.5 * img_w) & (uv[:, 0] <= 1.5 * img_w)
            & (uv[:, 1] >= -0.5 * img_h) & (uv[:, 1] <= 1.5 * img_h)
        )
        uv_ok = uv[in_bounds]
        if len(uv_ok) < 2:
            return None
        return [
            [round(float(uv_ok[0, 0]), 1), round(float(uv_ok[0, 1]), 1)],
            [round(float(uv_ok[-1, 0]), 1), round(float(uv_ok[-1, 1]), 1)],
        ]

    grid_lines: list[dict[str, Any]] = []
    n_x = round((gx_hi - gx_lo) / step) + 1
    for ix in range(n_x):
        gx = gx_lo + ix * step
        seg = _project_world_segment(gx, gy_lo, gx, gy_hi)
        if seg is not None:
            grid_lines.append({"axis": "x", "value_m": round(gx, 2), "p1": seg[0], "p2": seg[1]})
    n_y = round((gy_hi - gy_lo) / step) + 1
    for iy in range(n_y):
        gy = gy_lo + iy * step
        seg = _project_world_segment(gx_lo, gy, gx_hi, gy)
        if seg is not None:
            grid_lines.append({"axis": "y", "value_m": round(gy, 2), "p1": seg[0], "p2": seg[1]})

    return {
        "ok": True,
        "homography": [[round(float(c), 8) for c in row] for row in H],
        "reprojection_error_m": round(err, 4),
        "zone_world": zone_world,
        "tripwires": tripwires_world,
        "grid_lines": grid_lines,
        "grid_spacing_m": step,
        "img_w": img_w,
        "img_h": img_h,
    }, 200
