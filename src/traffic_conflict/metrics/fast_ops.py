"""Accelerated vectorized Surrogate Safety Measure (SSM) and pairwise feature kernels.

Tier-1 uses contiguous NumPy array kernels to eliminate per-column pandas Series
and ArrowString boxing overhead. When an optional compiled ``tca_native`` PyO3/Rust
extension is present, supported kernels dispatch to ``tca_native`` with an automatic
``ImportError`` fallback to the NumPy/Python implementation.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..tracking.tracker import CLASS_DIMENSIONS_M

try:
    import tca_native  # type: ignore[import-not-found]
except ImportError:
    tca_native = None  # type: ignore[assignment]

NATIVE_AVAILABLE: bool = tca_native is not None

_VRU_CLASSES = frozenset({"person", "bicycle", "motorcycle"})
_DEFAULT_DIMS = (4.5, 1.8)


def has_native_extension() -> bool:
    """Return True when the optional compiled ``tca_native`` extension is loaded."""
    return tca_native is not None


def _native_callable(name: str):
    ext = tca_native
    if ext is None:
        return None
    return getattr(ext, name, None)


# ---------------------------------------------------------------------------
# Pure-Python scalar/loop reference implementations (for parity & benchmarks)
# ---------------------------------------------------------------------------

def ref_ttc_2d(
    dx: list[float] | np.ndarray,
    dy: list[float] | np.ndarray,
    dvx: list[float] | np.ndarray,
    dvy: list[float] | np.ndarray,
    radius: float | list[float] | np.ndarray = 2.5,
) -> list[float]:
    """Pure-Python reference loop for 2D circular-footprint TTC."""
    n = len(dx)
    is_scalar_r = isinstance(radius, (int, float))
    out: list[float] = [math.inf] * n
    for i in range(n):
        rx = float(dx[i])
        ry = float(dy[i])
        vx = float(dvx[i])
        vy = float(dvy[i])
        rad = float(radius if is_scalar_r else radius[i])
        a = vx * vx + vy * vy
        b = 2.0 * (rx * vx + ry * vy)
        r2 = rx * rx + ry * ry
        c = r2 - rad * rad
        if c <= 0.0 and (b <= 0.0 or r2 <= (0.85 * rad) ** 2):
            out[i] = 0.0
            continue
        disc = b * b - 4.0 * a * c
        if disc >= 0.0 and a > 1e-9:
            t = (-b - math.sqrt(disc)) / (2.0 * a)
            if t >= 0.0:
                out[i] = t
    return out


def _ref_ttc_obb_single(
    dx_i: float,
    dy_i: float,
    dvx_i: float,
    dvy_i: float,
    ha_i: float,
    hb_i: float,
    la_i: float,
    wa_i: float,
    lb_i: float,
    wb_i: float,
    sig_i: float | None,
    sep_i: bool,
) -> float:
    if sep_i:
        return math.inf
    ca = math.cos(ha_i)
    sa = math.sin(ha_i)
    d_lon = dx_i * ca + dy_i * sa
    d_lat = -dx_i * sa + dy_i * ca
    v_lon = dvx_i * ca + dvy_i * sa
    v_lat = -dvx_i * sa + dvy_i * ca
    dtheta = hb_i - ha_i
    cd = abs(math.cos(dtheta))
    sd = abs(math.sin(dtheta))
    rx = max(0.5 * (la_i + abs(lb_i) * cd + abs(wb_i) * sd), 0.5)
    ry = max(0.5 * (wa_i + abs(lb_i) * sd + abs(wb_i) * cd), 0.4)
    nx = d_lon / rx
    ny = d_lat / ry
    nvx = v_lon / rx
    nvy = v_lat / ry
    a = nvx * nvx + nvy * nvy
    b = 2.0 * (nx * nvx + ny * nvy)
    c = nx * nx + ny * ny - 1.0
    dist_center = math.hypot(dx_i, dy_i)
    min_core = 0.5 * (wa_i + wb_i)
    valid_overlap = (c <= 0.0) and ((b < 0.0) or (dist_center <= min_core))
    if sig_i is not None and (sig_i > 1.8) and (dist_center > min_core * 1.05) and (c > -0.45):
        valid_overlap = False
    if valid_overlap:
        return 0.0
    disc = b * b - 4.0 * a * c
    if disc >= 0.0 and a > 1e-9:
        t = (-b - math.sqrt(disc)) / (2.0 * a)
        if t >= 0.0:
            return t
    return math.inf


def ref_ttc_obb_2d(
    dx,
    dy,
    dvx,
    dvy,
    heading_a,
    heading_b,
    len_a=4.5,
    wid_a=1.8,
    len_b=4.5,
    wid_b=1.8,
    dist_sigma_m=None,
    carriageway_separated=None,
) -> list[float]:
    """Pure-Python reference loop for symmetric oriented bounding box TTC."""
    n = len(dx)
    s_la = isinstance(len_a, (int, float))
    s_wa = isinstance(wid_a, (int, float))
    s_lb = isinstance(len_b, (int, float))
    s_wb = isinstance(wid_b, (int, float))
    s_sig = dist_sigma_m is None or isinstance(dist_sigma_m, (int, float))
    s_sep = carriageway_separated is None or isinstance(carriageway_separated, (bool, np.bool_))
    out: list[float] = [math.inf] * n
    for i in range(n):
        dxi, dyi = float(dx[i]), float(dy[i])
        dvxi, dvyi = float(dvx[i]), float(dvy[i])
        hai, hbi = float(heading_a[i]), float(heading_b[i])
        lai = float(len_a if s_la else len_a[i])
        wai = float(wid_a if s_wa else wid_a[i])
        lbi = float(len_b if s_lb else len_b[i])
        wbi = float(wid_b if s_wb else wid_b[i])
        sigi = None if dist_sigma_m is None else float(dist_sigma_m if s_sig else dist_sigma_m[i])
        sepi = False if carriageway_separated is None else bool(
            carriageway_separated if s_sep else carriageway_separated[i]
        )
        t1 = _ref_ttc_obb_single(dxi, dyi, dvxi, dvyi, hai, hbi, lai, wai, lbi, wbi, sigi, sepi)
        t2 = _ref_ttc_obb_single(-dxi, -dyi, -dvxi, -dvyi, hbi, hai, lbi, wbi, lai, wai, sigi, sepi)
        out[i] = min(t2, t1)
    return out


def ref_mttc_2d(
    distance,
    closing_speed,
    rel_accel,
    ttc_2d_val,
    miss_distance,
    radius=2.5,
    dist_sigma_m=None,
    carriageway_separated=None,
) -> list[float]:
    """Pure-Python reference loop for Modified TTC (MTTC)."""
    n = len(distance)
    s_rad = isinstance(radius, (int, float))
    s_sig = dist_sigma_m is None or isinstance(dist_sigma_m, (int, float))
    s_sep = carriageway_separated is None or isinstance(carriageway_separated, (bool, np.bool_))
    out: list[float] = [math.inf] * n
    for i in range(n):
        dist = float(distance[i])
        vc = float(closing_speed[i])
        ac = float(rel_accel[i])
        t2d = float(ttc_2d_val[i])
        miss = float(miss_distance[i])
        rad = float(radius if s_rad else radius[i])
        sepi = False if carriageway_separated is None else bool(
            carriageway_separated if s_sep else carriageway_separated[i]
        )
        on_corridor = (math.isfinite(t2d) or (miss < rad * 1.25 and vc > 0.5)) and (not sepi)
        if not on_corridor:
            continue
        d_eff = max(dist - rad, 0.0)
        valid_zero = (d_eff <= 0.0) and ((vc > 0.0) or (t2d == 0.0))
        if valid_zero and dist_sigma_m is not None:
            sigi = float(dist_sigma_m if s_sig else dist_sigma_m[i])
            if sigi > 1.8 and dist > rad * 0.85:
                valid_zero = False
        if valid_zero:
            out[i] = 0.0
            continue
        if abs(ac) < 1e-3:
            out[i] = d_eff / max(vc, 0.1) if vc > 0.1 else math.inf
        else:
            disc = vc * vc + 2.0 * ac * d_eff
            if disc < 0.0:
                out[i] = math.inf
            else:
                sq = math.sqrt(disc)
                t1 = (-vc + sq) / ac
                t2 = (-vc - sq) / ac
                if t1 >= 0.0 and (t2 < 0.0 or t1 <= t2):
                    out[i] = t1
                elif t2 >= 0.0:
                    out[i] = t2
                else:
                    out[i] = math.inf
    return out


def ref_drac_2d(distance, closing_speed, ttc_2d_val, miss_distance, radius=2.5) -> list[float]:
    """Pure-Python reference loop for DRAC."""
    n = len(distance)
    s_rad = isinstance(radius, (int, float))
    out: list[float] = [0.0] * n
    for i in range(n):
        dist = float(distance[i])
        vc = float(closing_speed[i])
        t2d = float(ttc_2d_val[i])
        miss = float(miss_distance[i])
        rad = float(radius if s_rad else radius[i])
        if (math.isfinite(t2d) or miss < rad * 1.35) and vc > 0.2:
            d_eff = max(dist - rad, 0.25)
            out[i] = (vc * vc) / (2.0 * d_eff)
    return out


def ref_psd_2d(distance, closing_speed, radius=2.5, decel_mps2: float = 3.4) -> list[float]:
    """Pure-Python reference loop for PSD."""
    n = len(distance)
    s_rad = isinstance(radius, (int, float))
    denom_d = 2.0 * max(float(decel_mps2), 0.5)
    out: list[float] = [99.0] * n
    for i in range(n):
        dist = float(distance[i])
        vc = max(float(closing_speed[i]), 0.0)
        rad = float(radius if s_rad else radius[i])
        if vc > 0.5:
            d_avail = max(dist - rad, 0.1)
            d_stop = (vc * vc) / denom_d
            raw = d_avail / max(d_stop, 0.2)
            out[i] = round(min(max(raw, 0.0), 99.0), 3)
    return out


def ref_collision_probability_2d(
    ttc_2d_val, miss_distance, t_closest, closing_speed, radius=2.5, sigma_lat: float = 0.85
) -> list[float]:
    """Pure-Python reference loop for continuous 2D collision probability."""
    n = len(ttc_2d_val)
    s_rad = isinstance(radius, (int, float))
    sig = max(float(sigma_lat), 1e-3)
    out: list[float] = [0.0] * n
    for i in range(n):
        t2d = float(ttc_2d_val[i])
        if t2d == 0.0:
            out[i] = 1.0
            continue
        vc = float(closing_speed[i])
        if vc <= 0.2:
            continue
        miss = float(miss_distance[i])
        tc = float(t_closest[i])
        rad = float(radius if s_rad else radius[i])
        clearance = max(miss - rad, 0.0)
        p_lat = math.exp(-0.5 * (clearance / sig) ** 2)
        t_eff = t2d if math.isfinite(t2d) else (tc if vc > 0.5 else math.inf)
        p_time = math.exp(-max(t_eff, 0.0) / 2.2) if math.isfinite(t_eff) else 0.0
        out[i] = min(max(p_lat * p_time, 0.0), 1.0)
    return out


def ref_future_min_ttc(
    gid: np.ndarray | list[int],
    t_arr: np.ndarray | list[float],
    ttc_arr: np.ndarray | list[float],
    n_steps: int,
    horizon_s: float,
) -> list[float]:
    """Pure-Python reference loop for forward-horizon minimum TTC."""
    m = len(ttc_arr)
    fut = [math.inf] * m
    if m <= 1 or n_steps < 1:
        return fut
    tol = float(horizon_s) + 1e-6
    for i in range(m - 1):
        gi = gid[i]
        ti = float(t_arr[i])
        best = math.inf
        limit = min(m, i + n_steps + 1)
        for j in range(i + 1, limit):
            if gid[j] != gi:
                break
            if float(t_arr[j]) - ti <= tol:
                val = float(ttc_arr[j])
                best = min(best, val)
        fut[i] = best
    return fut


# ---------------------------------------------------------------------------
# Tier-1 Accelerated Vectorized Kernels (with optional tca_native dispatch)
# ---------------------------------------------------------------------------

def ttc_2d_vec(dx, dy, dvx, dvy, radius=2.5) -> np.ndarray:
    """Vectorized 2D circular-footprint TTC with optional ``tca_native`` dispatch."""
    fn = _native_callable("ttc_2d")
    if fn is not None and np.ndim(dx) > 0:
        return np.asarray(
            fn(
                np.ascontiguousarray(dx, dtype=np.float64),
                np.ascontiguousarray(dy, dtype=np.float64),
                np.ascontiguousarray(dvx, dtype=np.float64),
                np.ascontiguousarray(dvy, dtype=np.float64),
                np.broadcast_to(np.asarray(radius, dtype=np.float64), np.shape(dx)).copy(),
            ),
            dtype=np.float64,
        )

    dx_a = np.asarray(dx, dtype=np.float64)
    dy_a = np.asarray(dy, dtype=np.float64)
    dvx_a = np.asarray(dvx, dtype=np.float64)
    dvy_a = np.asarray(dvy, dtype=np.float64)
    rad = np.asarray(radius, dtype=np.float64)

    a = dvx_a * dvx_a + dvy_a * dvy_a
    b = 2.0 * (dx_a * dvx_a + dy_a * dvy_a)
    r2 = dx_a * dx_a + dy_a * dy_a
    c = r2 - rad * rad
    disc = b * b - 4.0 * a * c
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (-b - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * a)
    ttc = np.where((disc >= 0.0) & (a > 1e-9) & (t >= 0.0), t, np.inf)
    deep_or_closing = (c <= 0.0) & ((b <= 0.0) | (r2 <= (0.85 * rad) ** 2))
    return np.where(deep_or_closing, 0.0, ttc)


def ttc_obb_2d_vec(
    dx,
    dy,
    dvx,
    dvy,
    heading_a,
    heading_b,
    len_a=4.5,
    wid_a=1.8,
    len_b=4.5,
    wid_b=1.8,
    dist_sigma_m=None,
    carriageway_separated=None,
) -> np.ndarray:
    """Symmetric oriented-bounding-box 2D TTC evaluated in both frames in one pass."""
    fn = _native_callable("ttc_obb_2d")
    if fn is not None and np.ndim(dx) > 0:
        shape = np.shape(dx)
        sig_arg = (
            None
            if dist_sigma_m is None
            else np.ascontiguousarray(np.broadcast_to(np.asarray(dist_sigma_m, dtype=np.float64), shape))
        )
        sep_arg = (
            None
            if carriageway_separated is None
            else np.ascontiguousarray(np.broadcast_to(np.asarray(carriageway_separated, dtype=bool), shape))
        )
        return np.asarray(
            fn(
                np.ascontiguousarray(dx, dtype=np.float64),
                np.ascontiguousarray(dy, dtype=np.float64),
                np.ascontiguousarray(dvx, dtype=np.float64),
                np.ascontiguousarray(dvy, dtype=np.float64),
                np.ascontiguousarray(heading_a, dtype=np.float64),
                np.ascontiguousarray(heading_b, dtype=np.float64),
                np.ascontiguousarray(np.broadcast_to(np.asarray(len_a, dtype=np.float64), shape)),
                np.ascontiguousarray(np.broadcast_to(np.asarray(wid_a, dtype=np.float64), shape)),
                np.ascontiguousarray(np.broadcast_to(np.asarray(len_b, dtype=np.float64), shape)),
                np.ascontiguousarray(np.broadcast_to(np.asarray(wid_b, dtype=np.float64), shape)),
                sig_arg,
                sep_arg,
            ),
            dtype=np.float64,
        )

    dx_a = np.asarray(dx, dtype=np.float64)
    dy_a = np.asarray(dy, dtype=np.float64)
    dvx_a = np.asarray(dvx, dtype=np.float64)
    dvy_a = np.asarray(dvy, dtype=np.float64)
    ha = np.asarray(heading_a, dtype=np.float64)
    hb = np.asarray(heading_b, dtype=np.float64)
    la = np.asarray(len_a, dtype=np.float64)
    wa = np.asarray(wid_a, dtype=np.float64)
    lb = np.asarray(len_b, dtype=np.float64)
    wb = np.asarray(wid_b, dtype=np.float64)

    ca, sa = np.cos(ha), np.sin(ha)
    cb, sb = np.cos(hb), np.sin(hb)
    dtheta = hb - ha
    cd = np.abs(np.cos(dtheta))
    sd = np.abs(np.sin(dtheta))

    dist_center = np.hypot(dx_a, dy_a)
    min_core = 0.5 * (wa + wb)

    if dist_sigma_m is not None:
        sig = np.asarray(dist_sigma_m, dtype=np.float64)
        unc_base = (sig > 1.8) & (dist_center > min_core * 1.05)
    else:
        unc_base = None

    sep = np.asarray(carriageway_separated, dtype=bool) if carriageway_separated is not None else None

    # Frame A
    d_lon_a = dx_a * ca + dy_a * sa
    d_lat_a = -dx_a * sa + dy_a * ca
    v_lon_a = dvx_a * ca + dvy_a * sa
    v_lat_a = -dvx_a * sa + dvy_a * ca
    rx_a = np.maximum(0.5 * (la + np.abs(lb) * cd + np.abs(wb) * sd), 0.5)
    ry_a = np.maximum(0.5 * (wa + np.abs(lb) * sd + np.abs(wb) * cd), 0.4)
    nx_a, ny_a = d_lon_a / rx_a, d_lat_a / ry_a
    nvx_a, nvy_a = v_lon_a / rx_a, v_lat_a / ry_a
    a_a = nvx_a * nvx_a + nvy_a * nvy_a
    b_a = 2.0 * (nx_a * nvx_a + ny_a * nvy_a)
    c_a = nx_a * nx_a + ny_a * ny_a - 1.0
    disc_a = b_a * b_a - 4.0 * a_a * c_a
    with np.errstate(divide="ignore", invalid="ignore"):
        t_a = (-b_a - np.sqrt(np.maximum(disc_a, 0.0))) / (2.0 * a_a)
    ttc_a = np.where((disc_a >= 0.0) & (a_a > 1e-9) & (t_a >= 0.0), t_a, np.inf)
    ov_a = (c_a <= 0.0) & ((b_a < 0.0) | (dist_center <= min_core))
    if unc_base is not None:
        ov_a = ov_a & ~(unc_base & (c_a > -0.45))

    # Frame B (negating dx/dy/dvx/dvy leaves quadratic a, b, c invariant)
    d_lon_b = dx_a * cb + dy_a * sb
    d_lat_b = -dx_a * sb + dy_a * cb
    v_lon_b = dvx_a * cb + dvy_a * sb
    v_lat_b = -dvx_a * sb + dvy_a * cb
    rx_b = np.maximum(0.5 * (lb + np.abs(la) * cd + np.abs(wa) * sd), 0.5)
    ry_b = np.maximum(0.5 * (wb + np.abs(la) * sd + np.abs(wa) * cd), 0.4)
    nx_b, ny_b = d_lon_b / rx_b, d_lat_b / ry_b
    nvx_b, nvy_b = v_lon_b / rx_b, v_lat_b / ry_b
    a_b = nvx_b * nvx_b + nvy_b * nvy_b
    b_b = 2.0 * (nx_b * nvx_b + ny_b * nvy_b)
    c_b = nx_b * nx_b + ny_b * ny_b - 1.0
    disc_b = b_b * b_b - 4.0 * a_b * c_b
    with np.errstate(divide="ignore", invalid="ignore"):
        t_b = (-b_b - np.sqrt(np.maximum(disc_b, 0.0))) / (2.0 * a_b)
    ttc_b = np.where((disc_b >= 0.0) & (a_b > 1e-9) & (t_b >= 0.0), t_b, np.inf)
    ov_b = (c_b <= 0.0) & ((b_b < 0.0) | (dist_center <= min_core))
    if unc_base is not None:
        ov_b = ov_b & ~(unc_base & (c_b > -0.45))

    ttc = np.minimum(ttc_a, ttc_b)
    valid_overlap = ov_a | ov_b
    if sep is not None:
        valid_overlap = valid_overlap & (~sep)
        ttc = np.where(sep, np.inf, ttc)
    return np.where(valid_overlap, 0.0, ttc)


def mttc_2d_vec(
    distance,
    closing_speed,
    rel_accel,
    ttc_2d_val,
    miss_distance,
    radius=2.5,
    dist_sigma_m=None,
    carriageway_separated=None,
) -> np.ndarray:
    """Vectorized Modified Time-to-Collision (MTTC)."""
    dist = np.asarray(distance, dtype=np.float64)
    v_close = np.asarray(closing_speed, dtype=np.float64)
    a_close = np.asarray(rel_accel, dtype=np.float64)
    t2d = np.asarray(ttc_2d_val, dtype=np.float64)
    miss = np.asarray(miss_distance, dtype=np.float64)
    rad = np.asarray(radius, dtype=np.float64)

    d_eff = np.maximum(dist - rad, 0.0)
    on_corridor = np.isfinite(t2d) | ((miss < rad * 1.25) & (v_close > 0.5))
    if carriageway_separated is not None:
        on_corridor = on_corridor & (~np.asarray(carriageway_separated, dtype=bool))

    disc = v_close * v_close + 2.0 * a_close * d_eff
    with np.errstate(divide="ignore", invalid="ignore"):
        sq = np.sqrt(np.maximum(disc, 0.0))
        t1 = (-v_close + sq) / a_close
        t2 = (-v_close - sq) / a_close
    t_quad = np.where((t1 >= 0.0) & ((t2 < 0.0) | (t1 <= t2)), t1, np.where(t2 >= 0.0, t2, np.inf))
    t_lin = np.where(v_close > 0.1, d_eff / np.maximum(v_close, 0.1), np.inf)
    mttc = np.where(np.abs(a_close) < 1e-3, t_lin, np.where(disc >= 0.0, t_quad, np.inf))

    valid_zero = (d_eff <= 0.0) & ((v_close > 0.0) | (t2d == 0.0))
    if dist_sigma_m is not None:
        sig = np.asarray(dist_sigma_m, dtype=np.float64)
        valid_zero = valid_zero & ~((sig > 1.8) & (dist > rad * 0.85))
    mttc = np.where(valid_zero, 0.0, mttc)
    return np.where(on_corridor, mttc, np.inf)


def drac_2d_vec(distance, closing_speed, ttc_2d_val, miss_distance, radius=2.5) -> np.ndarray:
    """Vectorized Deceleration Rate to Avoid a Crash (DRAC)."""
    fn = _native_callable("drac_2d")
    if fn is not None and np.ndim(distance) > 0:
        return np.asarray(
            fn(
                np.ascontiguousarray(distance, dtype=np.float64),
                np.ascontiguousarray(closing_speed, dtype=np.float64),
                np.ascontiguousarray(ttc_2d_val, dtype=np.float64),
                np.ascontiguousarray(miss_distance, dtype=np.float64),
                np.ascontiguousarray(np.broadcast_to(np.asarray(radius, dtype=np.float64), np.shape(distance))),
            ),
            dtype=np.float64,
        )

    dist = np.asarray(distance, dtype=np.float64)
    v_close = np.asarray(closing_speed, dtype=np.float64)
    t2d = np.asarray(ttc_2d_val, dtype=np.float64)
    miss = np.asarray(miss_distance, dtype=np.float64)
    rad = np.asarray(radius, dtype=np.float64)

    d_eff = np.maximum(dist - rad, 0.25)
    on_corridor = np.isfinite(t2d) | (miss < rad * 1.35)
    vc_pos = np.maximum(v_close, 0.0)
    raw = (vc_pos * vc_pos) / (2.0 * d_eff)
    return np.where(on_corridor & (v_close > 0.2), raw, 0.0)


def psd_2d_vec(distance, closing_speed, radius=2.5, decel_mps2: float = 3.4) -> np.ndarray:
    """Vectorized Proportion of Stopping Distance (PSD)."""
    fn = _native_callable("psd_2d")
    if fn is not None and np.ndim(distance) > 0:
        return np.asarray(
            fn(
                np.ascontiguousarray(distance, dtype=np.float64),
                np.ascontiguousarray(closing_speed, dtype=np.float64),
                np.ascontiguousarray(np.broadcast_to(np.asarray(radius, dtype=np.float64), np.shape(distance))),
                float(decel_mps2),
            ),
            dtype=np.float64,
        )

    dist = np.asarray(distance, dtype=np.float64)
    v_close = np.asarray(closing_speed, dtype=np.float64)
    rad = np.asarray(radius, dtype=np.float64)
    closing = np.maximum(v_close, 0.0)
    d_avail = np.maximum(dist - rad, 0.1)
    d_stop = (closing * closing) / (2.0 * max(float(decel_mps2), 0.5))
    raw = np.where(closing > 0.5, d_avail / np.maximum(d_stop, 0.2), 99.0)
    return np.round(np.clip(raw, 0.0, 99.0), 3)


def delta_v_2d_vec(rel_speed, mass_a=1500.0, mass_b=1500.0) -> np.ndarray:
    """Vectorized kinetic collision impulse severity (km/h)."""
    rv = np.asarray(rel_speed, dtype=np.float64)
    ma = np.asarray(mass_a, dtype=np.float64)
    mb = np.asarray(mass_b, dtype=np.float64)
    heavier = np.maximum(ma, mb)
    dv_mps = rv * (heavier / np.maximum(ma + mb, 1.0))
    return np.round(dv_mps * 3.6, 1)


def ttc_uncertainty_2d_vec(
    distance, closing_speed, dist_sigma_m=0.25, vel_sigma_mps=0.20, ttc_val=None
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized first-order Gaussian uncertainty propagation for TTC."""
    d = np.asarray(distance, dtype=np.float64)
    vc = np.asarray(closing_speed, dtype=np.float64)
    sd = np.maximum(np.asarray(dist_sigma_m, dtype=np.float64), 0.0)
    sv = np.maximum(np.asarray(vel_sigma_mps, dtype=np.float64), 0.0)

    if ttc_val is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            ttc = np.where(vc > 0.1, np.maximum(d, 0.0) / np.maximum(vc, 0.1), np.inf)
    else:
        ttc = np.asarray(ttc_val, dtype=np.float64)

    rel_d = sd / np.maximum(d, 0.5)
    rel_v = sv / np.maximum(np.abs(vc), 0.5)
    rel_err = np.hypot(rel_d, rel_v)

    ttc_eff = np.where(np.isfinite(ttc), np.maximum(ttc, 0.15), np.nan)
    with np.errstate(invalid="ignore"):
        sigma_ttc = np.where(np.isfinite(ttc), np.clip(ttc_eff * rel_err, 0.0, 30.0), np.inf)

    conf = np.exp(-0.35 * np.clip(rel_err, 0.0, 10.0)) * np.exp(-0.15 * np.maximum(sd - 0.5, 0.0))
    conf = np.clip(np.nan_to_num(conf, nan=0.5), 0.0, 1.0)
    return sigma_ttc, conf


def collision_probability_2d_vec(
    ttc_2d_val, miss_distance, t_closest, closing_speed, radius=2.5, sigma_lat: float = 0.85
) -> np.ndarray:
    """Vectorized continuous 2D collision probability in [0, 1]."""
    t2d = np.asarray(ttc_2d_val, dtype=np.float64)
    miss = np.asarray(miss_distance, dtype=np.float64)
    tc = np.asarray(t_closest, dtype=np.float64)
    v_close = np.asarray(closing_speed, dtype=np.float64)
    rad = np.asarray(radius, dtype=np.float64)

    clearance = np.maximum(miss - rad, 0.0)
    sig = max(float(sigma_lat), 1e-3)
    p_lat = np.exp(-0.5 * (clearance / sig) ** 2)
    t_eff = np.where(np.isfinite(t2d), t2d, np.where(v_close > 0.5, tc, np.inf))
    p_time = np.where(np.isfinite(t_eff), np.exp(-np.maximum(t_eff, 0.0) / 2.2), 0.0)
    overlap = t2d == 0.0
    prob = np.where(overlap, 1.0, np.where(v_close > 0.2, p_lat * p_time, 0.0))
    return np.clip(prob, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Pairwise Candidate Generation & Array-First Pair Table Assembly
# ---------------------------------------------------------------------------

def candidate_pair_arrays(
    sc: np.ndarray,
    fr: np.ndarray,
    tv: np.ndarray,
    tid: np.ndarray,
    xv: np.ndarray,
    yv: np.ndarray,
    max_dist: float,
    *,
    triu_cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect ``(ia, ib, dx, dy, distance)`` within each ``(scene_id, frame, t)`` block."""
    n = len(xv)
    if n < 2:
        empty_i = np.empty(0, dtype=np.intp)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, empty_f, empty_f, empty_f

    cache = triu_cache if triu_cache is not None else {}

    # Fast-path: single (scene_id, frame, t) group (standard live-frame path)
    if n <= 256:
        t_same = bool(np.all(tv[1:] == tv[:-1])) or (np.isnan(tv[0]) and bool(np.all(np.isnan(tv))))
        if t_same and bool(np.all(fr[1:] == fr[:-1])) and bool(np.all(sc[1:] == sc[:-1])):
            iu, ju = cache.get(n, (None, None))
            if iu is None:
                iu, ju = np.triu_indices(n, 1)
                cache[n] = (iu, ju)
            dx = xv[ju] - xv[iu]
            dy = yv[ju] - yv[iu]
            sub = np.flatnonzero((tid[iu] < tid[ju]) & (np.abs(dx) < max_dist) & (np.abs(dy) < max_dist))
            if not len(sub):
                empty_i = np.empty(0, dtype=np.intp)
                empty_f = np.empty(0, dtype=np.float64)
                return empty_i, empty_i, empty_f, empty_f, empty_f
            dx_sub = dx[sub]
            dy_sub = dy[sub]
            d_sub = np.hypot(dx_sub, dy_sub)
            hit = np.flatnonzero(d_sub < max_dist)
            if not len(hit):
                empty_i = np.empty(0, dtype=np.intp)
                empty_f = np.empty(0, dtype=np.float64)
                return empty_i, empty_i, empty_f, empty_f, empty_f
            sel = sub[hit]
            return iu[sel], ju[sel], dx_sub[hit], dy_sub[hit], d_sub[hit]

    t_diff = (tv[1:] != tv[:-1]) & ~(np.isnan(tv[1:]) & np.isnan(tv[:-1]))
    changed = (sc[1:] != sc[:-1]) | (fr[1:] != fr[:-1]) | t_diff
    boundaries = np.flatnonzero(changed) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))

    ia_parts: list[np.ndarray] = []
    ib_parts: list[np.ndarray] = []
    dx_parts: list[np.ndarray] = []
    dy_parts: list[np.ndarray] = []
    dist_parts: list[np.ndarray] = []

    for s, e in zip(starts.tolist(), ends.tolist()):
        k = e - s
        if k < 2:
            continue
        xs, ys, ts = xv[s:e], yv[s:e], tid[s:e]
        if k <= 256:
            iu, ju = cache.get(k, (None, None))
            if iu is None:
                iu, ju = np.triu_indices(k, 1)
                cache[k] = (iu, ju)
            dx = xs[ju] - xs[iu]
            dy = ys[ju] - ys[iu]
            sub = np.flatnonzero((ts[iu] < ts[ju]) & (np.abs(dx) < max_dist) & (np.abs(dy) < max_dist))
            if not len(sub):
                continue
            dx_sub = dx[sub]
            dy_sub = dy[sub]
            d_sub = np.hypot(dx_sub, dy_sub)
            hit = np.flatnonzero(d_sub < max_dist)
            if len(hit):
                sel = sub[hit]
                ia_parts.append(s + iu[sel])
                ib_parts.append(s + ju[sel])
                dx_parts.append(dx_sub[hit])
                dy_parts.append(dy_sub[hit])
                dist_parts.append(d_sub[hit])
        else:
            for i in range(k - 1):
                dx = xs[i + 1 :] - xs[i]
                dy = ys[i + 1 :] - ys[i]
                sub = np.flatnonzero((ts[i] < ts[i + 1 :]) & (np.abs(dx) < max_dist) & (np.abs(dy) < max_dist))
                if not len(sub):
                    continue
                dx_sub = dx[sub]
                dy_sub = dy[sub]
                d_sub = np.hypot(dx_sub, dy_sub)
                hit = np.flatnonzero(d_sub < max_dist)
                if len(hit):
                    sel = sub[hit]
                    ia_parts.append(np.full(len(sel), s + i, dtype=np.intp))
                    ib_parts.append(s + i + 1 + sel)
                    dx_parts.append(dx_sub[hit])
                    dy_parts.append(dy_sub[hit])
                    dist_parts.append(d_sub[hit])

    if not ia_parts:
        empty_i = np.empty(0, dtype=np.intp)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, empty_f, empty_f, empty_f
    if len(ia_parts) == 1:
        return ia_parts[0], ib_parts[0], dx_parts[0], dy_parts[0], dist_parts[0]
    return (
        np.concatenate(ia_parts),
        np.concatenate(ib_parts),
        np.concatenate(dx_parts),
        np.concatenate(dy_parts),
        np.concatenate(dist_parts),
    )


def map_class_dimensions(cls_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map an array of class labels to contiguous ``(length_m, width_m)`` NumPy arrays."""
    n = len(cls_arr)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    import pandas as pd  # local import keeps module import lightweight

    codes, uniques = pd.factorize(cls_arr, sort=False)
    k = len(uniques)
    lut_len = np.empty(k + 1, dtype=np.float64)
    lut_wid = np.empty(k + 1, dtype=np.float64)
    for i, val in enumerate(uniques.tolist()):
        dims = CLASS_DIMENSIONS_M.get(str(val).lower(), _DEFAULT_DIMS)
        lut_len[i] = dims[0]
        lut_wid[i] = dims[1]
    lut_len[k] = _DEFAULT_DIMS[0]
    lut_wid[k] = _DEFAULT_DIMS[1]
    # factorize encodes missing values as -1, which wraps cleanly to index k
    return lut_len[codes], lut_wid[codes]


def compute_pair_metrics_dict(
    *,
    data: dict[str, np.ndarray | list[Any]],
    dx: np.ndarray,
    dy: np.ndarray,
    dist: np.ndarray,
    len_a: np.ndarray | float,
    wid_a: np.ndarray | float,
    len_b: np.ndarray | float,
    wid_b: np.ndarray | float,
    pair_radius: np.ndarray,
    has_cls: bool,
    has_lc: bool,
) -> dict[str, np.ndarray | list[Any]]:
    """Populate all pairwise SSM, uncertainty, validity, density, and ID columns on contiguous NumPy arrays."""
    m = len(dist)
    vx_a = np.asarray(data["vx_a"], dtype=np.float64)
    vx_b = np.asarray(data["vx_b"], dtype=np.float64)
    vy_a = np.asarray(data["vy_a"], dtype=np.float64)
    vy_b = np.asarray(data["vy_b"], dtype=np.float64)
    ha = np.asarray(data["heading_a"], dtype=np.float64)
    hb = np.asarray(data["heading_b"], dtype=np.float64)
    accel_a = np.asarray(data["accel_a"], dtype=np.float64)
    accel_b = np.asarray(data["accel_b"], dtype=np.float64)
    speed_a = np.asarray(data["speed_a"], dtype=np.float64)
    speed_b = np.asarray(data["speed_b"], dtype=np.float64)
    tid_a = np.asarray(data["track_id_a"])
    tid_b = np.asarray(data["track_id_b"])

    dvx = vx_b - vx_a
    dvy = vy_b - vy_a
    rel_speed = np.hypot(dvx, dvy)
    dist_clip = np.maximum(dist, 0.1)
    closing_speed = -(dx * dvx + dy * dvy) / dist_clip

    data["rel_speed"] = rel_speed
    data["closing_speed"] = closing_speed
    data["collision_radius"] = pair_radius

    dhead = (hb - ha + np.pi) % (2.0 * np.pi) - np.pi
    data["heading_diff"] = np.degrees(np.abs(dhead))

    ca, sa = np.cos(ha), np.sin(ha)
    lon_a = dx * ca + dy * sa
    lat_a = -dx * sa + dy * ca
    lat_va = -dvx * sa + dvy * ca
    lc_a = np.maximum(-np.sign(lat_a) * lat_va, 0.0)

    cb, sb = np.cos(hb), np.sin(hb)
    lon_b = -(dx * cb + dy * sb)
    lat_b = -(-dx * sb + dy * cb)
    lat_vb = -(-dvx * sb + dvy * cb)
    lc_b = np.maximum(-np.sign(lat_b) * lat_vb, 0.0)

    from_a = np.abs(lat_a) <= np.abs(lat_b)
    lon = np.where(from_a, lon_a, lon_b)
    lat = np.where(from_a, lat_a, lat_b)
    lat_closing = np.maximum(lc_a, lc_b)
    data["lon"] = lon
    data["lat"] = lat
    data["lateral_closing"] = lat_closing

    if "pos_sigma_m_a" in data and "pos_sigma_m_b" in data:
        sig_pa = np.nan_to_num(np.asarray(data["pos_sigma_m_a"], dtype=np.float64), nan=0.25)
        sig_pb = np.nan_to_num(np.asarray(data["pos_sigma_m_b"], dtype=np.float64), nan=0.25)
        dist_sigma = np.hypot(sig_pa, sig_pb)
    else:
        dist_sigma = np.full(m, 0.25, dtype=np.float64)

    if "vel_sigma_mps_a" in data and "vel_sigma_mps_b" in data:
        sig_va = np.nan_to_num(np.asarray(data["vel_sigma_mps_a"], dtype=np.float64), nan=0.20)
        sig_vb = np.nan_to_num(np.asarray(data["vel_sigma_mps_b"], dtype=np.float64), nan=0.20)
        vel_sigma = np.hypot(sig_va, sig_vb)
    else:
        vel_sigma = np.full(m, 0.20, dtype=np.float64)

    data["distance_sigma_m"] = np.round(dist_sigma, 3)
    data["vel_rel_sigma_mps"] = np.round(vel_sigma, 3)

    if "near_horizon_a" in data and "near_horizon_b" in data:
        near_hor = np.asarray(data["near_horizon_a"], dtype=bool) | np.asarray(data["near_horizon_b"], dtype=bool)
    else:
        near_hor = np.zeros(m, dtype=bool)

    has_parked_col = ("parked_a" in data) and ("parked_b" in data)
    parked_a = np.asarray(data["parked_a"], dtype=bool) if "parked_a" in data else (speed_a < 0.3)
    parked_b = np.asarray(data["parked_b"], dtype=bool) if "parked_b" in data else (speed_b < 0.3)

    is_ego_pair = (tid_a == 0) | (tid_b == 0)
    xa = np.asarray(data["x_a"], dtype=np.float64)
    xb = np.asarray(data["x_b"], dtype=np.float64)
    ya = np.asarray(data["y_a"], dtype=np.float64)
    yb = np.asarray(data["y_b"], dtype=np.float64)
    dist_from_ego = np.hypot(0.5 * (xa + xb), 0.5 * (ya + yb))
    if "range_m_a" in data and "range_m_b" in data:
        rng = 0.5 * (
            np.asarray(data["range_m_a"], dtype=np.float64) + np.asarray(data["range_m_b"], dtype=np.float64)
        )
        dist_from_ego = np.where(np.isfinite(rng), rng, dist_from_ego)

    if {"x1_a", "y1_a", "x2_a", "y2_a", "x1_b", "y1_b", "x2_b", "y2_b"} <= data.keys() and m > 0:
        x1a = np.asarray(data["x1_a"], dtype=np.float64)
        y1a = np.asarray(data["y1_a"], dtype=np.float64)
        x2a = np.asarray(data["x2_a"], dtype=np.float64)
        y2a = np.asarray(data["y2_a"], dtype=np.float64)
        x1b = np.asarray(data["x1_b"], dtype=np.float64)
        y1b = np.asarray(data["y1_b"], dtype=np.float64)
        x2b = np.asarray(data["x2_b"], dtype=np.float64)
        y2b = np.asarray(data["y2_b"], dtype=np.float64)
        ix1 = np.maximum(x1a, x1b)
        iy1 = np.maximum(y1a, y1b)
        ix2 = np.minimum(x2a, x2b)
        iy2 = np.minimum(y2a, y2b)
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        area_a = np.maximum(0.0, x2a - x1a) * np.maximum(0.0, y2a - y1a)
        area_b = np.maximum(0.0, x2b - x1b) * np.maximum(0.0, y2b - y1b)
        union = np.maximum(area_a + area_b - inter, 1e-6)
        box_iou = np.where((area_a > 0.0) & (area_b > 0.0), inter / union, 0.0)
        has_boxes = (
            np.isfinite(x1a) & np.isfinite(y1a) & np.isfinite(x2a) & np.isfinite(y2a)
            & np.isfinite(x1b) & np.isfinite(y1b) & np.isfinite(x2b) & np.isfinite(y2b)
        )
    else:
        box_iou = np.zeros(m, dtype=np.float64)
        has_boxes = np.zeros(m, dtype=bool)

    hd_arr = data["heading_diff"]
    abs_lat_arr = np.abs(lat)

    opposing_separated = (hd_arr >= 130.0) & (
        ((abs_lat_arr >= 4.2) & (lat_closing < 0.8))
        | ((near_hor | (dist_sigma >= 1.5)) & (abs_lat_arr >= 2.2) & (lat_closing < 0.8))
        | (
            (~is_ego_pair)
            & has_boxes
            & (box_iou < 0.02)
            & (lat_closing < 1.0)
            & ((abs_lat_arr >= 2.2) | (dist_sigma >= 1.2) | near_hor)
        )
    )
    far_horizon_compressed = (
        (~is_ego_pair)
        & (near_hor | (dist_sigma > 2.5) | (dist_from_ego > 25.0))
        & (
            (has_boxes & (box_iou < 0.01) & (dist < 1.5 * dist_sigma + pair_radius))
            | ((dist_sigma > 2.8) & (dist < 1.35 * dist_sigma + pair_radius) & (lat_closing < 0.8))
        )
    )
    carriageway_sep = opposing_separated | far_horizon_compressed
    both_parked = has_parked_col & parked_a & parked_b
    non_colliding_gate = carriageway_sep | both_parked
    data["carriageway_separated"] = carriageway_sep

    t2d = ttc_2d_vec(dx, dy, dvx, dvy, pair_radius)
    t2d = np.where(non_colliding_gate, np.inf, t2d)
    data["ttc_2d"] = t2d

    rv2 = dvx * dvx + dvy * dvy
    with np.errstate(divide="ignore", invalid="ignore"):
        t_star = np.where(rv2 > 1e-9, -(dx * dvx + dy * dvy) / rv2, 0.0)
    t_star = np.clip(t_star, 0.0, None)
    miss_distance = np.hypot(dx + dvx * t_star, dy + dvy * t_star)
    data["t_closest"] = t_star
    data["miss_distance"] = miss_distance

    t_corridor = np.where(
        (~non_colliding_gate) & (miss_distance < pair_radius * 1.25) & (closing_speed > 1.0),
        np.maximum(dist - pair_radius, 0.0) / np.maximum(closing_speed, 0.1),
        np.inf,
    )
    ttc = np.where(np.isfinite(t2d), t2d, t_corridor)
    data["ttc"] = ttc

    ttc_obb = ttc_obb_2d_vec(
        dx,
        dy,
        dvx,
        dvy,
        ha,
        hb,
        len_a,
        wid_a,
        len_b,
        wid_b,
        dist_sigma_m=dist_sigma,
        carriageway_separated=non_colliding_gate,
    )
    data["ttc_obb"] = ttc_obb

    ax_a = accel_a * ca
    ay_a = accel_a * sa
    ax_b = accel_b * cb
    ay_b = accel_b * sb
    rel_accel_los = -((dx * (ax_b - ax_a) + dy * (ay_b - ay_a)) / dist_clip)
    mttc = mttc_2d_vec(
        dist,
        closing_speed,
        rel_accel_los,
        t2d,
        miss_distance,
        pair_radius,
        dist_sigma_m=dist_sigma,
        carriageway_separated=non_colliding_gate,
    )
    data["mttc"] = mttc

    drac = np.where(non_colliding_gate, 0.0, drac_2d_vec(dist, closing_speed, t2d, miss_distance, pair_radius))
    data["drac"] = drac
    data["collision_prob"] = np.where(
        non_colliding_gate,
        0.0,
        collision_probability_2d_vec(t2d, miss_distance, t_star, closing_speed, pair_radius),
    )

    ttc_min_finite = np.minimum(np.minimum(ttc, ttc_obb), mttc)
    ttc_sig, ttc_conf = ttc_uncertainty_2d_vec(
        dist,
        closing_speed,
        dist_sigma_m=dist_sigma,
        vel_sigma_mps=vel_sigma,
        ttc_val=ttc_min_finite,
    )
    if "pos_confidence_a" in data and "pos_confidence_b" in data:
        pca = np.nan_to_num(np.asarray(data["pos_confidence_a"], dtype=np.float64), nan=0.9)
        pcb = np.nan_to_num(np.asarray(data["pos_confidence_b"], dtype=np.float64), nan=0.9)
        pair_conf = np.clip(np.sqrt(np.clip(pca * pcb, 0.0, 1.0)) * (0.5 + 0.5 * ttc_conf), 0.0, 1.0)
    else:
        pair_conf = ttc_conf

    data["ttc_sigma_s"] = np.round(ttc_sig, 3)
    data["pair_confidence"] = np.round(pair_conf, 3)

    parked_non_coll = (parked_a & parked_b) | (
        has_parked_col & (parked_a | parked_b) & np.isinf(t2d) & ((abs_lat_arr > 1.4) | (closing_speed < 1.5))
    )
    has_mv = ("measurement_validity_a" in data) and ("measurement_validity_b" in data)
    if has_mv and m > 0:
        mva = np.asarray(data["measurement_validity_a"]).astype(str)
        mvb = np.asarray(data["measurement_validity_b"]).astype(str)
        track_geom_inc = (mva == "geometrically_inconsistent") | (mvb == "geometrically_inconsistent")
        track_out_of_range = (mva == "out_of_range") | (mvb == "out_of_range")
    else:
        track_geom_inc = np.zeros(m, dtype=bool)
        track_out_of_range = np.zeros(m, dtype=bool)

    non_touching = (~has_boxes) | (box_iou < 0.02)
    unreliable_ego_target = (
        is_ego_pair & track_geom_inc & non_touching & ((pair_conf < 0.58) | (dist_sigma >= 1.5))
    )
    geom_inconsistent = (
        (has_boxes & (box_iou == 0.0) & (dist < pair_radius * 0.9) & (dist_sigma > 1.5))
        | (track_geom_inc & (~is_ego_pair) & non_touching)
        | unreliable_ego_target
    )
    low_conf = (pair_conf < 0.38) | (near_hor & (dist_sigma > 3.2))

    data["pair_validity"] = np.select(
        [
            opposing_separated,
            far_horizon_compressed,
            track_out_of_range,
            geom_inconsistent,
            parked_non_coll,
            low_conf,
        ],
        [
            "opposing_carriageway_separated",
            "horizon_compressed",
            "out_of_range",
            "geometrically_inconsistent",
            "parked_non_collision",
            "low_confidence",
        ],
        default="valid",
    )
    data["max_decel"] = -np.minimum(np.minimum(accel_a, accel_b), 0.0)

    # Density = count of pair rows per (scene_id, frame). Since input rows are sorted by
    # (scene_id, frame, t, track_id), (scene_id, frame) blocks in pairs are contiguous.
    if m == 0:
        data["density"] = np.empty(0, dtype=np.int64)
    else:
        sc_p = np.asarray(data["scene_id"])
        fr_p = np.asarray(data["frame"])
        chg = np.flatnonzero((sc_p[1:] != sc_p[:-1]) | (fr_p[1:] != fr_p[:-1])) + 1
        if len(chg) == 0:
            data["density"] = np.full(m, m, dtype=np.int64)
        else:
            b_starts = np.concatenate(([0], chg))
            b_ends = np.concatenate((chg, [m]))
            counts = b_ends - b_starts
            data["density"] = np.repeat(counts, counts).astype(np.int64)

    if has_lc:
        data["lane_change"] = np.maximum(
            np.asarray(data["lane_change_a"]),
            np.asarray(data["lane_change_b"]),
        )

    data["pair_id"] = [f"{a_}_{b_}" for a_, b_ in zip(tid_a.tolist(), tid_b.tolist())]
    return data


# ---------------------------------------------------------------------------
# Feature Slope & Forward-Horizon Label Array Kernels
# ---------------------------------------------------------------------------

def compute_pair_slopes_arrays(
    sc: np.ndarray,
    pid: np.ndarray,
    t_vals: np.ndarray,
    ttc_capped: np.ndarray | None,
    closing_speed: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute rolling ``(dttc_dt, closing_trend)`` arrays grouped by ``(scene_id, pair_id)``."""
    m = len(t_vals)
    zeros = np.zeros(m, dtype=np.float64)
    if m <= 1:
        return zeros, zeros

    # Single-timestamp frames (common in live streaming) always have dt == 0 -> slopes == 0
    finite_t = t_vals[np.isfinite(t_vals)]
    if len(finite_t) <= 1 or float(np.max(finite_t) - np.min(finite_t)) <= 1e-4:
        return zeros, zeros

    # Sort stably by (scene_id, pair_id, t_vals) when not already grouped
    # Convert string arrays to integer codes via np.unique when unsorted or use lexsort.
    # For full compatibility with pd.DataFrame.sort_values(["scene_id", "pair_id", order_col], kind="mergesort"):
    order = np.lexsort((t_vals, pid, sc))
    sc_s = sc[order]
    pid_s = pid[order]
    t_s = t_vals[order]

    boundary = np.empty(m, dtype=np.int8)
    boundary[0] = 0
    boundary[1:] = (sc_s[1:] != sc_s[:-1]) | (pid_s[1:] != pid_s[:-1])
    gid = np.cumsum(boundary, dtype=np.int32)

    dt1 = t_s[1:] - t_s[:-1]
    ok1 = (gid[1:] == gid[:-1]) & (dt1 > 1e-4) & (dt1 <= 0.5)
    safe_dt1 = np.where(ok1, dt1, 1.0)
    if m > 3:
        dt3 = t_s[3:] - t_s[:-3]
        ok3 = (gid[3:] == gid[:-3]) & (dt3 > 1e-4) & (dt3 <= 1.2)
        safe_dt3 = np.where(ok3, dt3, 1.0)
    else:
        ok3 = np.empty(0, dtype=bool)
        safe_dt3 = np.empty(0, dtype=np.float64)

    def _slope(vals_raw: np.ndarray | None, lo: float, hi: float) -> np.ndarray:
        if vals_raw is None:
            return zeros
        vals = vals_raw[order]
        res = np.zeros(m, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            d1 = np.where(ok1, (vals[1:] - vals[:-1]) / safe_dt1, 0.0)
            res[1:] = np.where(ok1, d1, 0.0)
            if m > 3:
                d3 = np.where(ok3, (vals[3:] - vals[:-3]) / safe_dt3, res[3:])
                res[3:] = np.where(ok3, d3, res[3:])
        res = np.clip(np.nan_to_num(res, nan=0.0, posinf=hi, neginf=lo), lo, hi)
        out = np.zeros(m, dtype=np.float64)
        out[order] = res
        return out

    return _slope(ttc_capped, -10.0, 10.0), _slope(closing_speed, -20.0, 20.0)


def future_min_ttc_arrays(
    gid: np.ndarray,
    t_arr: np.ndarray,
    ttc_arr: np.ndarray,
    n_steps: int,
    horizon_s: float,
) -> np.ndarray:
    """Compute future minimum TTC within ``n_steps`` frames and ``horizon_s`` seconds per pair group."""
    fn = _native_callable("future_min_ttc")
    if fn is not None:
        return np.asarray(
            fn(
                np.ascontiguousarray(gid, dtype=np.int32),
                np.ascontiguousarray(t_arr, dtype=np.float64),
                np.ascontiguousarray(ttc_arr, dtype=np.float64),
                int(n_steps),
                float(horizon_s),
            ),
            dtype=np.float64,
        )

    gid_a = np.asarray(gid)
    t_a = np.asarray(t_arr, dtype=np.float64)
    ttc_a = np.asarray(ttc_arr, dtype=np.float64)

    m = len(ttc_a)
    fut = np.full(m, np.inf, dtype=np.float64)
    if m <= 1 or n_steps < 1:
        return fut

    tol = float(horizon_s) + 1e-6
    steps = min(int(n_steps), m - 1)
    for k in range(1, steps + 1):
        valid = (gid_a[:-k] == gid_a[k:]) & ((t_a[k:] - t_a[:-k]) <= tol) & (~np.isnan(ttc_a[k:]))
        cand = np.where(valid, ttc_a[k:], np.inf)
        np.minimum(fut[:-k], cand, out=fut[:-k])
    return fut


def is_vru_mask(cls_a: np.ndarray, cls_b: np.ndarray) -> np.ndarray:
    """Return integer 0/1 mask indicating whether either agent is a vulnerable road user."""
    n = len(cls_a)
    if n == 0:
        return np.empty(0, dtype=int)
    import pandas as pd

    def _check_arr(arr: np.ndarray) -> np.ndarray:
        codes, uniques = pd.factorize(arr, sort=False)
        k = len(uniques)
        lut = np.zeros(k + 1, dtype=bool)
        for i, val in enumerate(uniques.tolist()):
            lut[i] = str(val).lower() in _VRU_CLASSES
        return lut[codes]

    return (_check_arr(cls_a) | _check_arr(cls_b)).astype(int)
