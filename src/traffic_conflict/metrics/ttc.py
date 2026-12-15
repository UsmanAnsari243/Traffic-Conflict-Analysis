"""Surrogate Safety Measures (SSMs): 1D/2D Time-to-Collision (TTC), Oriented-Bounding-Box TTC (OBB-TTC),
Modified TTC (MTTC), Deceleration Rate to Avoid a Crash (DRAC), Proportion of Stopping Distance (PSD),
Kinetic Collision Impulse (Delta-V), Continuous Collision Probability, and First-Order Uncertainty Propagation.

All formulas follow standard traffic safety engineering literature (Hayward 1972; Minderhoud & Bovy 2001;
Ozbay et al. 2008; Laureshyn et al. 2010; Shelby 2011) with explicit numerical stability guards and
perspective uncertainty bounds.
"""
from __future__ import annotations

import numpy as np

COMFORTABLE_DECEL_MPS2 = 3.4  # AASHTO standard comfortable design braking threshold (Allen et al., 1978)
EMERGENCY_DECEL_MPS2 = 6.0  # Dry-pavement emergency crash-avoidance braking threshold


def time_to_collision(rel_distance: float, closing_speed: float) -> float:
    """1D scalar Time-to-Collision (Hayward, 1972).

    Mathematical Definition
    -----------------------
    .. math::
        \\text{TTC}_{1\\text{D}} = \\begin{cases}
            \\frac{d_{\\text{rel}}}{v_{\\text{close}}} & \\text{if } v_{\\text{close}} > 0 \\text{ and } d_{\\text{rel}} \\ge 0 \\\\
            0.0 & \\text{if } d_{\\text{rel}} < 0 \\text{ and } v_{\\text{close}} > 0 \\\\
            \\infty & \\text{if } v_{\\text{close}} \\le 0
        \\end{cases}

    Parameters
    ----------
    rel_distance : float
        Clearance or centre-to-centre distance :math:`d_{\\text{rel}}` between road users (metres, :math:`\\text{m}`).
    closing_speed : float
        Rate of range reduction :math:`v_{\\text{close}} = -\\dot{d}_{\\text{rel}}` (metres per second, :math:`\\text{m/s}`).

    Assumptions & Validity Conditions
    ---------------------------------
    - Constant relative velocity along the 1D line-of-sight.
    - Collinear trajectory or pre-filtered conflict corridor.
    - Valid only when :math:`v_{\\text{close}} > 0`; diverging or constant-gap pairs yield :math:`\\infty`.

    Edge Cases & Stability Guards
    -----------------------------
    - Returns ``float("inf")`` when ``closing_speed <= 0`` or NaN.
    - Clamps negative distances to ``0.0`` when closing.
    """
    if closing_speed <= 0 or np.isnan(closing_speed) or np.isnan(rel_distance):
        return float("inf")
    if rel_distance <= 0:
        return 0.0
    return float(rel_distance / closing_speed)


def ttc_2d(dx, dy, dvx, dvy, radius=2.5):
    """Vectorised 2D circular-footprint Time-to-Collision under constant velocity.

    Mathematical Definition
    -----------------------
    Given relative position :math:`\\mathbf{d} = \\mathbf{p}_B - \\mathbf{p}_A = (\\Delta x, \\Delta y)` and
    relative velocity :math:`\\Delta \\mathbf{v} = \\mathbf{v}_B - \\mathbf{v}_A = (\\Delta v_x, \\Delta v_y)`,
    solves the quadratic intersection boundary :math:`\\|\\mathbf{d} + \\Delta \\mathbf{v}\\, t\\|_2 = R`:

    .. math::
        a t^2 + b t + c = 0, \\quad
        a = \\|\\Delta \\mathbf{v}\\|_2^2, \\quad
        b = 2(\\mathbf{d} \\cdot \\Delta \\mathbf{v}), \\quad
        c = \\|\\mathbf{d}\\|_2^2 - R^2

    The first contact time is :math:`t = \\frac{-b - \\sqrt{b^2 - 4ac}}{2a}` when :math:`b^2 - 4ac \\ge 0`,
    :math:`a > 10^{-9}`, and :math:`t \\ge 0`.

    Parameters
    ----------
    dx, dy : array_like
        Relative coordinates :math:`x_B - x_A`, :math:`y_B - y_A` in world metres (:math:`\\text{m}`).
    dvx, dvy : array_like
        Relative velocities :math:`v_{x,B} - v_{x,A}`, :math:`v_{y,B} - v_{y,A}` (:math:`\\text{m/s}`).
    radius : float or array_like, default=2.5
        Combined circular collision threshold :math:`R` (:math:`\\text{m}`).

    Assumptions & Validity Conditions
    ---------------------------------
    - Constant 2D velocity vectors over the prediction horizon.
    - Isotropic circular footprints of combined radius :math:`R`.

    Edge Cases & Stability Guards
    -----------------------------
    - If :math:`c \\le 0` (already inside radius :math:`R`), returns ``0.0`` if closing (:math:`b < 0`) or
      genuinely within tight contact (:math:`\\|\\mathbf{d}\\|_2 \\le 0.85 R`), avoiding false zero-TTC on
      diverging grazing passes.
    - Guards against zero relative speed (:math:`a \\le 10^{-9}`) and negative discriminant.
    """
    dx, dy, dvx, dvy, rad = map(np.asarray, (dx, dy, dvx, dvy, radius))
    a = dvx**2 + dvy**2
    b = 2 * (dx * dvx + dy * dvy)
    c = dx**2 + dy**2 - rad**2
    disc = b**2 - 4 * a * c
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (-b - np.sqrt(np.maximum(disc, 0.0))) / (2 * a)
    ttc = np.where((disc >= 0) & (a > 1e-9) & (t >= 0), t, np.inf)
    # When c <= 0, return 0.0 if closing (b <= 0) or deeply overlapping; if diverging at outer margin, inf
    deep_or_closing = (c <= 0) & ((b <= 0) | ((dx**2 + dy**2) <= (0.85 * rad) ** 2))
    return np.where(deep_or_closing, 0.0, ttc)


def ttc_obb_2d(dx, dy, dvx, dvy, heading_a, heading_b, len_a=4.5, wid_a=1.8, len_b=4.5, wid_b=1.8,
               dist_sigma_m=None, carriageway_separated=None):
    """Oriented 2D time-to-collision, the same whichever road user is called A.

    The ellipse in ``_ttc_obb_in_frame`` is aligned with one of the two, so it is evaluated in both frames and
    the earlier time is taken.
    """
    one = _ttc_obb_in_frame(dx, dy, dvx, dvy, heading_a, heading_b, len_a, wid_a, len_b, wid_b,
                            dist_sigma_m, carriageway_separated)
    other = _ttc_obb_in_frame(-np.asarray(dx), -np.asarray(dy), -np.asarray(dvx), -np.asarray(dvy),
                              heading_b, heading_a, len_b, wid_b, len_a, wid_a,
                              dist_sigma_m, carriageway_separated)
    return np.minimum(one, other)


def _ttc_obb_in_frame(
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
):
    """Oriented-ellipse / Minkowski-sum 2D Time-to-Collision using class-specific dimensions.

    Mathematical Definition
    -----------------------
    Projects relative displacement :math:`\\mathbf{d}` and relative velocity :math:`\\Delta \\mathbf{v}` into
    vehicle A's body-fixed frame :math:`(\\hat{\\mathbf{u}}_{\\text{lon}}, \\hat{\\mathbf{u}}_{\\text{lat}})` with heading :math:`\\psi_A`:

    .. math::
        d_{\\text{lon}} = \\Delta x \\cos\\psi_A + \\Delta y \\sin\\psi_A, \\quad
        d_{\\text{lat}} = -\\Delta x \\sin\\psi_A + \\Delta y \\cos\\psi_A

    Vehicle B's oriented bounding box :math:`(L_B, W_B)` rotated by :math:`\\Delta\\psi = \\psi_B - \\psi_A` has
    Minkowski half-axes with A's box :math:`(L_A, W_A)`:

    .. math::
        r_x = \\max\\left(\\frac{1}{2}(L_A + |L_B\\cos\\Delta\\psi| + |W_B\\sin\\Delta\\psi|),\\; 0.5\\right), \\quad
        r_y = \\max\\left(\\frac{1}{2}(W_A + |L_B\\sin\\Delta\\psi| + |W_B\\cos\\Delta\\psi|),\\; 0.4\\right)

    Normalising :math:`\\mathbf{n} = (d_{\\text{lon}}/r_x,\\, d_{\\text{lat}}/r_y)` and
    :math:`\\mathbf{n}_v = (v_{\\text{lon}}/r_x,\\, v_{\\text{lat}}/r_y)` yields the unit-circle quadratic
    :math:`\\|\\mathbf{n} + \\mathbf{n}_v t\\|_2^2 = 1`.

    Parameters
    ----------
    dx, dy, dvx, dvy : array_like
        2D relative position (:math:`\\text{m}`) and relative velocity (:math:`\\text{m/s}`).
    heading_a, heading_b : array_like
        Heading angles :math:`\\psi_A, \\psi_B` in radians (:math:`\\text{rad}`).
    len_a, wid_a, len_b, wid_b : float or array_like
        Physical lengths and widths of vehicles A and B (:math:`\\text{m}`).
    dist_sigma_m : float or array_like, optional
        Pairwise positional uncertainty :math:`\\sigma_d` (:math:`\\text{m}`). Suppresses false static overlap
        (:math:`c \\le 0`) when perspective uncertainty dominates apparent overlap.
    carriageway_separated : bool or array_like, optional
        Boolean mask flagging vehicles on separated opposing/parallel carriageways.

    Edge Cases & Stability Guards
    -----------------------------
    - Prevents false ``ttc_obb = 0.0`` when :math:`c \\le 0` if the pair is diverging (:math:`b \\ge 0`),
      flagged as ``carriageway_separated``, or when apparent overlap is within positional uncertainty
      (:math:`\\sigma_d > 1.5\\text{ m}` and centre distance exceeds physical width contact).
    """
    dx, dy, dvx, dvy, ha, hb, la, wa, lb, wb = map(
        np.asarray, (dx, dy, dvx, dvy, heading_a, heading_b, len_a, wid_a, len_b, wid_b)
    )
    ca, sa = np.cos(ha), np.sin(ha)
    d_lon = dx * ca + dy * sa
    d_lat = -dx * sa + dy * ca
    v_lon = dvx * ca + dvy * sa
    v_lat = -dvx * sa + dvy * ca

    dtheta = hb - ha
    b_lon = np.abs(lb * np.cos(dtheta)) + np.abs(wb * np.sin(dtheta))
    b_lat = np.abs(lb * np.sin(dtheta)) + np.abs(wb * np.cos(dtheta))
    rx = np.maximum(0.5 * (la + b_lon), 0.5)
    ry = np.maximum(0.5 * (wa + b_lat), 0.4)

    nx, ny = d_lon / rx, d_lat / ry
    nvx, nvy = v_lon / rx, v_lat / ry
    a = nvx**2 + nvy**2
    b = 2 * (nx * nvx + ny * nvy)
    c = nx**2 + ny**2 - 1.0
    disc = b**2 - 4 * a * c
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (-b - np.sqrt(np.maximum(disc, 0.0))) / (2 * a)
    ttc = np.where((disc >= 0) & (a > 1e-9) & (t >= 0), t, np.inf)

    # Validity check for instantaneous boundary overlap (c <= 0):
    # 1. Must be closing in normalised ellipse frame (b < 0) OR genuinely overlapping in tight physical core
    dist_center = np.hypot(dx, dy)
    min_core = 0.5 * (wa + wb)
    valid_overlap = (c <= 0) & ((b < 0) | (dist_center <= min_core))

    if dist_sigma_m is not None:
        sig = np.asarray(dist_sigma_m, dtype=float)
        # Under high horizon projection uncertainty, an apparent marginal OBB overlap is not a 0.0s crash
        uncertain_marginal = (sig > 1.8) & (dist_center > min_core * 1.05) & (c > -0.45)
        valid_overlap = valid_overlap & (~uncertain_marginal)

    if carriageway_separated is not None:
        sep = np.asarray(carriageway_separated, dtype=bool)
        valid_overlap = valid_overlap & (~sep)
        ttc = np.where(sep, np.inf, ttc)

    return np.where(valid_overlap, 0.0, ttc)


def mttc_2d(distance, closing_speed, rel_accel, ttc_2d_val, miss_distance, radius=2.5,
            dist_sigma_m=None, carriageway_separated=None):
    """Modified Time-to-Collision (MTTC, Ozbay et al. 2008) incorporating relative acceleration.

    Mathematical Definition
    -----------------------
    Along the active approach corridor (:math:`\\text{TTC}_{2\\text{D}} < \\infty` or
    :math:`(d_{\\text{miss}} < 1.25 R \\land v_{\\text{close}} > 0.5)`), solves the kinematic equation
    for effective clearance :math:`d_{\\text{eff}} = \\max(d - R, 0)`:

    .. math::
        \\frac{1}{2} a_{\\text{close}} t^2 + v_{\\text{close}} t - d_{\\text{eff}} = 0

    where :math:`a_{\\text{close}} = -\\frac{\\mathbf{d} \\cdot (\\mathbf{a}_B - \\mathbf{a}_A)}{\\|\\mathbf{d}\\|_2}`
    is the relative closing acceleration along the line of sight (:math:`\\text{m/s}^2`).
    Takes the smallest positive root :math:`t \\ge 0`, falling back to :math:`d_{\\text{eff}} / v_{\\text{close}}`
    when :math:`|a_{\\text{close}}| < 10^{-3}\\text{ m/s}^2`.

    Parameters
    ----------
    distance : array_like
        Centre-to-centre distance :math:`d` (:math:`\\text{m}`).
    closing_speed : array_like
        Line-of-sight closing speed :math:`v_{\\text{close}}` (:math:`\\text{m/s}`).
    rel_accel : array_like
        Line-of-sight closing acceleration :math:`a_{\\text{close}}` (:math:`\\text{m/s}^2`).
    ttc_2d_val : array_like
        2D constant-velocity TTC (:math:`\\text{s}`).
    miss_distance : array_like
        Predicted closest approach distance :math:`d_{\\text{miss}}` (:math:`\\text{m}`).
    radius : float or array_like, default=2.5
        Collision threshold radius :math:`R` (:math:`\\text{m}`).
    dist_sigma_m : float or array_like, optional
        Pairwise distance uncertainty :math:`\\sigma_d` (:math:`\\text{m}`).
    carriageway_separated : bool or array_like, optional
        Opposing/parallel separated carriageway gate.

    Edge Cases & Stability Guards
    -----------------------------
    - Zero-clearance (:math:`d_{\\text{eff}} \\le 0`) only yields ``0.0`` when closing (:math:`v_{\\text{close}} > 0`)
      and not flagged as ``carriageway_separated`` or high horizon uncertainty.
    """
    dist, v_close, a_close, t2d, miss, rad = map(
        np.asarray, (distance, closing_speed, rel_accel, ttc_2d_val, miss_distance, radius)
    )
    d_eff = np.maximum(dist - rad, 0.0)
    on_corridor = np.isfinite(t2d) | ((miss < rad * 1.25) & (v_close > 0.5))
    if carriageway_separated is not None:
        sep = np.asarray(carriageway_separated, dtype=bool)
        on_corridor = on_corridor & (~sep)

    # Solve 0.5 * a_close * t^2 + v_close * t - d_eff = 0
    disc = v_close**2 + 2.0 * a_close * d_eff
    with np.errstate(divide="ignore", invalid="ignore"):
        sq = np.sqrt(np.maximum(disc, 0.0))
        t1 = (-v_close + sq) / a_close
        t2 = (-v_close - sq) / a_close
    t_quad = np.where((t1 >= 0) & ((t2 < 0) | (t1 <= t2)), t1, np.where(t2 >= 0, t2, np.inf))
    t_lin = np.where(v_close > 0.1, d_eff / np.maximum(v_close, 0.1), np.inf)
    mttc = np.where(np.abs(a_close) < 1e-3, t_lin, np.where(disc >= 0, t_quad, np.inf))

    valid_zero = (d_eff <= 0) & ((v_close > 0.0) | (t2d == 0.0))
    if dist_sigma_m is not None:
        sig = np.asarray(dist_sigma_m, dtype=float)
        valid_zero = valid_zero & ~((sig > 1.8) & (dist > rad * 0.85))
    mttc = np.where(valid_zero, 0.0, mttc)
    return np.where(on_corridor, mttc, np.inf)


def drac_2d(distance, closing_speed, ttc_2d_val, miss_distance, radius=2.5):
    """Deceleration Rate to Avoid a Crash (DRAC, Cooper & Ferguson 1976; Almquist et al. 1991).

    Mathematical Definition
    -----------------------
    .. math::
        \\text{DRAC} = \\begin{cases}
            \\frac{\\max(v_{\\text{close}}, 0)^2}{2 \\max(d - R, 0.25)} & \\text{if on conflict corridor and } v_{\\text{close}} > 0.2\\text{ m/s} \\\\
            0.0 & \\text{otherwise}
        \\end{cases}

    Units: :math:`\\text{m/s}^2`. Values exceeding :math:`3.4\\text{ m/s}^2` (AASHTO comfortable limit) indicate
    significant braking demand; values exceeding :math:`6.0\\text{ m/s}^2` indicate emergency crash-avoidance braking.
    """
    dist, v_close, t2d, miss, rad = map(np.asarray, (distance, closing_speed, ttc_2d_val, miss_distance, radius))
    d_eff = np.maximum(dist - rad, 0.25)
    on_corridor = np.isfinite(t2d) | (miss < rad * 1.35)
    raw = (np.maximum(v_close, 0.0) ** 2) / (2.0 * d_eff)
    return np.where(on_corridor & (v_close > 0.2), raw, 0.0)


def psd_2d_array(
    distance: np.ndarray | float,
    closing_speed: np.ndarray | float,
    radius: np.ndarray | float = 2.5,
    decel_mps2: float = COMFORTABLE_DECEL_MPS2,
) -> np.ndarray:
    """Vectorized 2D Proportion of Stopping Distance (PSD) for arrays or scalars."""
    dist, v_close, rad = map(np.asarray, (distance, closing_speed, radius))
    closing = np.maximum(v_close.astype(float), 0.0)
    d_avail = np.maximum(dist.astype(float) - rad, 0.1)
    d_stop = (closing**2) / (2.0 * max(float(decel_mps2), 0.5))
    raw = np.where(closing > 0.5, d_avail / np.maximum(d_stop, 0.2), 99.0)
    return np.round(np.clip(raw, 0.0, 99.0), 3)


def psd_2d(distance, closing_speed, radius=2.5, acceptable_decel: float = COMFORTABLE_DECEL_MPS2):
    """Proportion of Stopping Distance (PSD, Allen et al. 1978).

    Mathematical Definition
    -----------------------
    Ratio of remaining available clearance :math:`d_{\\text{avail}} = \\max(d - R, 0.1)` to the required
    stopping distance :math:`d_{\\text{stop}} = \\frac{\\max(v_{\\text{close}}, 0)^2}{2 a_{\\text{acc}}}` at the
    acceptable design deceleration rate :math:`a_{\\text{acc}}` (defaulting to the AASHTO standard
    comfortable braking rate :math:`3.4\\text{ m/s}^2` for compatibility with the 18-feature risk schema;
    use :func:`psd_emergency_2d` with :math:`6.0\\text{ m/s}^2` for dry-pavement emergency braking):

    .. math::
        \\text{PSD} = \\text{clip}\\left(\\frac{d_{\\text{avail}}}{\\max(d_{\\text{stop}}, 0.2)},\\; 0.0,\\; 99.0\\right)

    Values :math:`\\text{PSD} < 1.0` indicate that braking at :math:`a_{\\text{acc}}` cannot prevent encroachment.
    """
    return psd_2d_array(distance, closing_speed, radius=radius, decel_mps2=acceptable_decel)


def psd_emergency_2d(distance, closing_speed, radius=2.5, emergency_decel: float = EMERGENCY_DECEL_MPS2):
    """Emergency-Braking Proportion of Stopping Distance using dry-pavement emergency limit (6.0 m/s^2).

    Values :math:`\\text{PSD}_{\\text{emerg}} < 1.0` indicate that even full dry-pavement emergency
    deceleration (:math:`6.0\\text{ m/s}^2`) cannot avoid reaching the conflict zone without evasive steering.
    """
    return psd_2d(distance, closing_speed, radius=radius, acceptable_decel=emergency_decel)


def delta_v_2d(rel_speed, mass_a=1500.0, mass_b=1500.0):
    """Inelastic Kinetic Collision Impulse Severity (:math:`\\Delta V`, Shelby 2011; Laureshyn et al. 2017).

    Mathematical Definition
    -----------------------
    Estimates the instantaneous velocity change (:math:`\\text{km/h}`) experienced by the lighter / more
    vulnerable road user during a hypothetical perfectly inelastic collision:

    .. math::
        \\Delta V_{\\text{lighter}} = 3.6 \\cdot \\|\\mathbf{v}_B - \\mathbf{v}_A\\|_2 \\cdot \\frac{\\max(m_A, m_B)}{m_A + m_B}

    Parameters
    ----------
    rel_speed : array_like
        2D relative speed magnitude :math:`\\|\\mathbf{v}_B - \\mathbf{v}_A\\|_2` (:math:`\\text{m/s}`).
    mass_a, mass_b : float or array_like
        Masses of road users A and B (:math:`\\text{kg}`).
    """
    rv = np.asarray(rel_speed, dtype=float)
    ma = np.asarray(mass_a, dtype=float)
    mb = np.asarray(mass_b, dtype=float)
    heavier = np.maximum(ma, mb)
    dv_mps = rv * (heavier / np.maximum(ma + mb, 1.0))
    return np.round(dv_mps * 3.6, 1)


def ttc_uncertainty_2d(distance, closing_speed, dist_sigma_m=0.25, vel_sigma_mps=0.20, ttc_val=None):
    """First-order Gaussian uncertainty propagation for Time-to-Collision (:math:`\\sigma_{\\text{TTC}}`).

    Mathematical Definition
    -----------------------
    For :math:`\\text{TTC} = d / v_{\\text{close}}` with independent positional uncertainty :math:`\\sigma_d`
    and relative velocity uncertainty :math:`\\sigma_v`, first-order Taylor expansion gives:

    .. math::
        \\sigma_{\\text{TTC}} = \\text{TTC} \\cdot \\sqrt{
            \\left(\\frac{\\sigma_d}{\\max(d, 0.5)}\\right)^2 +
            \\left(\\frac{\\sigma_v}{\\max(v_{\\text{close}}, 0.5)}\\right)^2
        }

    Also computes a normalized confidence score :math:`c_{\\text{TTC}} \\in [0, 1]`:

    .. math::
        c_{\\text{TTC}} = \\exp\\left(-0.35 \\frac{\\sigma_{\\text{TTC}}}{\\max(\\text{TTC}, 0.5)}\\right)
                          \\cdot \\exp\\left(-0.15 \\max(\\sigma_d - 0.5, 0)\\right)

    Parameters
    ----------
    distance : array_like
        Pair separation distance :math:`d` (:math:`\\text{m}`).
    closing_speed : array_like
        Pair closing speed :math:`v_{\\text{close}}` (:math:`\\text{m/s}`).
    dist_sigma_m : float or array_like, default=0.25
        Pairwise distance standard deviation :math:`\\sigma_d = \\sqrt{\\sigma_{p,A}^2 + \\sigma_{p,B}^2}` (:math:`\\text{m}`).
    vel_sigma_mps : float or array_like, default=0.20
        Pairwise velocity standard deviation :math:`\\sigma_v = \\sqrt{\\sigma_{v,A}^2 + \\sigma_{v,B}^2}` (:math:`\\text{m/s}`).
    ttc_val : array_like, optional
        Evaluated TTC (:math:`\\text{s}`). If omitted, computed as ``distance / closing_speed`` when closing.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(ttc_sigma_s, ttc_confidence)`` where ``ttc_sigma_s`` is in seconds (capped at 30.0 s for finite TTC,
        ``np.inf`` when TTC is infinite) and ``ttc_confidence`` is in :math:`[0, 1]`.
    """
    d = np.asarray(distance, dtype=float)
    vc = np.asarray(closing_speed, dtype=float)
    sd = np.maximum(np.asarray(dist_sigma_m, dtype=float), 0.0)
    sv = np.maximum(np.asarray(vel_sigma_mps, dtype=float), 0.0)

    if ttc_val is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            ttc = np.where(vc > 0.1, np.maximum(d, 0.0) / np.maximum(vc, 0.1), np.inf)
    else:
        ttc = np.asarray(ttc_val, dtype=float)

    rel_d = sd / np.maximum(d, 0.5)
    rel_v = sv / np.maximum(np.abs(vc), 0.5)
    rel_err = np.hypot(rel_d, rel_v)

    ttc_eff = np.where(np.isfinite(ttc), np.maximum(ttc, 0.15), np.nan)
    with np.errstate(invalid="ignore"):
        sigma_ttc = np.where(np.isfinite(ttc), np.clip(ttc_eff * rel_err, 0.0, 30.0), np.inf)

    conf = np.exp(-0.35 * np.clip(rel_err, 0.0, 10.0)) * np.exp(-0.15 * np.maximum(sd - 0.5, 0.0))
    conf = np.clip(np.nan_to_num(conf, nan=0.5), 0.0, 1.0)
    return sigma_ttc, conf


def collision_probability_2d(ttc_2d_val, miss_distance, t_closest, closing_speed,
                             radius=2.5, sigma_lat: float = 0.85):
    """Continuous 2D collision probability :math:`P_{\\text{coll}} \\in [0, 1]` combining lateral clearance and urgency.

    Mathematical Definition
    -----------------------
    Combines Gaussian lateral encroachment likelihood with exponential time-to-closest-approach decay:

    .. math::
        P_{\\text{lat}} = \\exp\\left(-\\frac{\\max(d_{\\text{miss}} - R, 0)^2}{2\\sigma_{\\text{lat}}^2}\\right), \\quad
        P_{\\text{time}} = \\exp\\left(-\\frac{\\max(t_{\\text{eff}}, 0)}{2.2}\\right), \\quad
        P_{\\text{coll}} = P_{\\text{lat}} \\cdot P_{\\text{time}}
    """
    t2d, miss, tc, v_close, rad = map(np.asarray, (ttc_2d_val, miss_distance, t_closest, closing_speed, radius))
    clearance = np.maximum(miss - rad, 0.0)
    p_lat = np.exp(-0.5 * (clearance / max(sigma_lat, 1e-3)) ** 2)
    t_eff = np.where(np.isfinite(t2d), t2d, np.where(v_close > 0.5, tc, np.inf))
    p_time = np.where(np.isfinite(t_eff), np.exp(-np.maximum(t_eff, 0.0) / 2.2), 0.0)
    overlap = (t2d == 0.0)
    prob = np.where(overlap, 1.0, np.where(v_close > 0.2, p_lat * p_time, 0.0))
    return np.clip(prob, 0.0, 1.0)
