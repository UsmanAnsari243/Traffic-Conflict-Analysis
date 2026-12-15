"""Extreme Value Theory (Peak-Over-Threshold GPD) with runs declustering, a bootstrap goodness-of-fit test,
and extended surrogate safety indicators.

Computes crash-proximity tail indicators and impact severity metrics:
  - MTTC, DRAC, PSD (Proportion of Stopping Distance), TTC_OBB
  - Kinetic collision severity (Delta-V km/h) and VRU vulnerability weighting
  - Temporally declustered Peak-Over-Threshold Generalized Pareto Distribution (GPD) severe-conflict rate
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import genpareto, kstest

# Nominal vehicle / VRU mass (kg) for kinetic collision impulse (Delta-V) estimation
CLASS_MASS_KG: dict[str, float] = {
    "person": 75.0,
    "bicycle": 90.0,
    "motorcycle": 260.0,
    "car": 1500.0,
    "truck": 12000.0,
    "bus": 15000.0,
    "ego_vehicle": 1500.0,
}
VRU_CLASSES = frozenset({"person", "bicycle", "motorcycle"})
COMFORTABLE_DECEL_MPS2 = 3.4  # AASHTO standard comfortable design braking threshold (Allen et al., 1978)
EMERGENCY_DECEL_MPS2 = 6.0    # Dry-pavement emergency crash-avoidance braking threshold


def _mass_of(cls_name: Any) -> float:
    return CLASS_MASS_KG.get(str(cls_name).lower(), 1500.0)


def enrich_safety_indicators(pairs: pd.DataFrame) -> pd.DataFrame:
    """Attach PSD, emergency PSD, Delta-V (km/h), VRU involvement flag, and Severity Score to pair rows."""
    if pairs.empty:
        return pairs
    out = pairs.copy()

    # Proportion of Stopping Distance (PSD, Allen et al. 1978):
    # - psd: remaining gap vs AASHTO comfortable design stopping distance (3.4 m/s^2, preserved for 18-feature schema)
    # - psd_emergency: remaining gap vs dry-pavement emergency stopping distance (6.0 m/s^2)
    if {"closing_speed", "distance"} <= set(out.columns):
        closing = np.maximum(out["closing_speed"].to_numpy(dtype=float), 0.0)
        rad = out["collision_radius"].to_numpy(dtype=float) if "collision_radius" in out.columns else 2.5
        dist = np.maximum(out["distance"].to_numpy(dtype=float) - rad, 0.1)
        stopping_dist_comf = (closing ** 2) / (2.0 * COMFORTABLE_DECEL_MPS2)
        stopping_dist_emerg = (closing ** 2) / (2.0 * EMERGENCY_DECEL_MPS2)
        psd = np.where(closing > 0.5, dist / np.maximum(stopping_dist_comf, 0.2), 99.0)
        psd_emerg = np.where(closing > 0.5, dist / np.maximum(stopping_dist_emerg, 0.2), 99.0)
        out["psd"] = np.round(np.clip(psd, 0.0, 99.0), 3)
        out["psd_emergency"] = np.round(np.clip(psd_emerg, 0.0, 99.0), 3)
    else:
        out["psd"] = 99.0
        out["psd_emergency"] = 99.0

    # Kinetic Delta-V experienced by the lighter / more vulnerable road user on hypothetical impact
    if {"vx_a", "vx_b", "vy_a", "vy_b"} <= set(out.columns):
        dvx = (out["vx_b"] - out["vx_a"]).to_numpy(dtype=float)
        dvy = (out["vy_b"] - out["vy_a"]).to_numpy(dtype=float)
        rel_v = np.hypot(dvx, dvy)
    elif "closing_speed" in out.columns:
        rel_v = np.abs(out["closing_speed"].to_numpy(dtype=float))
    else:
        rel_v = np.zeros(len(out), dtype=float)

    if "cls_a" in out.columns and "cls_b" in out.columns:
        ma = np.array([_mass_of(c) for c in out["cls_a"]], dtype=float)
        mb = np.array([_mass_of(c) for c in out["cls_b"]], dtype=float)
        vru = np.array(
            [(str(a).lower() in VRU_CLASSES) or (str(b).lower() in VRU_CLASSES)
             for a, b in zip(out["cls_a"], out["cls_b"])],
            dtype=bool,
        )
    else:
        ma = np.full(len(out), 1500.0)
        mb = np.full(len(out), 1500.0)
        vru = np.zeros(len(out), dtype=bool)

    heavier = np.maximum(ma, mb)
    delta_v_mps = rel_v * (heavier / np.maximum(ma + mb, 1.0))
    out["delta_v_kmh"] = np.round(delta_v_mps * 3.6, 1)
    out["vru_involved"] = vru
    return out


def decluster_exceedances(
    t: np.ndarray,
    values: np.ndarray,
    threshold: float,
    pair_ids: np.ndarray | None = None,
    min_gap_s: float = 1.5,
) -> np.ndarray:
    """Runs-method temporal declustering for Peak-Over-Threshold (POT) GPD exceedances (Coles 2001; Zheng et al. 2014).

    Groups consecutive threshold exceedances (:math:`X_i > u`) per interacting pair that are separated by
    less than ``min_gap_s`` seconds into a single conflict cluster, returning only the cluster maxima
    :math:`Y_k = \\max_{i \\in C_k}(X_i - u)` so correlated 10-30 Hz trajectory frames are never treated as i.i.d.
    """
    t_arr = np.asarray(t, dtype=float)
    v_arr = np.asarray(values, dtype=float)
    mask = np.isfinite(v_arr) & (v_arr > threshold)
    if not np.any(mask):
        return np.empty(0, dtype=float)

    t_exc = t_arr[mask]
    exc = v_arr[mask] - threshold
    if pair_ids is not None:
        pids = np.asarray(pair_ids)[mask]
    else:
        pids = np.zeros(len(exc), dtype=int)

    df = pd.DataFrame({"pid": pids, "t": t_exc, "exc": exc}).sort_values(["pid", "t"], kind="mergesort")
    new_cluster = (df["pid"] != df["pid"].shift(1)) | (df["t"].diff().fillna(1e9) > float(min_gap_s))
    df["cluster_id"] = new_cluster.cumsum()
    peaks = df.groupby("cluster_id", sort=False)["exc"].max().to_numpy(dtype=float)
    return peaks


TTC_THRESHOLD_S = 3.5
DRAC_THRESHOLD = 1.5
SEVERE_TTC_S = 1.0
MIN_EXCEEDANCES = 8
MIN_EXPOSURE_S = 60.0


def _declustered(conv: pd.DataFrame, values: np.ndarray, threshold: float) -> np.ndarray:
    """Threshold first, then one maximum per run of exceedances of the same pair (runs declustering, Coles 2001 ch. 5)."""
    ids = [c for c in ("scene_id", "track_id_a", "track_id_b") if c in conv.columns]
    pair = conv.groupby(ids, sort=False).ngroup().to_numpy() if ids else None
    return decluster_exceedances(conv["t"].to_numpy(dtype=float), values, threshold, pair_ids=pair)


def fit_tail(exceedances: np.ndarray, *, bootstrap: int = 200, seed: int = 0) -> dict[str, Any]:
    """GPD fit to declustered exceedances, with the reason when it should not be used.

    The goodness-of-fit p-value is a parametric bootstrap of the Kolmogorov-Smirnov distance: the usual table
    assumes the parameters were not estimated from the same sample, and then almost never rejects.
    """
    x = np.asarray(exceedances, dtype=float)
    out: dict[str, Any] = {"exceedances": int(len(x)), "shape": None, "scale": None, "gof_p_value": None, "reason": None}
    if len(x) < MIN_EXCEEDANCES:
        out["reason"] = f"fewer than {MIN_EXCEEDANCES} independent exceedances ({len(x)})"
        return out
    if float(np.std(x)) <= 1e-3:
        out["reason"] = "the exceedances are all the same"
        return out

    def fit(sample):
        shape, _, scale = genpareto.fit(sample, floc=0)
        return float(shape), float(scale)

    def distance(sample, shape, scale):
        return float(kstest(sample, "genpareto", args=(shape, 0.0, scale)).statistic)

    try:
        shape, scale = fit(x)
        if not (np.isfinite(shape) and np.isfinite(scale) and scale > 0):
            out["reason"] = "the fit did not converge"
            return out
        out.update(shape=round(shape, 4), scale=round(scale, 4))
        if shape < -0.5:            # maximum likelihood is irregular below this (Smith 1985)
            out["reason"] = f"fitted shape {shape:.2f} is below -0.5, where the estimate is not reliable"
            return out
        observed = distance(x, shape, scale)
        rng = np.random.default_rng(seed)
        worse = 0
        for _ in range(bootstrap):
            sample = genpareto.rvs(shape, scale=scale, size=len(x), random_state=rng)
            worse += distance(sample, *fit(sample)) >= observed
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        out["reason"] = f"the fit failed: {type(exc).__name__}: {exc}"
        return out
    out["gof_p_value"] = round((worse + 1) / (bootstrap + 1), 4)
    if out["gof_p_value"] < 0.05:
        out["reason"] = f"the fitted tail does not match the data (p = {out['gof_p_value']})"
    return out


def _rate(tail: dict[str, Any], beyond: float, exposure_s: float) -> float | None:
    """Exceedances per hour that go at least `beyond` past the threshold, according to the fitted tail."""
    if tail["reason"] or exposure_s < MIN_EXPOSURE_S:
        return None
    share = float(genpareto.sf(beyond, tail["shape"], scale=tail["scale"]))
    return round(tail["exceedances"] * 3600.0 / exposure_s * share, 3)


def _not_estimated(method: str, reason: str) -> dict[str, Any]:
    return {
        "evt_method": method, "severe_tail_rate_per_hr": None, "high_risk_rate_per_hr": None,
        "max_drac_ms2": None, "min_mttc_s": None, "min_psd": None, "peak_delta_v_kmh": None, "vru_events": 0,
        "gpd_samples": 0, "declustered_exceedances": 0, "crash_prob_gpd": None, "physical_severe_rate_per_hr": None,
        "ks_p_value": None, "extrapolation_valid": False, "annualized_crash_valid": False,
        "observation_duration_s": None, "overlap_rows_excluded": 0, "ttc_tail": None, "drac_tail": None,
        "evt_warning": reason,
    }


def evt_safety_summary(pairs: pd.DataFrame, events: pd.DataFrame | None = None,
                       duration_s: float | None = None) -> dict[str, Any]:
    """Peaks-over-threshold summary of one video (or scene).

    Two separate tails, never averaged: time to collision below 3.5 s (from which the crash probability
    P(TTC <= 0 | TTC < 3.5) and the rate of TTC below 1 s follow) and required deceleration above 1.5 m/s^2.
    `duration_s` is the length of the footage, the exposure every rate is per; without it the span of the pair
    rows is used. A number that cannot be estimated is None, with the reason in `evt_warning`.
    """
    if pairs is None or pairs.empty or "t" not in pairs.columns:
        return _not_estimated("insufficient_samples", "Insufficient trajectory samples for EVT analysis.")

    p = enrich_safety_indicators(pairs) if "psd" not in pairs.columns else pairs
    if "carriageway_separated" in p.columns:
        p = p[~p["carriageway_separated"].astype(bool)]
    if "pair_validity" in p.columns:
        p = p[~p["pair_validity"].astype(str).isin({
            "opposing_carriageway_separated",
            "horizon_compressed",
            "out_of_range",
            "geometrically_inconsistent",
        })]
    if p.empty:
        return _not_estimated("no_eligible_pairs", "No eligible non-separated conflict pairs for EVT analysis.")

    exposure = float(p["t"].max() - p["t"].min()) if duration_s is None else float(duration_s)
    conv = p[p["closing_speed"] > 0.3] if "closing_speed" in p.columns else p

    ttc_col = "ttc_2d" if "ttc_2d" in conv.columns else "ttc"
    ttc = conv[ttc_col].to_numpy(dtype=float) if ttc_col in conv.columns else np.full(len(conv), np.inf)
    drac = conv["drac"].to_numpy(dtype=float) if "drac" in conv.columns else np.zeros(len(conv))
    # TTC of exactly 0 is two footprints already overlapping: a measurement, not a point on the approach tail
    ttc_excess = np.where(np.isfinite(ttc) & (ttc > 0), TTC_THRESHOLD_S - ttc, -1.0)

    ttc_tail = fit_tail(_declustered(conv, ttc_excess, 0.0))
    drac_tail = fit_tail(_declustered(conv, np.where(np.isfinite(drac), drac, 0.0), DRAC_THRESHOLD))
    severe = _rate(ttc_tail, TTC_THRESHOLD_S - SEVERE_TTC_S, exposure)
    drac_tail["severe_rate_per_hr"] = _rate(drac_tail, EMERGENCY_DECEL_MPS2 - DRAC_THRESHOLD, exposure)
    crash = None
    if severe is not None:
        crash = round(float(genpareto.sf(TTC_THRESHOLD_S, ttc_tail["shape"], scale=ttc_tail["scale"])), 6)
    ttc_tail.update(severe_rate_per_hr=severe, crash_probability=crash)

    ev = events if events is not None else pd.DataFrame()
    high_rate = None
    if exposure >= MIN_EXPOSURE_S:
        n_high = int((ev["risk_peak"] >= 60.0).sum()) if len(ev) and "risk_peak" in ev.columns else 0
        high_rate = round(n_high * 3600.0 / exposure, 1)

    n = ttc_tail["exceedances"]
    reason = ttc_tail["reason"]
    if not reason and exposure < MIN_EXPOSURE_S:
        reason = f"the footage is {exposure:.1f} s long; hourly figures need at least {MIN_EXPOSURE_S:.0f} s"
    annual = severe is not None and exposure >= 3600.0 and n >= 15
    if reason:
        warning = f"Crash-tail figures not estimable: {reason}."
    elif not annual:
        warning = "Short observation window: the rates describe this footage, not a yearly crash frequency."
    else:
        warning = None

    max_drac = float(np.nanmax(drac)) if len(drac) else 0.0
    mttc_fin = conv.loc[np.isfinite(conv["mttc"]), "mttc"] if len(conv) and "mttc" in conv.columns else pd.Series(dtype=float)
    psd_fin = conv.loc[conv["psd"] < 90.0, "psd"] if len(conv) and "psd" in conv.columns else pd.Series(dtype=float)
    peak_dv = float(conv["delta_v_kmh"].max()) if len(conv) and "delta_v_kmh" in conv.columns else 0.0

    vru_ev = 0
    if len(ev) and {"track_id_a", "track_id_b"} <= set(ev.columns) and "vru_involved" in p.columns:
        vru_pairs = set(p.loc[p["vru_involved"].astype(bool), ["track_id_a", "track_id_b"]].itertuples(index=False, name=None))
        vru_ev = sum(
            1 for r in ev.itertuples()
            if (int(r.track_id_a), int(r.track_id_b)) in vru_pairs
            or (int(r.track_id_b), int(r.track_id_a)) in vru_pairs
        )

    return {
        "evt_method": "pot_gpd" if severe is not None else "not_estimable",
        "severe_tail_rate_per_hr": severe,
        "high_risk_rate_per_hr": high_rate,
        "max_drac_ms2": round(max_drac, 2),
        "min_mttc_s": round(float(mttc_fin.min()), 2) if len(mttc_fin) else None,
        "min_psd": round(float(psd_fin.min()), 2) if len(psd_fin) else None,
        "peak_delta_v_kmh": round(peak_dv, 1),
        "vru_events": int(vru_ev),
        "gpd_samples": int(n),
        "declustered_exceedances": int(n),
        "crash_prob_gpd": crash,
        "physical_severe_rate_per_hr": severe,
        "ks_p_value": ttc_tail["gof_p_value"],
        "extrapolation_valid": severe is not None,
        "annualized_crash_valid": bool(annual),
        "observation_duration_s": round(exposure, 1),
        "overlap_rows_excluded": int((ttc == 0).sum()),
        "ttc_tail": ttc_tail,
        "drac_tail": drac_tail,
        "evt_warning": warning,
    }
