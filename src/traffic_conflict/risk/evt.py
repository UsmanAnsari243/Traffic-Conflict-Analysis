"""Extreme Value Theory (Peak-Over-Threshold GPD) with Runs-Method Temporal Declustering,
Kolmogorov-Smirnov Goodness-of-Fit Diagnostics, and Extended Surrogate Safety Indicators.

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


def _decluster_physical(conv: pd.DataFrame, min_gap_s: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Extract independent peak exceedances (ttc_eff and drac) declustered via runs method per pair."""
    ttc_cols = [c for c in ("ttc_2d", "ttc_obb", "ttc", "mttc") if c in conv.columns]
    if ttc_cols:
        mat = np.column_stack([
            np.where(np.isfinite(conv[c].to_numpy(dtype=float)), conv[c].to_numpy(dtype=float), np.inf)
            for c in ttc_cols
        ])
        ttc_eff = np.min(mat, axis=1)
    else:
        ttc_eff = np.full(len(conv), np.inf, dtype=float)
    drac = conv["drac"].to_numpy(dtype=float) if "drac" in conv.columns else np.zeros(len(conv), dtype=float)

    if len(conv) == 0:
        return ttc_eff, drac
    if {"track_id_a", "track_id_b"} <= set(conv.columns):
        t_vals = conv["t"].to_numpy(dtype=float) if "t" in conv.columns else np.arange(len(conv), dtype=float) * 0.1
        work = pd.DataFrame({
            "a": conv["track_id_a"].to_numpy(),
            "b": conv["track_id_b"].to_numpy(),
            "t": t_vals,
            "ttc_eff": ttc_eff,
            "drac": drac,
        }).sort_values(["a", "b", "t"], kind="mergesort")
        new_cl = (
            (work["a"] != work["a"].shift(1))
            | (work["b"] != work["b"].shift(1))
            | (work["t"].diff().fillna(1e9) > float(min_gap_s))
        )
        work["cid"] = new_cl.cumsum()
        by_cl = work.groupby("cid", sort=False).agg(ttc_eff=("ttc_eff", "min"), drac=("drac", "max"))
        return by_cl["ttc_eff"].to_numpy(dtype=float), by_cl["drac"].to_numpy(dtype=float)
    return ttc_eff, drac


def evt_safety_summary(pairs: pd.DataFrame, events: pd.DataFrame | None = None) -> dict[str, Any]:
    """Fit Peak-Over-Threshold Generalized Pareto (GPD) tail metrics across a scene/video.

    Fits physical POT GPD over temporally declustered negated TTC (-ttc_eff above -3.5 s) and
    DRAC (> 1.5 m/s^2) to estimate crash extrapolation (`crash_prob_gpd`, `physical_severe_rate_per_hr`),
    with Kolmogorov-Smirnov goodness-of-fit p-value (`ks_p_value`), `extrapolation_valid` guarding
    short clips (< 60 s or < 8 exceedances), and `annualized_crash_valid` guarding annualized crash
    frequency claims whenever observation duration < 3600 s or declustered exceedances < 15.
    """
    if pairs is None or pairs.empty or "t" not in pairs.columns:
        return {
            "evt_method": "insufficient_samples",
            "severe_tail_rate_per_hr": 0.0,
            "high_risk_rate_per_hr": 0.0,
            "max_drac_ms2": 0.0,
            "min_mttc_s": None,
            "min_psd": None,
            "peak_delta_v_kmh": 0.0,
            "vru_events": 0,
            "gpd_samples": 0,
            "declustered_exceedances": 0,
            "crash_prob_gpd": 0.0,
            "physical_severe_rate_per_hr": 0.0,
            "ks_p_value": None,
            "extrapolation_valid": False,
            "annualized_crash_valid": False,
            "evt_warning": "Insufficient trajectory samples for EVT analysis.",
        }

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
        return {
            "evt_method": "no_eligible_pairs",
            "severe_tail_rate_per_hr": 0.0,
            "high_risk_rate_per_hr": 0.0,
            "max_drac_ms2": 0.0,
            "min_mttc_s": None,
            "min_psd": None,
            "peak_delta_v_kmh": 0.0,
            "vru_events": 0,
            "gpd_samples": 0,
            "declustered_exceedances": 0,
            "crash_prob_gpd": 0.0,
            "physical_severe_rate_per_hr": 0.0,
            "ks_p_value": None,
            "extrapolation_valid": False,
            "annualized_crash_valid": False,
            "evt_warning": "No eligible non-separated conflict pairs for EVT analysis.",
        }

    t_span_s = max(float(p["t"].max() - p["t"].min()), 1.0)
    hr_scale = 3600.0 / t_span_s

    ev = events if events is not None else pd.DataFrame()
    n_high = int((ev["risk_peak"] >= 60.0).sum()) if len(ev) and "risk_peak" in ev.columns else 0
    high_rate_hr = round(n_high * hr_scale, 1)

    conv = p[p["closing_speed"] > 0.3] if "closing_speed" in p.columns else p

    # 1. Runs-method temporally declustered POT GPD over negated TTC (-ttc_eff > -3.5 s) and DRAC (> 1.5 m/s^2)
    ttc_decl, drac_decl = _decluster_physical(conv, min_gap_s=1.5)
    fin_ttc = ttc_decl[np.isfinite(ttc_decl) & (ttc_decl >= 0.0) & (ttc_decl < 3.5)]
    exc_ttc = 3.5 - fin_ttc
    exc_drac = drac_decl[np.isfinite(drac_decl) & (drac_decl > 1.5)] - 1.5

    crash_prob_gpd = 0.0
    phys_severe_hr = 0.0
    phys_gpd_fitted = False
    phys_gpd_n = 0
    ks_p_value: float | None = None

    if len(exc_ttc) >= 8 and float(np.std(exc_ttc)) > 1e-3:
        try:
            c_t, _, scale_t = genpareto.fit(exc_ttc, floc=0)
            if np.isfinite(c_t) and np.isfinite(scale_t) and scale_t > 0:
                crash_prob_ttc = float(np.clip(genpareto.sf(3.5, c_t, loc=0, scale=scale_t), 0.0, 1.0))
                p_sev_ttc = float(np.clip(genpareto.sf(2.5, c_t, loc=0, scale=scale_t), 0.0, 1.0))  # TTC < 1.0 s
                crash_prob_gpd = crash_prob_ttc
                phys_severe_hr = float(np.clip(len(exc_ttc) * hr_scale * p_sev_ttc, 0.0, 2000.0))
                phys_gpd_fitted = True
                phys_gpd_n = int(len(exc_ttc))
                ks_res = kstest(exc_ttc, "genpareto", args=(c_t, 0.0, scale_t))
                ks_p_value = round(float(ks_res.pvalue), 4) if np.isfinite(ks_res.pvalue) else None
        except Exception:
            pass

    if len(exc_drac) >= 8 and float(np.std(exc_drac)) > 1e-3:
        try:
            c_d, _, scale_d = genpareto.fit(exc_drac, floc=0)
            if np.isfinite(c_d) and np.isfinite(scale_d) and scale_d > 0:
                p_sev_drac = float(np.clip(genpareto.sf(6.0 - 1.5, c_d, loc=0, scale=scale_d), 0.0, 1.0))
                p_crash_drac = float(np.clip(genpareto.sf(8.0 - 1.5, c_d, loc=0, scale=scale_d), 0.0, 1.0))
                drac_rate = float(np.clip(len(exc_drac) * hr_scale * p_sev_drac, 0.0, 2000.0))
                if not phys_gpd_fitted:
                    crash_prob_gpd = p_crash_drac
                    phys_severe_hr = drac_rate
                    phys_gpd_fitted = True
                    phys_gpd_n = int(len(exc_drac))
                    ks_res = kstest(exc_drac, "genpareto", args=(c_d, 0.0, scale_d))
                    ks_p_value = round(float(ks_res.pvalue), 4) if np.isfinite(ks_res.pvalue) else None
                else:
                    crash_prob_gpd = max(crash_prob_gpd, 0.5 * (crash_prob_gpd + p_crash_drac))
                    phys_severe_hr = max(phys_severe_hr, drac_rate)
                    phys_gpd_n = max(phys_gpd_n, int(len(exc_drac)))
        except Exception:
            pass

    if not phys_gpd_fitted:
        n_phys_sev = int(((np.isfinite(ttc_decl) & (ttc_decl < 1.0)) | (drac_decl >= 6.0)).sum())
        phys_severe_hr = float(n_phys_sev * hr_scale)
        if len(ttc_decl):
            crash_prob_gpd = float((np.isfinite(ttc_decl) & (ttc_decl <= 0.05)).mean())

    # 2. Event-severity GPD fallback / risk-tail rate
    severe_tail_hr = 0.0
    evt_method = "empirical_short_window"
    risk_gpd_n = 0
    risk_gpd_fitted = False
    if len(ev) and "risk_peak" in ev.columns:
        exc_r = ev.loc[ev["risk_peak"] > 30.0, "risk_peak"].to_numpy(dtype=float) - 30.0
        risk_gpd_n = int(len(exc_r))
        if risk_gpd_n >= 8 and float(np.std(exc_r)) > 1e-3:
            try:
                c, _, scale = genpareto.fit(exc_r, floc=0)
                if np.isfinite(c) and np.isfinite(scale) and scale > 0:
                    p_tail = float(genpareto.sf(75.0 - 30.0, c, loc=0, scale=scale))
                    severe_tail_hr = float(np.clip(risk_gpd_n * hr_scale * p_tail, 0.0, 2000.0))
                    risk_gpd_fitted = True
                    evt_method = "pot_gpd"
                    if ks_p_value is None:
                        ks_res = kstest(exc_r, "genpareto", args=(c, 0.0, scale))
                        ks_p_value = round(float(ks_res.pvalue), 4) if np.isfinite(ks_res.pvalue) else None
            except Exception:
                evt_method = "empirical_fallback"
        if not risk_gpd_fitted:
            n_sev = int((ev["risk_peak"] >= 75.0).sum())
            severe_tail_hr = float(n_sev * hr_scale)

    gpd_n = phys_gpd_n if phys_gpd_fitted else risk_gpd_n
    if phys_gpd_fitted:
        evt_method = "pot_gpd"
        severe_tail_hr = max(severe_tail_hr, phys_severe_hr) if risk_gpd_fitted else phys_severe_hr

    extrapolation_valid = bool(t_span_s >= 60.0 and gpd_n >= 8)
    annualized_crash_valid = bool(t_span_s >= 3600.0 and gpd_n >= 15 and (ks_p_value is None or ks_p_value >= 0.05))

    evt_warning: str | None = None
    if not annualized_crash_valid:
        reasons = []
        if t_span_s < 3600.0:
            reasons.append(f"observation_duration_s={t_span_s:.1f}s < 3600s")
        if gpd_n < 15:
            reasons.append(f"declustered_exceedances={gpd_n} < 15")
        if ks_p_value is not None and ks_p_value < 0.05:
            reasons.append(f"ks_p_value={ks_p_value:.4f} < 0.05")
        evt_warning = (
            "Annualized crash extrapolation is statistically unvalidated on short windows ("
            + ", ".join(reasons)
            + "); interpret rates as local short-window conflict intensity only."
        )

    # Guard short dashcam clips (< 30 s) against statistically invalid hourly GPD blowups
    if t_span_s < 30.0:
        evt_method = "empirical_short_window"
        n_sev_ev = int((ev["risk_peak"] >= 75.0).sum()) if len(ev) and "risk_peak" in ev.columns else 0
        n_sev_ph = int(((np.isfinite(ttc_decl) & (ttc_decl < 1.0)) | (drac_decl >= 6.0)).sum())
        severe_tail_hr = float(min(severe_tail_hr, max(n_sev_ev, n_sev_ph) * hr_scale, 360.0))
        phys_severe_hr = float(min(phys_severe_hr, n_sev_ph * hr_scale, 360.0))
    elif not extrapolation_valid:
        severe_tail_hr = float(min(severe_tail_hr, 500.0))
        phys_severe_hr = float(min(phys_severe_hr, 500.0))

    # Worst-case surrogate kinematic telemetry across converging frames
    max_drac = float(conv["drac"].max()) if len(conv) and "drac" in conv.columns else 0.0
    mttc_fin = conv.loc[np.isfinite(conv["mttc"]), "mttc"] if len(conv) and "mttc" in conv.columns else pd.Series(dtype=float)
    min_mttc = round(float(mttc_fin.min()), 2) if len(mttc_fin) else None
    psd_fin = conv.loc[conv["psd"] < 90.0, "psd"] if len(conv) and "psd" in conv.columns else pd.Series(dtype=float)
    min_psd = round(float(psd_fin.min()), 2) if len(psd_fin) else None
    peak_dv = float(conv["delta_v_kmh"].max()) if len(conv) and "delta_v_kmh" in conv.columns else 0.0

    vru_ev = 0
    if len(ev) and {"track_id_a", "track_id_b"} <= set(ev.columns):
        vru_pairs = set(p.loc[p["vru_involved"].astype(bool), ["track_id_a", "track_id_b"]].itertuples(index=False, name=None))
        vru_ev = sum(
            1 for r in ev.itertuples()
            if (int(r.track_id_a), int(r.track_id_b)) in vru_pairs
            or (int(r.track_id_b), int(r.track_id_a)) in vru_pairs
        )

    return {
        "evt_method": evt_method,
        "severe_tail_rate_per_hr": round(severe_tail_hr, 1),
        "high_risk_rate_per_hr": high_rate_hr,
        "max_drac_ms2": round(max_drac, 2),
        "min_mttc_s": min_mttc,
        "min_psd": min_psd,
        "peak_delta_v_kmh": round(peak_dv, 1),
        "vru_events": int(vru_ev),
        "gpd_samples": int(gpd_n),
        "declustered_exceedances": int(gpd_n),
        "crash_prob_gpd": round(float(np.clip(crash_prob_gpd, 0.0, 1.0)), 6),
        "physical_severe_rate_per_hr": round(phys_severe_hr, 1),
        "ks_p_value": ks_p_value,
        "extrapolation_valid": extrapolation_valid,
        "annualized_crash_valid": annualized_crash_valid,
        "evt_warning": evt_warning,
    }
