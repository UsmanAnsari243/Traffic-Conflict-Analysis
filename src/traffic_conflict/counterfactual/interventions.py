"""Modifies trajectories (slow down, delay), models follower waves, and re-scores counterfactual risk."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd


def _retime(traj, track_id, t0, tau_of_t):
    """Replay one vehicle along its ORIGINAL path, but at warped times tau(t)."""
    traj = traj.copy()
    float_cols = [c for c in ["x", "y", "vx", "vy", "speed", "accel", "heading"] if c in traj]
    traj[float_cols] = traj[float_cols].astype(float)          # pandas 3 refuses to write floats into int columns
    m = (traj.track_id == track_id)
    tr = traj[m].sort_values("t")
    after = tr.t >= t0
    tau = tau_of_t(tr.t[after].to_numpy())
    for col in ["x", "y", "vx", "vy"]:
        tr.loc[after, col] = np.interp(tau, tr.t, tr[col])
    if "heading" in tr and len(tr):
        unwrapped = np.unwrap(tr["heading"].to_numpy())
        interp_h = np.interp(tau, tr.t, unwrapped)
        tr.loc[after, "heading"] = (interp_h + np.pi) % (2 * np.pi) - np.pi
    return traj, m, tr, after


def _replay(traj, track_id, t0, tau_of_t, rate_of_t, change_of_rate_of_t):
    """Warp one vehicle's time and keep its motion columns consistent with the new positions.

    With tau the original time shown at time t: velocity = v(tau) * tau', acceleration = a(tau) * tau'^2 + v(tau) * tau''.
    """
    original = traj[traj.track_id == track_id].sort_values("t")
    traj, _m, tr, after = _retime(traj, track_id, t0, tau_of_t)
    t = tr.t[after].to_numpy(dtype=float)
    tau, rate, change = tau_of_t(t), rate_of_t(t), change_of_rate_of_t(t)
    speed_then = np.interp(tau, original.t, original.speed)
    tr.loc[after, ["vx", "vy"]] = tr.loc[after, ["vx", "vy"]].to_numpy(dtype=float) * rate[:, None]
    tr.loc[after, "speed"] = np.hypot(tr.vx[after], tr.vy[after])
    if "accel" in tr:
        tr.loc[after, "accel"] = np.interp(tau, original.t, original.accel) * rate ** 2 + speed_then * change
    traj.loc[tr.index, tr.columns] = tr
    return traj


def slow_down(
    traj: pd.DataFrame,
    track_id: int,
    t0: float,
    factor: float = 0.9,
    *,
    ramp_s: float = 1.0,
    max_decel_mps2: float = 6.0,
) -> pd.DataFrame:
    """'What if vehicle A had smoothly slowed to `factor` x its speed by time t0?'

    The speed factor falls linearly from 1 to `factor` over the `ramp_s` seconds before t0, for longer when that
    would brake harder than `max_decel_mps2`. The position is the integral of that factor from the first sample,
    so the slowed vehicle is never ahead of where it really was. A track that begins during or after the slowdown
    starts at the speed reached by then.
    """
    f_tar = float(np.clip(factor, 0.05, 1.0))
    own = traj[traj.track_id == track_id].sort_values("t")
    if own.empty or f_tar >= 1.0 - 1e-6:
        return traj.copy()

    fastest = float(own.speed.max())
    ramp = max(float(ramp_s), fastest * (1.0 - f_tar) / max(float(max_decel_mps2), 0.5), 1e-3)
    start, first = float(t0) - ramp, float(own.t.min())

    def rate_of_t(t):
        return 1.0 - (1.0 - f_tar) * np.clip((t - start) / ramp, 0.0, 1.0)

    def change_of_rate_of_t(t):
        return np.where((t >= start) & (t < start + ramp), -(1.0 - f_tar) / ramp, 0.0)

    def travelled(t):                   # integral of the speed factor, in seconds of the original drive
        dt = np.maximum(t - start, 0.0)
        in_ramp = np.minimum(dt, ramp)
        return np.minimum(t - start, 0.0) + in_ramp - 0.5 * (1.0 - f_tar) * in_ramp ** 2 / ramp + f_tar * (dt - in_ramp)

    def tau_of_t(t):
        return first + travelled(t) - travelled(first)

    return _replay(traj, track_id, max(start, first), tau_of_t, rate_of_t, change_of_rate_of_t)


def delay(traj: pd.DataFrame, track_id: int, t0: float, seconds: float = 1.0, ramp: float = 4.0,
          *, max_decel_mps2: float = 6.0) -> pd.DataFrame:
    """'What if vehicle A had yielded and arrived `seconds` later?'

    The vehicle eases off from t0 (smoothstep) and then drives its original path and speeds, `seconds` behind where
    it really was. `ramp` is the shortest ease-off; it is lengthened so the vehicle never goes backwards and never
    brakes harder than `max_decel_mps2`.
    """
    own = traj[traj.track_id == track_id]
    fastest = float(own.speed.max()) if len(own) else 0.0
    lag = max(float(seconds), 0.0)
    ramp = max(float(ramp), 1.5 * lag, float(np.sqrt(6.0 * lag * fastest / max_decel_mps2)), 1e-3)

    def part(t):
        return np.clip((t - t0) / ramp, 0.0, 1.0)

    def tau_of_t(t):
        x = part(t)
        return t - lag * x * x * (3 - 2 * x)

    def rate_of_t(t):
        x = part(t)
        return 1.0 - lag * 6 * x * (1 - x) / ramp

    def change_of_rate_of_t(t):
        x = part(t)
        return np.where((t >= t0) & (t < t0 + ramp), -lag * (6 - 12 * x) / ramp ** 2, 0.0)

    return _replay(traj, track_id, t0, tau_of_t, rate_of_t, change_of_rate_of_t)


def simulate_follower_wave(
    traj: pd.DataFrame,
    leader_id: int,
    t0: float,
    *,
    desired_headway_s: float = 1.4,
    min_gap_m: float = 2.5,
    max_decel_mps2: float = 5.5,
) -> tuple[pd.DataFrame, dict]:
    """Let followers that are inside a safe headway behind the slowed vehicle brake once, as it was seen at t0.

    Only followers directly behind `leader_id` (within +-2.2 m lateral lane offset and <= 45 m lon gap,
    aligned within <= 30 deg heading) adjust speed longitudinally, over 1.5 s. It is not a car-following model:
    there is no chain from one follower to the next, and vehicle length is taken as 4.5 m.
    """
    out = traj.copy()
    float_cols = [c for c in ["x", "y", "vx", "vy", "speed", "accel"] if c in out.columns]
    out[float_cols] = out[float_cols].astype(float)

    lead = out[(out.track_id == leader_id) & (out.t >= t0)].sort_values("t")
    if lead.empty:
        return out, {"affected_followers": [], "shockwave_max_decel_mps2": 0.0, "simulation_fidelity": "headway_follower_reaction"}

    l_t0 = lead.iloc[0]
    lx, ly, lspd = float(l_t0.x), float(l_t0.y), float(l_t0.speed)
    lh = float(getattr(l_t0, "heading", np.arctan2(l_t0.vy, l_t0.vx)))
    ux, uy = float(np.cos(lh)), float(np.sin(lh))
    nx, ny = -uy, ux

    # Identify aligned followers near t0 behind leader
    win0 = out[(out.track_id != leader_id) & ((out.t - t0).abs() <= 0.15)]
    affected: list[int] = []
    max_shock_decel = 0.0

    for tid, f0_grp in win0.groupby("track_id"):
        f0 = f0_grp.iloc[0]
        fh = float(getattr(f0, "heading", np.arctan2(f0.vy, f0.vx)))
        hdiff = abs((fh - lh + np.pi) % (2 * np.pi) - np.pi)
        if np.degrees(hdiff) > 30.0:
            continue
        dx, dy = float(f0.x) - lx, float(f0.y) - ly
        lon = dx * ux + dy * uy
        lat = abs(dx * nx + dy * ny)
        # Behind leader (lon < -2m, >= -45m) in same corridor lane (lat <= 2.2m)
        if -45.0 <= lon <= -2.0 and lat <= 2.2 and float(f0.speed) > max(lspd + 0.5, 1.5):
            gap = abs(lon) - 4.5
            req_gap = min_gap_m + float(f0.speed) * desired_headway_s
            if gap < req_gap:
                # Apply smooth proportional speed reduction matching IDM desired gap
                ratio = max(0.45, min(1.0, gap / max(req_gap, 1.0)))
                decel_req = min(max_decel_mps2, ((float(f0.speed) * (1.0 - ratio)) / 1.5))
                max_shock_decel = max(max_shock_decel, decel_req)
                out = slow_down(out, int(tid), t0, factor=round(ratio, 3), ramp_s=1.5, max_decel_mps2=max_decel_mps2)
                affected.append(int(tid))

    meta = {
        "affected_followers": affected,
        "shockwave_max_decel_mps2": round(float(max_shock_decel), 2),
        "simulation_fidelity": "headway_follower_reaction",
        "assumptions": "1D longitudinal headway reaction along aligned lane; downstream signal queues not re-simulated.",
    }
    return out, meta


def _other_pair_risks(pairs: pd.DataFrame, actor_id: int, event_pair_id: str) -> pd.Series:
    """Peak risk per other pair involving `actor_id` (excluding `event_pair_id`)."""
    if pairs is None or pairs.empty or "pair_id" not in pairs.columns or "risk" not in pairs.columns:
        return pd.Series(dtype=float)
    if {"track_id_a", "track_id_b"} <= set(pairs.columns):
        involves = (pairs["track_id_a"] == actor_id) | (pairs["track_id_b"] == actor_id)
    else:
        parts = pairs["pair_id"].astype(str).str.split("_", n=1, expand=True)
        if parts.shape[1] < 2:
            return pd.Series(dtype=float)
        involves = (parts[0] == str(actor_id)) | (parts[1] == str(actor_id))
    other = pairs[involves & (pairs["pair_id"].astype(str) != str(event_pair_id))]
    if other.empty:
        return pd.Series(dtype=float)
    return other.groupby("pair_id")["risk"].max().astype(float)


def compare(traj, event, intervention, score_fn, *, model_follower_wave: bool = True, **kw) -> dict:
    """Apply an intervention to the optimal candidate vehicle, optionally model IDM follower wave, and re-score."""
    a, b = int(event.track_id_a), int(event.track_id_b)
    primary = a if event.speed_a >= event.speed_b else b
    secondary = b if primary == a else a
    t0 = max(event.t_start - 2.0, 0.0)
    t_lo = max(t0 - 2.0, 0.0)
    win_mask = (traj.scene_id == event.scene_id) & (traj.t >= t_lo) & (traj.t <= event.t_end + 3.0)
    win = traj[win_mask]

    before = score_fn(win)
    r0_val = before.loc[before.pair_id == event.pair_id, "risk"].max()
    r0 = 0.0 if np.isnan(r0_val) else float(r0_val)

    def eval_actor(actor_id: int) -> tuple[float, bool, float, dict]:
        if actor_id not in set(win.track_id):
            return r0, False, 0.0, {"affected_followers": [], "simulation_fidelity": "single_agent_replay"}
        mod_traj = intervention(win, actor_id, t0, **kw)
        wave_meta = {"affected_followers": [], "simulation_fidelity": "single_agent_replay"}
        if model_follower_wave:
            mod_traj, wave_meta = simulate_follower_wave(mod_traj, actor_id, t0)
        after = score_fn(mod_traj)
        val = after.loc[after.pair_id == event.pair_id, "risk"].max()
        r_after = 0.0 if np.isnan(val) else float(val)

        other_after = _other_pair_risks(after, actor_id, str(event.pair_id))
        if other_after.empty:
            return r_after, False, 0.0, wave_meta
        other_before = _other_pair_risks(before, actor_id, str(event.pair_id))
        max_sec = float(np.nanmax(other_after.to_numpy(dtype=float)))
        if not np.isfinite(max_sec):
            max_sec = 0.0
        crossed = (other_after >= 30.0) & (other_before.reindex(other_after.index, fill_value=0.0) < 30.0)
        return r_after, bool(crossed.any()), max_sec, wave_meta

    actor = primary
    r1, sec_created, max_sec, w_meta = eval_actor(primary)
    if (r1 >= r0 or sec_created) and secondary in set(win.track_id):
        r1_alt, sec_alt, max_sec_alt, w_meta_alt = eval_actor(secondary)
        if (sec_created and not sec_alt and r1_alt < r0) or (not sec_alt and r1 >= r0 and r1_alt < r1) or (sec_created and sec_alt and r1_alt < r1):
            actor, r1, sec_created, max_sec, w_meta = secondary, r1_alt, sec_alt, max_sec_alt, w_meta_alt

    return {
        "event_id": event.event_id,
        "vehicle": actor,
        "intervention": intervention.__name__,
        "params": kw,
        "risk_before": round(r0, 1),
        "risk_after": round(r1, 1),
        "reduction_pts": round(r0 - r1, 1),
        "reduction_pct": round(100 * (r0 - r1) / max(r0, 1e-9), 1),
        "secondary_risk_created": bool(sec_created),
        "max_secondary_risk": round(float(max_sec), 1),
        "affected_followers": w_meta.get("affected_followers", []),
        "simulation_fidelity": w_meta.get("simulation_fidelity", "single_agent_replay"),
        "assumptions": w_meta.get("assumptions", "Trajectory replay estimates causal sensitivity, not full closed-loop field proof."),
    }


def minimum_slowdown(traj, event, score_fn, target: float, max_cut: float = 0.5, step: float = 0.05) -> dict:
    """Smallest speed reduction (in `step` increments, up to `max_cut`) that brings peak risk under `target`."""
    first = None
    for cut in np.arange(step, max_cut + 1e-9, step):
        r = compare(traj, event, slow_down, score_fn, factor=round(1 - cut, 3))
        first = first or r
        if r["risk_after"] < target:
            return {
                "event_id": r["event_id"], "vehicle": r["vehicle"], "risk_before": r["risk_before"],
                "target": target, "min_slowdown_pct": round(100 * cut), "risk_after": r["risk_after"],
                "simulation_fidelity": r.get("simulation_fidelity", "headway_follower_reaction"),
            }
    return {
        "event_id": first["event_id"], "vehicle": first["vehicle"], "risk_before": first["risk_before"],
        "target": target, "min_slowdown_pct": float("nan"), "risk_after": r["risk_after"],
        "simulation_fidelity": first.get("simulation_fidelity", "headway_follower_reaction"),
    }


def _coerce_signal_event(row: Any, traj: pd.DataFrame) -> SimpleNamespace | None:
    """Normalize an event row or object so ``compare()`` has track IDs, scene, bounds, and speeds."""
    a_raw = getattr(row, "track_id_a", None)
    b_raw = getattr(row, "track_id_b", None)
    if a_raw is None or b_raw is None or pd.isna(a_raw) or pd.isna(b_raw):
        return None
    a = int(a_raw)
    b = int(b_raw)
    default_scene = str(traj["scene_id"].iloc[0]) if "scene_id" in traj.columns and not traj.empty else "scene_0"
    scene_id = str(getattr(row, "scene_id", default_scene) or default_scene)
    pair_id = getattr(row, "pair_id", None)
    if not pair_id:
        pair_id = f"{min(a, b)}_{max(a, b)}"
    t_min = float(traj["t"].min()) if "t" in traj.columns and not traj.empty else 0.0
    t_max = float(traj["t"].max()) if "t" in traj.columns and not traj.empty else 0.0
    t_anchor = getattr(row, "timestamp_s", None)
    t_start = getattr(row, "t_start", None)
    t_end = getattr(row, "t_end", None)
    if t_start is None or pd.isna(t_start):
        t_start = float(t_anchor) if t_anchor is not None and not pd.isna(t_anchor) else t_min
    if t_end is None or pd.isna(t_end):
        t_end = float(t_start) + 1.0 if t_anchor is not None and not pd.isna(t_anchor) else t_max

    def _track_speed(tid: int, attr: str) -> float:
        val = getattr(row, attr, None)
        if val is not None and not pd.isna(val):
            return float(val)
        if "track_id" in traj.columns and "speed" in traj.columns:
            sub = traj.loc[traj["track_id"] == tid, "speed"]
            if not sub.empty:
                return float(np.nanmean(sub.to_numpy(dtype=float)))
        return 0.0

    return SimpleNamespace(
        event_id=getattr(row, "event_id", f"sig_{pair_id}"),
        scene_id=scene_id,
        pair_id=str(pair_id),
        track_id_a=a,
        track_id_b=b,
        speed_a=_track_speed(a, "speed_a"),
        speed_b=_track_speed(b, "speed_b"),
        t_start=float(t_start),
        t_end=float(t_end),
    )


def evaluate_signal_intervention(
    traj: pd.DataFrame,
    events: pd.DataFrame,
    score_fn,
    *,
    affected_track_ids: list[int] | None = None,
    delay_s: float = 2.5,
    signal_source: str | None = None,
) -> dict:
    """Counterfactual estimate for adding a Leading Pedestrian Interval / All-Red clearance delay."""
    if traj is None or traj.empty or events is None or events.empty:
        out = {
            "intervention": f"all_red_or_lpi_delay_{delay_s}s",
            "events_tested": 0,
            "mean_risk_reduction_pts": 0.0,
            "simulation_fidelity": "signal_phase_offset_proxy",
            "assumptions": "Applies uniform phase delay to crossing conflicting vehicles; real signal queue dynamics require SUMO.",
        }
        if signal_source is not None:
            out["signal_source"] = str(signal_source)
        return out
    sub = events.copy()
    if affected_track_ids and {"track_id_a", "track_id_b"} <= set(sub.columns):
        tset = set(map(int, affected_track_ids))
        sub = sub[sub["track_id_a"].isin(tset) | sub["track_id_b"].isin(tset)]
    if sub.empty:
        sub = events.head(3)

    deltas = []
    for row in sub.head(5).itertuples():
        ev = _coerce_signal_event(row, traj)
        if ev is None:
            continue
        res = compare(traj, ev, delay, score_fn, seconds=float(delay_s))
        deltas.append(res["reduction_pts"])
    out = {
        "intervention": f"all_red_or_lpi_delay_{delay_s}s",
        "events_tested": len(deltas),
        "mean_risk_reduction_pts": round(float(np.mean(deltas)), 1) if deltas else 0.0,
        "simulation_fidelity": "signal_phase_offset_proxy",
        "assumptions": "Applies arrival phase offset to active conflict pairs; does not re-simulate multi-cycle platoon progression.",
    }
    if signal_source is not None:
        out["signal_source"] = str(signal_source)
    return out
