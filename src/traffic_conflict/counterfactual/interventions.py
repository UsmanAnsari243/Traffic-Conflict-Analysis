"""Modifies a trajectory (slow down, delay) and re-scores risk."""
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


def slow_down(traj: pd.DataFrame, track_id: int, t0: float, factor: float = 0.9) -> pd.DataFrame:
    """'What if vehicle A had driven at `factor` x its speed from time t0?'"""
    traj, m, tr, after = _retime(traj, track_id, t0, lambda t: t0 + factor * (t - t0))
    tr.loc[after, ["vx", "vy"]] *= factor
    tr["speed"] = np.hypot(tr.vx, tr.vy)
    tr["accel"] = np.gradient(tr.speed, tr.t)
    traj.loc[tr.index, tr.columns] = tr
    return traj


def delay(traj: pd.DataFrame, track_id: int, t0: float, seconds: float = 1.0, ramp: float = 4.0) -> pd.DataFrame:
    """'What if vehicle A had yielded and arrived `seconds` later?'

    The vehicle eases off over `ramp` seconds (smoothly, from t0) and then drives its original path and speeds,
    `seconds` behind where it really was. An instant stop would be physically impossible and the risk model would
    (rightly) read the -100 m/s^2 spike as a crash, so the delay is spread over a gentle slowdown instead.
    """
    def tau_of_t(t):
        x = np.clip((t - t0) / ramp, 0.0, 1.0)
        return t - seconds * x * x * (3 - 2 * x)         # smoothstep: starts and ends with no jerk

    traj, m, tr, after = _retime(traj, track_id, t0, tau_of_t)
    t_after = tr.t[after].to_numpy()
    slope = np.gradient(tau_of_t(t_after), t_after) if len(t_after) > 1 else np.ones(len(t_after))
    tr.loc[after, ["vx", "vy"]] = tr.loc[after, ["vx", "vy"]].to_numpy() * slope[:, None]   # speed follows the time warp
    tr["speed"] = np.hypot(tr.vx, tr.vy)
    tr["accel"] = np.gradient(tr.speed, tr.t)
    traj.loc[tr.index, tr.columns] = tr
    return traj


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


def compare(traj, event, intervention, score_fn, **kw) -> dict:
    """Apply an intervention to the optimal candidate vehicle of an event, re-score ALL pairs involving that actor.

    Preserves surrounding vehicles within 50 m so traffic `density` and closed-loop secondary rear-end
    interactions remain accurate.
    score_fn(traj) -> per-pair-timestep dataframe with pair_id and risk (the normal pipeline).
    """
    a, b = int(event.track_id_a), int(event.track_id_b)
    primary = a if event.speed_a >= event.speed_b else b   # the faster closing vehicle
    secondary = b if primary == a else a
    t0 = max(event.t_start - 2.0, 0.0)              # intervene 2 s before the conflict starts
    t_lo = max(t0 - 2.0, 0.0)
    win_mask = (traj.scene_id == event.scene_id) & (traj.t >= t_lo) & (traj.t <= event.t_end + 3.0)
    win = traj[win_mask]

    # Keep [a, b] plus surrounding vehicles within 50 m so `density` and secondary collisions stay true to the scene
    focus = win[win.track_id.isin([a, b])]
    if len(focus) and len(win) > len(focus):
        cx, cy = float(focus.x.mean()), float(focus.y.mean())
        near_ids = win.loc[np.hypot(win.x - cx, win.y - cy) <= 50.0, "track_id"].unique()
        keep_ids = set(near_ids) | {a, b}
        win = win[win.track_id.isin(keep_ids)]

    before = score_fn(win)
    r0_val = before.loc[before.pair_id == event.pair_id, "risk"].max()
    r0 = 0.0 if np.isnan(r0_val) else float(r0_val)

    def eval_actor(actor_id: int) -> tuple[float, bool, float]:
        if actor_id not in set(win.track_id):
            return r0, False, 0.0
        after = score_fn(intervention(win, actor_id, t0, **kw))
        val = after.loc[after.pair_id == event.pair_id, "risk"].max()
        r_after = 0.0 if np.isnan(val) else float(val)

        # Closed-loop check: did slowing/delaying `actor_id` create a new >=30 conflict on any other pair?
        other_after = _other_pair_risks(after, actor_id, str(event.pair_id))
        if other_after.empty:
            return r_after, False, 0.0
        other_before = _other_pair_risks(before, actor_id, str(event.pair_id))
        max_sec = float(np.nanmax(other_after.to_numpy(dtype=float)))
        if not np.isfinite(max_sec):
            max_sec = 0.0
        crossed = (other_after >= 30.0) & (other_before.reindex(other_after.index, fill_value=0.0) < 30.0)
        return r_after, bool(crossed.any()), max_sec

    actor = primary
    r1, sec_created, max_sec = eval_actor(primary)
    if (r1 >= r0 or sec_created) and secondary in set(win.track_id):
        r1_alt, sec_alt, max_sec_alt = eval_actor(secondary)
        if (sec_created and not sec_alt and r1_alt < r0) or (not sec_alt and r1 >= r0 and r1_alt < r1) or (sec_created and sec_alt and r1_alt < r1):
            actor, r1, sec_created, max_sec = secondary, r1_alt, sec_alt, max_sec_alt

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
    }


def minimum_slowdown(traj, event, score_fn, target: float, max_cut: float = 0.5, step: float = 0.05) -> dict:
    """Smallest speed reduction (in `step` increments, up to `max_cut`) that brings the event's peak risk under `target`.

    'Slowing vehicle #139 by 15% from 2 s earlier would have defused this conflict.' min_slowdown_pct is NaN when
    even the biggest cut tried does not get under the target (slowing alone cannot fix it, e.g. the other
    vehicle is the one that violates priority).
    """
    first = None
    for cut in np.arange(step, max_cut + 1e-9, step):
        r = compare(traj, event, slow_down, score_fn, factor=round(1 - cut, 3))
        first = first or r
        if r["risk_after"] < target:
            return {"event_id": r["event_id"], "vehicle": r["vehicle"], "risk_before": r["risk_before"],
                    "target": target, "min_slowdown_pct": round(100 * cut), "risk_after": r["risk_after"]}
    return {"event_id": first["event_id"], "vehicle": first["vehicle"], "risk_before": first["risk_before"],
            "target": target, "min_slowdown_pct": float("nan"), "risk_after": r["risk_after"]}
