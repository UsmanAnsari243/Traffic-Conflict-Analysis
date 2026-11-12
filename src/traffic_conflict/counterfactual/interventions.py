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
    for col in ["x", "y", "vx", "vy", "heading"]:
        tr.loc[after, col] = np.interp(tau, tr.t, tr[col])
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


def compare(traj, event, intervention, score_fn, **kw) -> dict:
    """Apply an intervention to the faster vehicle of an event, re-score the pair, report reduction.

    score_fn(traj) -> per-pair-timestep dataframe with pair_id and risk (the normal pipeline).
    """
    a, b = int(event.track_id_a), int(event.track_id_b)
    actor = a if event.speed_a >= event.speed_b else b   # the one closing in; slowing a stopped car does nothing
    t0 = max(event.t_start - 2.0, 0.0)              # intervene 2 s before the conflict starts
    window = ((traj.scene_id == event.scene_id) & traj.track_id.isin([a, b])
              & (traj.t >= t0 - 1) & (traj.t <= event.t_end + 3))
    before = score_fn(traj[window])
    after = score_fn(intervention(traj[window], actor, t0, **kw))
    r0 = before.loc[before.pair_id == event.pair_id, "risk"].max()
    r1 = after.loc[after.pair_id == event.pair_id, "risk"].max()
    r1 = 0.0 if np.isnan(r1) else r1
    return {"event_id": event.event_id, "vehicle": actor, "intervention": intervention.__name__, "params": kw,
            "risk_before": round(r0, 1), "risk_after": round(r1, 1),
            "reduction_pct": round(100 * (r0 - r1) / max(r0, 1e-9), 1)}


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
