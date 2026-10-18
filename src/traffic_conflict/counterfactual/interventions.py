"""Modifies a trajectory (slow down, delay) and re-scores risk."""
import numpy as np
import pandas as pd


def _retime(traj, track_id, t0, tau_of_t):
    """Replay one vehicle along its ORIGINAL path, but at warped times tau(t)."""
    traj = traj.copy()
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


def delay(traj: pd.DataFrame, track_id: int, t0: float, seconds: float = 1.0) -> pd.DataFrame:
    """'What if vehicle A had waited `seconds` at its t0 position (e.g. yielded)?'"""
    traj, m, tr, after = _retime(traj, track_id, t0, lambda t: np.maximum(t0, t - seconds))
    hold = after & (tr.t < t0 + seconds)
    tr.loc[hold, ["vx", "vy"]] = 0.0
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
