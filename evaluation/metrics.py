"""Evaluation helpers: per-moment metrics, and event-level metrics against SUMO's own conflict log.

Per-moment numbers are dominated by the ~99% of moments that are safe, so the event-level view answers the
questions that matter: how many real conflicts were caught, how early, and how many false alarms per minute.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve


def scores(y, pred, score=None) -> dict:
    """Precision / recall / F1 / false-positive rate of a 0-1 prediction (and PR-AUC if a continuous score is given)."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    out = {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9), "fpr": fp / max(fp + tn, 1),
           "tp": int(tp), "fp": int(fp), "fn": int(fn)}
    if score is not None:
        out["pr_auc"] = average_precision_score(y, score)
    return out


def best_threshold(y, score) -> float:
    """Score threshold with the highest F1 (choose it on validation scenes, never on the test scenes)."""
    p, r, thr = precision_recall_curve(y, score)
    return float(thr[np.argmax((2 * p * r / (p + r + 1e-9))[:-1])])


def alert_episodes(f: pd.DataFrame, alert, max_gap_s: float = 0.5, min_steps: int = 3) -> pd.DataFrame:
    """Consecutive alerting moments of one pair = one alert episode (one 'warning' a driver would hear)."""
    hot = f.loc[np.asarray(alert, dtype=bool), ["scene_id", "pair_id", "t"]].sort_values(["scene_id", "pair_id", "t"])
    if hot.empty:
        return pd.DataFrame(columns=["scene_id", "pair_id", "t_start", "t_end"])
    hot["ep"] = (hot.groupby(["scene_id", "pair_id"]).t.diff().fillna(1e9) > max_gap_s).cumsum()
    ep = hot.groupby("ep").agg(scene_id=("scene_id", "first"), pair_id=("pair_id", "first"),
                               t_start=("t", "min"), t_end=("t", "max"), n=("t", "size"))
    return ep[ep.n >= min_steps].drop(columns="n").reset_index(drop=True)


def event_eval(f: pd.DataFrame, alert, gt: pd.DataFrame, minutes: float, lookback_s: float = 5.0,
               horizon_s: float = 2.0, min_steps: int = 3) -> dict:
    """Event-level scores against SUMO-flagged conflicts (gt: scene_id, pair_id, t_crit).

    Caught: an alert on the pair sometime in [t_crit - lookback, t_crit]. Lead time: t_crit minus the first such alert.
    False alarm: an alert episode with no SUMO conflict for that pair from its start to horizon_s after its end.
    """
    alert = np.asarray(alert, dtype=bool)
    seen = f[["scene_id", "pair_id"]].drop_duplicates()
    g = gt.merge(seen, on=["scene_id", "pair_id"]).reset_index(drop=True)      # conflicts the 30 m view could see
    g["gid"] = g.index
    a = f.loc[alert, ["scene_id", "pair_id", "t"]]
    m = g.merge(a, on=["scene_id", "pair_id"])
    m = m[(m.t >= m.t_crit - lookback_s) & (m.t <= m.t_crit)]
    first = m.groupby("gid").t.min()
    lead = g.set_index("gid").t_crit.loc[first.index] - first

    eps = alert_episodes(f, alert, min_steps=min_steps)
    hit = np.zeros(len(eps), dtype=bool)
    if len(eps):
        e = eps.reset_index().merge(gt[["scene_id", "pair_id", "t_crit"]], on=["scene_id", "pair_id"], how="left")
        e["hit"] = (e.t_crit >= e.t_start - 0.5) & (e.t_crit <= e.t_end + horizon_s)
        hit = e.groupby("index").hit.any().reindex(range(len(eps)), fill_value=False).to_numpy()
    return {"sumo_conflicts": len(g), "caught": len(first), "event_recall": len(first) / max(len(g), 1),
            "median_lead_s": float(lead.median()) if len(lead) else np.nan,
            "caught_1s_early": float((lead >= 1.0).sum() / max(len(g), 1)),
            "alert_episodes": len(eps), "event_precision": float(hit.mean()) if len(eps) else np.nan,
            "false_alarms_per_min": float((~hit).sum() / minutes)}
