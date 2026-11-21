"""Labels that come from SUMO's own surrogate-safety log, not from our TTC code.

Why: our main label is 'TTC will drop below 1.5 s', the same quantity the baseline looks at. SUMO's SSM device
computes TTC / PET / DRAC and collisions itself (on the real road geometry), so a model that agrees with it is
not just copying our own formula.
"""
from pathlib import Path

import pandas as pd

from ..utils.config import ROOT, get

GT_DIR = ROOT / "data" / "processed" / "ground_truth"


def gt_path(scene: str) -> Path:
    return GT_DIR / f"{scene}.csv"


def load_ground_truth(scene: str) -> pd.DataFrame | None:
    p = gt_path(scene)
    return pd.read_csv(p) if p.exists() else None


def add_ssm_label(f: pd.DataFrame, gt: pd.DataFrame, horizon_s: float | None = None) -> pd.DataFrame:
    """label_ssm = 1 when SUMO flagged this pair and its critical moment (t_crit) lies within the next horizon."""
    horizon_s = horizon_s or get("risk", "label", "horizon_s", default=2.0)
    f = f.reset_index(drop=True)
    f["label_ssm"] = 0
    if gt is None or gt.empty:
        return f
    m = f[["scene_id", "pair_id", "t"]].reset_index().merge(
        gt[["scene_id", "pair_id", "t_crit"]], on=["scene_id", "pair_id"])
    ahead = m.t_crit - m.t
    hit = m.loc[(ahead > 0) & (ahead <= horizon_s + 1e-6), "index"].unique()
    f.loc[hit, "label_ssm"] = 1
    return f
