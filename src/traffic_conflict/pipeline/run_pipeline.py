"""Video or simulation in -> detections -> tracks -> trajectories -> risk -> type -> explanation -> counterfactual."""
from pathlib import Path

import pandas as pd

from ..counterfactual.interventions import compare, delay, minimum_slowdown, slow_down
from ..explainability.explainer import RiskExplainer
from ..metrics.pairs import build_pairs
from ..metrics.pet import event_pets
from ..risk.events import extract_events
from ..risk.evt import enrich_safety_indicators
from ..risk.features import add_features
from ..risk.scorer import MLScorer, kinematic_adjust, risk_level, tier_thresholds
from ..utils.config import get


def score_trajectories(traj: pd.DataFrame, scorer: MLScorer, zone=None) -> pd.DataFrame:
    f = enrich_safety_indicators(add_features(build_pairs(traj), zone))
    if not len(f):                                   # no pairs within 30 m -> nothing to score
        f["risk"] = []
        f["risk_model"] = []
        return f
    f["risk"] = scorer.score(f)
    f["risk_model"] = f["risk"]                      # raw model output, kept for auditing & override parity
    if "source" in traj and len(traj):
        src_vals = traj["source"].astype(str).str.lower()
        if not (src_vals == "sumo").all():
            f["risk"] = kinematic_adjust(f, f["risk"])   # simulation scores stay untouched (evaluated as trained)
    return f


def analyse(traj: pd.DataFrame, model_path: str, out_dir: str, zone=None,
            event_threshold: float | None = None, n_counterfactuals: int = 10,
            min_steps: int | None = None, ground_truth: pd.DataFrame | None = None,
            *, scorer: MLScorer | None = None, explainer: RiskExplainer | None = None,
            compute_min_cut: bool = True):
    """Stages 04-08 for one scene. Writes every table the dashboard reads.

    zone: junction polygon(s) for the road-context feature. ground_truth: SUMO's own conflict list (simulation only).
    """
    event_threshold = (
        float(get("risk", "events", "risk_threshold", default=30))
        if event_threshold is None
        else float(event_threshold)
    )
    min_steps = int(get("risk", "events", "min_steps", default=3)) if min_steps is None else int(min_steps)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scorer = scorer if scorer is not None else MLScorer.load(model_path)
    pairs = score_trajectories(traj, scorer, zone)
    events = extract_events(
        pairs,
        threshold=event_threshold,
        max_gap_s=float(get("risk", "events", "max_gap_s", default=0.5)),
        min_steps=min_steps,
        keep_if_peak=tier_thresholds()["high"],
    )
    if ground_truth is not None:
        ground_truth.to_csv(out / "ground_truth.csv", index=False)
    if events.empty:
        traj.to_csv(out / "trajectories.csv", index=False)
        # overwrite result tables too, or a previous run's events stay beside this run's trajectories
        pairs.to_parquet(out / "pairs.parquet", index=False)
        events.to_csv(out / "events.csv", index=False)
        for name in ("counterfactuals.csv", "min_intervention.csv"):
            if (out / name).exists():
                pd.DataFrame(columns=["event_id"]).to_csv(out / name, index=False)
        return pairs, events
    events["pet"] = event_pets(traj, events)
    events["risk_level"] = risk_level(events.risk_peak).astype(str)
    expl_engine = explainer if explainer is not None else RiskExplainer(
        scorer.model, feature_cols=getattr(scorer, "feature_cols", None)
    )
    expl = expl_engine.explain(events)
    events = events.merge(expl, on="event_id")

    score_fn = lambda tj: score_trajectories(tj, scorer, zone)
    cf, min_cut = [], []
    if n_counterfactuals > 0:
        for _, ev in events.nlargest(n_counterfactuals, "risk_peak").iterrows():
            cf.append(compare(traj, ev, slow_down, score_fn, factor=0.8))
            cf.append(compare(traj, ev, delay, score_fn, seconds=1.0))
            if compute_min_cut:
                min_cut.append(minimum_slowdown(traj, ev, score_fn, target=event_threshold))

    traj.to_csv(out / "trajectories.csv", index=False)
    pairs.to_parquet(out / "pairs.parquet", index=False)
    events.to_csv(out / "events.csv", index=False)
    pd.DataFrame(cf).to_csv(out / "counterfactuals.csv", index=False)
    if compute_min_cut:
        pd.DataFrame(min_cut).to_csv(out / "min_intervention.csv", index=False)
    return pairs, events
