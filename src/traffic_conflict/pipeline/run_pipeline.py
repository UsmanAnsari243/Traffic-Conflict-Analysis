"""Video or simulation in -> detections -> tracks -> trajectories -> risk -> type -> explanation -> counterfactual."""
from pathlib import Path

import pandas as pd

from ..counterfactual.interventions import compare, delay, slow_down
from ..explainability.explainer import RiskExplainer
from ..metrics.pairs import build_pairs
from ..risk.events import extract_events
from ..risk.features import add_features
from ..risk.scorer import MLScorer, risk_level


def score_trajectories(traj: pd.DataFrame, scorer: MLScorer, zone=None) -> pd.DataFrame:
    f = add_features(build_pairs(traj), zone)
    f["risk"] = scorer.score(f) if len(f) else []   # no pairs within 30 m -> nothing to score
    return f


def analyse(traj: pd.DataFrame, model_path: str, out_dir: str, zone=None,
            event_threshold: float = 60, n_counterfactuals: int = 10):
    """Stages 04-08 for one scene. Writes every table the dashboard reads."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scorer = MLScorer.load(model_path)
    pairs = score_trajectories(traj, scorer, zone)
    events = extract_events(pairs, threshold=event_threshold)
    if events.empty:
        traj.to_csv(out / "trajectories.csv", index=False)
        return pairs, events
    events["risk_level"] = risk_level(events.risk_peak).astype(str)
    expl = RiskExplainer(scorer.model).explain(events)
    events = events.merge(expl, on="event_id")

    score_fn = lambda tj: score_trajectories(tj, scorer, zone)
    cf = []
    for _, ev in events.nlargest(n_counterfactuals, "risk_peak").iterrows():
        cf.append(compare(traj, ev, slow_down, score_fn, factor=0.8))
        cf.append(compare(traj, ev, delay, score_fn, seconds=1.0))

    traj.to_csv(out / "trajectories.csv", index=False)
    pairs.to_parquet(out / "pairs.parquet", index=False)
    events.to_csv(out / "events.csv", index=False)
    pd.DataFrame(cf).to_csv(out / "counterfactuals.csv", index=False)
    return pairs, events
