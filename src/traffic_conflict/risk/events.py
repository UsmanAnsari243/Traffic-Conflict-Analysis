"""Groups consecutive risky pair-timesteps into conflict events (one row per event)."""
import pandas as pd

from ..classification.conflict_types import classify, classify_subtype
from ..utils.config import get


def extract_events(f: pd.DataFrame, risk_col: str = "risk", threshold: float | None = None,
                   max_gap_s: float | None = None, min_steps: int = 1,
                   keep_if_peak: float | None = None) -> pd.DataFrame:
    """min_steps: drop events shorter than this many moments (a one-frame spike is noise, not a conflict).
    keep_if_peak: ...unless the event's peak reaches this risk (a fast head-on pass lasts only 0.1-0.2 s)."""
    threshold = float(get("risk", "events", "risk_threshold", default=30)) if threshold is None else float(threshold)
    max_gap_s = float(get("risk", "events", "max_gap_s", default=0.5)) if max_gap_s is None else float(max_gap_s)
    hot = f[f[risk_col] >= threshold].copy()
    if "carriageway_separated" in hot.columns:
        hot = hot[~hot["carriageway_separated"].astype(bool)]
    if "pair_validity" in hot.columns:
        bad_pv = {
            "opposing_carriageway_separated",
            "horizon_compressed",
            "parked_non_collision",
            "geometrically_inconsistent",
        }
        hot = hot[~hot["pair_validity"].astype(str).isin(bad_pv)]
    hot = hot.sort_values(["scene_id", "pair_id", "t"])
    if hot.empty:
        return hot
    new = (hot.groupby(["scene_id", "pair_id"])["t"].diff().fillna(1e9) > max_gap_s)
    hot["event_no"] = new.cumsum()
    peak_idx = hot.groupby("event_no")[risk_col].idxmax()
    ev = hot.loc[peak_idx].copy()
    span = hot.groupby("event_no")["t"].agg(t_start="min", t_end="max")
    min_ttc = hot.groupby("event_no")["ttc"].min().rename("min_ttc")
    n_steps = hot.groupby("event_no").size().rename("n_steps")
    ev = ev.join(span, on="event_no").join(min_ttc, on="event_no").join(n_steps, on="event_no")
    if "risk_model" in hot.columns:
        risk_model_peak = hot.groupby("event_no")["risk_model"].max().rename("risk_model_peak")
        ev = ev.join(risk_model_peak, on="event_no")
    keep = ev.n_steps >= min_steps
    if keep_if_peak is not None:
        keep |= ev[risk_col] >= keep_if_peak
    ev = ev[keep]
    if ev.empty:
        return ev
    ev["conflict_type"] = classify(ev, risk_col, threshold)
    ev["subtype"] = classify_subtype(ev, risk_col, threshold)
    ev["event_id"] = ev["scene_id"] + "_" + ev["event_no"].astype(str)
    return ev.rename(columns={"t": "t_peak", risk_col: "risk_peak"}).reset_index(drop=True)
