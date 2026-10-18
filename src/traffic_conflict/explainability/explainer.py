"""Produces contributing factors (SHAP feature attribution) and a human-readable summary."""
import pandas as pd
import shap

from ..risk.features import FEATURES

PHRASES = {
    "ttc_capped": "short time-to-collision ({:.1f} s)",
    "closing_speed": "high closing speed ({:.1f} m/s)",
    "distance": "small gap ({:.1f} m)",
    "max_decel": "hard braking ({:.1f} m/s²)",
    "lateral_closing": "sideways cut-in ({:.1f} m/s)",
    "rel_speed": "large speed difference ({:.1f} m/s)",
    "heading_diff": "conflicting directions ({:.0f}°)",
    "speed_max": "high speed ({:.1f} m/s)",
    "abs_lat": "lateral offset ({:.1f} m)",
    "density": "dense traffic ({:.0f} nearby pairs)",
    "in_zone": "inside the junction zone",
}


class RiskExplainer:
    def __init__(self, model):
        self.explainer = shap.TreeExplainer(model)

    def explain(self, events: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
        sv = self.explainer.shap_values(events[FEATURES])     # (n_events, n_features), log-odds
        out = []
        for i, (_, ev) in enumerate(events.iterrows()):
            contrib = pd.Series(sv[i], index=FEATURES).sort_values(ascending=False)
            top = contrib[contrib > 0].head(top_k)
            reasons = [PHRASES[k].format(ev[k]) for k in top.index]
            summary = (f"{ev.risk_level.capitalize()} risk {ev.risk_peak:.0f}% "
                       f"({ev.conflict_type.replace('_', ' ')}): " + ", ".join(reasons))
            out.append({"event_id": ev.event_id, "primary_factor": top.index[0] if len(top) else "",
                        "factors": dict(top.round(3)), "summary": summary})
        return pd.DataFrame(out)
