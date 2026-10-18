"""Combines features into a 0-100 risk score (rule-based first, then scikit-learn model)."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from .features import FEATURES

RULE_WEIGHTS = {"ttc": 0.45, "closing": 0.20, "distance": 0.15, "braking": 0.10, "lateral": 0.10}


def rule_components(f: pd.DataFrame) -> pd.DataFrame:
    """Each factor scaled to 0..1 (1 = most dangerous), times its weight."""
    s = pd.DataFrame(index=f.index)
    s["ttc"] = ((5.0 - f.ttc_capped) / 4.5).clip(0, 1)          # 0.5 s -> 1, 5 s -> 0
    s["closing"] = (f.closing_speed / 10.0).clip(0, 1)          # 10 m/s closing -> 1
    s["distance"] = ((20.0 - f.distance) / 20.0).clip(0, 1)     # 0 m -> 1, 20 m -> 0
    s["braking"] = (f.max_decel / 6.0).clip(0, 1)               # 6 m/s^2 = emergency braking
    s["lateral"] = (f.lateral_closing / 2.0).clip(0, 1)         # 2 m/s sideways = cutting in
    return s * pd.Series(RULE_WEIGHTS)


def rule_score(f: pd.DataFrame) -> pd.Series:
    return 100 * rule_components(f).sum(axis=1)


class MLScorer:
    def __init__(self):
        self.model = GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                                learning_rate=0.05, random_state=0)

    def fit(self, f: pd.DataFrame):
        # No class re-weighting on purpose: it keeps predict_proba calibrated, so
        # "risk 85%" really means ~85% of such moments turn into a conflict.
        self.model.fit(f[FEATURES], f["label"])
        return self

    def score(self, f: pd.DataFrame) -> np.ndarray:
        return 100 * self.model.predict_proba(f[FEATURES])[:, 1]

    def save(self, path):
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path):
        s = cls()
        s.model = joblib.load(path)
        return s


def risk_level(score, levels=None):
    levels = levels or {"low": 0.3, "medium": 0.6, "high": 0.8}   # configs/risk.yaml
    bins = [-1, 100 * levels["low"], 100 * levels["medium"], 100 * levels["high"], 101]
    return pd.cut(score, bins=bins, labels=["safe", "low", "medium", "high"], right=False)
