"""Combines features into a 0-100 risk score (rule-based first, then scikit-learn model)."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

from ..utils.config import get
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
    """Gradient-boosting risk model. score() returns 0-100; after calibrate() that is a real probability."""

    def __init__(self):
        m = lambda k, d: get("risk", "model", k, default=d)
        self.model = GradientBoostingClassifier(n_estimators=m("n_estimators", 200), max_depth=m("max_depth", 6),
                                                learning_rate=m("learning_rate", 0.05), random_state=0)
        self.iso = None

    def fit(self, f: pd.DataFrame, neg_frac: float | None = None, max_full_rows: int = 200_000):
        """Fit on f[FEATURES] -> f['label'].

        Tables with millions of near-identical 10 Hz rows (~99% safe) keep only `neg_frac` of the safe rows. This is
        deliberately NOT re-weighted: the trees then concentrate on the rare conflicts (better ranking), and
        calibrate() puts the scores back on a true probability scale using held-out scenes.
        """
        neg_frac = neg_frac or get("risk", "model", "neg_frac", default=0.05)
        if len(f) > max_full_rows:
            keep = (f["label"].to_numpy() == 1) | (np.random.default_rng(0).random(len(f)) < neg_frac)
            f = f[keep]
        self.model.fit(f[FEATURES], f["label"])
        self.iso = None
        return self

    def calibrate(self, f: pd.DataFrame):
        """Map raw scores to probabilities with isotonic regression on scenes the model was NOT trained on,
        so 'risk 85%' really means ~85% of such moments turn into a conflict."""
        raw = self.model.predict_proba(f[FEATURES])[:, 1]
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw, f["label"])
        return self

    def score(self, f: pd.DataFrame) -> np.ndarray:
        raw = self.model.predict_proba(f[FEATURES])[:, 1]
        return 100 * (self.iso.predict(raw) if self.iso is not None else raw)

    def save(self, path):
        joblib.dump({"model": self.model, "iso": self.iso}, path)

    @classmethod
    def load(cls, path):
        s, obj = cls(), joblib.load(path)
        s.model, s.iso = (obj["model"], obj["iso"]) if isinstance(obj, dict) else (obj, None)   # old files: model only
        return s


def risk_level(score, levels=None):
    levels = levels or get("risk", "risk_levels", default={"low": 0.3, "medium": 0.6, "high": 0.8})
    bins = [-1, 100 * levels["low"], 100 * levels["medium"], 100 * levels["high"], 101]
    return pd.cut(score, bins=bins, labels=["safe", "low", "medium", "high"], right=False)
