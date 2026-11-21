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


DEFAULT_LEVELS = {"low": 0.10, "medium": 0.30, "high": 0.60}   # same as configs/risk.yaml


def tier_thresholds(levels=None) -> dict:
    """Risk tiers on the 0-100 scale. The ONE source for every surface (events, report, HUD, live stream)."""
    levels = levels or get("risk", "risk_levels", default=DEFAULT_LEVELS)
    return {k: 100 * float(levels[k]) for k in ("low", "medium", "high")}


def risk_level(score, levels=None):
    th = tier_thresholds(levels)
    bins = [-1, th["low"], th["medium"], th["high"], 101]
    return pd.cut(score, bins=bins, labels=["safe", "low", "medium", "high"], right=False)


def risk_tier(score: float, levels=None) -> str:
    """Scalar version of risk_level: 'safe' | 'low' | 'medium' | 'high'."""
    th = tier_thresholds(levels)
    s = float(score)
    return "high" if s >= th["high"] else "medium" if s >= th["medium"] else "low" if s >= th["low"] else "safe"


def kinematic_adjust(f: pd.DataFrame, risk) -> np.ndarray:
    """Physical plausibility gate for VIDEO pairs (the model was trained on simulation only).

    - two stationary vehicles cannot collide -> 0
    - a pair that is not closing, or that will pass with clearance, is capped below 'medium'
      (the model otherwise reacts to small distances alone, e.g. parked cars or adjacent lanes)
    - a pair on an actual collision course with little time left is floored to 'high' / 'medium'
      (the model learnt from smooth SUMO motion and can miss abrupt real manoeuvres such as a car
      pulling out of a driveway; TTC < 1.5 s is the project's own conflict definition)
    """
    g = lambda k, d: get("risk", "video_gate", k, default=d)
    th = tier_thresholds()
    r = np.asarray(risk, dtype=float).copy()
    if not len(r):
        return r
    dist = f["distance"].to_numpy()
    closing = f["closing_speed"].to_numpy()
    t2d = f["ttc_2d"].to_numpy() if "ttc_2d" in f else f["ttc"].to_numpy()
    miss = f["miss_distance"].to_numpy() if "miss_distance" in f else np.zeros(len(f))
    still = g("stationary_mps", 0.3)
    cap = th["medium"] - 5

    both_static = (f["speed_a"].to_numpy() < still) & (f["speed_b"].to_numpy() < still)
    contact = dist < g("contact_m", 2.5)
    not_closing = (closing <= g("min_closing_mps", 0.2)) & ~contact
    clears = np.isinf(t2d) & (miss > g("clearance_m", 4.0)) & (dist > g("near_m", 5.0))
    r = np.where(not_closing | clears, np.minimum(r, cap), r)

    floor_high = (t2d < g("ttc_high_s", 1.5)) & (closing > 0.5)
    floor_med = (t2d < g("ttc_medium_s", 2.5)) & (closing > 0.5)
    # Close pass at speed: not a collision course, but the predicted closest approach is tight, soon and fast
    # (e.g. an oncoming car cutting a bend past a motorcycle). The SUMO-trained model has never seen this.
    t_close = f["t_closest"].to_numpy() if "t_closest" in f else np.full(len(f), np.inf)
    close_pass = ((miss < g("close_pass_m", 4.0)) & (t_close < g("close_pass_s", 1.5))
                  & (closing > g("close_pass_closing_mps", 8.0)))
    r = np.where(floor_med | close_pass, np.maximum(r, th["medium"]), r)
    r = np.where(floor_high, np.maximum(r, th["high"]), r)
    return np.where(both_static, 0.0, r)
