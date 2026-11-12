import numpy as np
import pandas as pd

from traffic_conflict.risk.features import FEATURES, add_features, add_future_label
from traffic_conflict.risk.scorer import MLScorer, risk_level, rule_score


def test_future_label_looks_ahead_only():
    f = pd.DataFrame({"scene_id": "s", "pair_id": "1_2", "frame": range(30),
                      "ttc": [5.0] * 25 + [1.0] * 5})
    lab = add_future_label(f, horizon_s=2.0, hz=10).set_index("frame")["label"]
    assert lab[4] == 0 and lab[5] == 1 and lab[24] == 1   # frame 5 sees frame 25 within 2 s


def _pairs(n=200, seed=0):
    rng = np.random.default_rng(seed)
    p = pd.DataFrame({"ttc": rng.uniform(0.3, 12, n), "lat": rng.normal(0, 2, n),
                      "speed_a": rng.uniform(0, 15, n), "speed_b": rng.uniform(0, 15, n),
                      "x_a": 0.0, "x_b": 5.0, "y_a": 0.0, "y_b": 0.0,
                      "distance": rng.uniform(2, 30, n), "rel_speed": rng.uniform(0, 15, n),
                      "closing_speed": rng.normal(2, 4, n), "heading_diff": rng.uniform(0, 180, n),
                      "lateral_closing": rng.normal(0, 1, n), "max_decel": rng.uniform(0, 6, n),
                      "density": rng.integers(1, 10, n)})
    return add_features(p, zone_polygon=[(-1, -1), (10, -1), (10, 1), (-1, 1)])


def test_rule_score_orders_danger():
    f = _pairs()
    s = rule_score(f)
    assert s.between(0, 100).all()
    assert s[f.ttc < 1].mean() > s[f.ttc > 8].mean()
    assert f.in_zone.eq(1).all()


def test_ml_scorer_and_levels(tmp_path):
    f = _pairs(400)
    f["label"] = (f.ttc < 2).astype(int)
    scorer = MLScorer().fit(f)
    scorer.save(tmp_path / "m.joblib")
    s = MLScorer.load(tmp_path / "m.joblib").score(f[FEATURES])
    assert s[f.label == 1].mean() > 50 > s[f.label == 0].mean()
    assert list(risk_level(pd.Series([5, 15, 40, 80]))) == ["safe", "low", "medium", "high"]   # cuts from configs/risk.yaml
