import hashlib

import numpy as np
import pandas as pd

from traffic_conflict.risk.events import extract_events
from traffic_conflict.risk.features import (
    EXTENDED_FEATURES,
    FEATURES,
    add_features,
    add_future_label,
)
from traffic_conflict.risk.scorer import (
    MLScorer,
    kinematic_adjust,
    risk_level,
    rule_score,
)


def sha_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    s = MLScorer.load(tmp_path / "m.joblib", expected_sha256=sha_of(tmp_path / "m.joblib")).score(f[FEATURES])
    assert s[f.label == 1].mean() > 50 > s[f.label == 0].mean()
    assert list(risk_level(pd.Series([5, 15, 40, 80]))) == ["safe", "low", "medium", "high"]   # cuts from configs/risk.yaml


def test_extended_temporal_features_grouped_by_pair():
    rows = []
    for k in range(6):
        rows.append({
            "scene_id": "s1", "pair_id": "1_2", "frame": k, "t": k * 0.1,
            "ttc": 4.0 - 0.5 * k, "lat": 0.1, "speed_a": 10.0, "speed_b": 5.0 + 0.5 * k,
            "x_a": 0.0, "y_a": 0.0, "x_b": 10.0, "y_b": 0.0,
            "distance": 10.0 - 0.5 * k, "rel_speed": 5.0, "closing_speed": 5.0 + 0.5 * k,
            "heading_diff": 0.0, "lateral_closing": 0.0, "max_decel": 1.0, "density": 1,
            "ttc_obb": 3.5 - 0.5 * k, "accel_a": -1.0, "accel_b": 0.5,
            "cls_a": "car", "cls_b": "person",
        })
    # Separate pair must not contaminate 1_2's slope
    rows.append({
        "scene_id": "s1", "pair_id": "3_4", "frame": 0, "t": 0.0,
        "ttc": 9.0, "lat": 0.0, "speed_a": 1.0, "speed_b": 1.0,
        "x_a": 0.0, "y_a": 0.0, "x_b": 20.0, "y_b": 0.0,
        "distance": 20.0, "rel_speed": 0.0, "closing_speed": 0.0,
        "heading_diff": 0.0, "lateral_closing": 0.0, "max_decel": 0.0, "density": 1,
        "ttc_obb": 9.0, "accel_a": 0.0, "accel_b": 0.0,
        "cls_a": "car", "cls_b": "car",
    })
    out = add_features(pd.DataFrame(rows))
    assert set(EXTENDED_FEATURES) <= set(out.columns)
    assert out.loc[4, "dttc_dt"] < -1.0
    assert out.loc[4, "closing_trend"] > 1.0
    assert out.loc[4, "vru_involved"] == 1
    assert out.loc[4, "accel_min"] == -1.0
    assert out.loc[6, "dttc_dt"] == 0.0
    assert out.loc[6, "vru_involved"] == 0


def test_scorer_backends_and_legacy_model_compat(tmp_path):
    import joblib
    from sklearn.ensemble import GradientBoostingClassifier

    f = _pairs(400)
    f["label"] = (f.ttc < 2).astype(int)
    for backend in ("hist_gbm", "gbm", "auto"):
        sc = MLScorer(backend=backend).fit(f)
        sc.save(tmp_path / f"{backend}.joblib")
        loaded = MLScorer.load(tmp_path / f"{backend}.joblib", expected_sha256=sha_of(tmp_path / f"{backend}.joblib"))
        scores = loaded.score(f)
        assert scores[f.label == 1].mean() > scores[f.label == 0].mean()

    # Legacy 11-feature dict without feature_cols metadata must still load and score cleanly
    legacy = GradientBoostingClassifier(n_estimators=20, max_depth=3, random_state=0).fit(f[FEATURES], f["label"])
    legacy_path = tmp_path / "legacy.joblib"
    joblib.dump({"model": legacy, "iso": None}, legacy_path)
    loaded_legacy = MLScorer.load(legacy_path, expected_sha256=sha_of(legacy_path))
    assert loaded_legacy.feature_cols == FEATURES
    assert len(loaded_legacy.score(f)) == len(f)


def test_kinematic_adjust_uses_ttc_obb_and_extract_events_default_threshold():
    f = pd.DataFrame([
        {"distance": 6.0, "closing_speed": 6.0, "ttc_2d": np.inf, "ttc_obb": 1.0, "miss_distance": 1.5, "speed_a": 6.0, "speed_b": 0.0},
        {"distance": 12.0, "closing_speed": 3.0, "ttc_2d": np.inf, "ttc_obb": np.inf, "miss_distance": 4.5, "speed_a": 10.0, "speed_b": 13.0},
    ])
    adj = kinematic_adjust(f, [12.0, 55.0])
    assert adj[0] >= 60.0
    assert adj[1] < 30.0

    ev_rows = pd.DataFrame({
        "scene_id": "s", "pair_id": "1_2", "t": [1.0, 1.1, 1.2],
        "risk": [35.0, 42.0, 38.0], "ttc": [2.2, 1.9, 2.1],
        "heading_diff": [5.0, 5.0, 5.0], "abs_lat": [0.2, 0.2, 0.2], "lateral_closing": [0.0, 0.0, 0.0],
    })
    ev = extract_events(ev_rows, min_steps=3)  # default threshold comes from configs/risk.yaml (30)
    assert len(ev) == 1 and ev.iloc[0].risk_peak == 42.0
