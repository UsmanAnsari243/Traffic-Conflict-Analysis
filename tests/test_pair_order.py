"""SCI-2 / N-B-6: nothing about a pair depends on which road user has the lower track id."""

import numpy as np
import pandas as pd

from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.metrics.ttc import ttc_obb_2d


def test_oriented_time_to_collision_is_the_same_from_either_side():
    rng = np.random.default_rng(7)
    n = 2000
    dx, dy = rng.uniform(-25, 25, (2, n))
    dvx, dvy = rng.uniform(-12, 12, (2, n))
    ha, hb = rng.uniform(-np.pi, np.pi, (2, n))
    car, truck = (4.5, 1.8), (10.0, 2.5)
    one = ttc_obb_2d(dx, dy, dvx, dvy, ha, hb, *car, *truck)
    other = ttc_obb_2d(-dx, -dy, -dvx, -dvy, hb, ha, *truck, *car)
    assert np.array_equal(np.isfinite(one), np.isfinite(other))
    finite = np.isfinite(one)
    assert np.allclose(one[finite], other[finite])


def _scene(first_id, second_id):
    rng = np.random.default_rng(3)
    rows = []
    for k in range(60):                                   # sixty unrelated two-vehicle moments
        states = [(rng.uniform(-12, 12), rng.uniform(-12, 12), rng.uniform(-9, 9), rng.uniform(-9, 9), c)
                  for c in ("car", "truck")]
        for tid, (x, y, vx, vy, cls) in zip((first_id, second_id), states):
            rows.append({"scene_id": "s", "source": "test", "frame": k, "t": k / 10, "track_id": tid, "cls": cls, "x": x, "y": y,
                             "vx": vx, "vy": vy, "speed": np.hypot(vx, vy), "accel": 0.0, "heading": np.arctan2(vy, vx),
                             "u": 0.0, "v": 0.0})
    return pd.DataFrame(rows)


def test_pair_features_survive_swapping_the_track_ids():
    one = build_pairs(_scene(1, 2), max_dist=100.0).sort_values("t").reset_index(drop=True)
    other = build_pairs(_scene(2, 1), max_dist=100.0).sort_values("t").reset_index(drop=True)
    assert len(one) == len(other) > 20
    for column in ("lateral_closing", "ttc_obb", "ttc_2d", "drac", "miss_distance", "closing_speed", "dist"):
        if column in one:
            assert np.allclose(one[column], other[column], equal_nan=True), column
    assert np.allclose(one.lat.abs(), other.lat.abs()), "abs_lat"


def test_model_features_and_conflict_type_survive_swapping_the_track_ids():
    from traffic_conflict.classification.conflict_types import (
        classify,
        classify_subtype,
    )
    from traffic_conflict.risk.features import FEATURES, add_features

    both = []
    for ids in ((1, 2), (2, 1)):
        f = add_features(build_pairs(_scene(*ids), max_dist=100.0)).sort_values("t").reset_index(drop=True)
        both.append(f.assign(risk=80.0))
    one, other = both
    for column in FEATURES:
        assert np.allclose(one[column], other[column], equal_nan=True), column
    for label in (classify, classify_subtype):
        a, b = (label(f, risk_col="risk", risk_threshold=40.0).astype(str) for f in both)
        assert list(a) == list(b), label.__name__
