import pandas as pd

from traffic_conflict.classification.conflict_types import classify
from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.risk.scorer import kinematic_adjust, risk_tier


def test_a_pair_that_cannot_be_measured_is_not_listed_even_as_low():
    traj = pd.DataFrame([
        {"scene_id": "s", "frame": 0, "t": 0.0, "track_id": i, "cls": "car", "x": x, "y": 0.0,
         "vx": v, "vy": 0.0, "speed": abs(v), "accel": 0.0, "heading": 0.0}
        for i, x, v in ((1, 0.0, 15.0), (2, 8.0, 0.0))])
    pairs = build_pairs(traj)
    pairs["pair_validity"] = "horizon_compressed"
    assert risk_tier(float(kinematic_adjust(pairs, [99.0])[0])) == "safe"


def test_the_vru_label_does_not_claim_a_turn_that_was_never_checked():
    row = pd.DataFrame([{"risk": 80.0, "heading_diff": 90.0, "abs_lat": 2.0, "lateral_closing": 1.0,
                         "cls_a": "car", "cls_b": "bicycle"}])
    assert classify(row).iloc[0] == "vru_side_conflict"
