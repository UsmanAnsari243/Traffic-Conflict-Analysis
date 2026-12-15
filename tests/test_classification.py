import pandas as pd

from traffic_conflict.classification.conflict_types import classify
from traffic_conflict.risk.events import extract_events


def test_classify_types():
    f = pd.DataFrame({"risk": [90, 90, 90, 90, 10],
                      "heading_diff": [5, 5, 90, 175, 5],
                      "abs_lat": [0.2, 3.0, 0, 0, 0],
                      "lateral_closing": [0, 1.0, 0, 0, 0]})
    assert list(classify(f)) == ["rear_end", "unsafe_lane_merge", "crossing", "head_on", "safe"]


def test_extract_events_splits_on_gaps():
    # one pair risky at 1.0-1.2 s and again at 3.0-3.1 s -> two events; peak of the first is 95
    f = pd.DataFrame({"scene_id": "s", "pair_id": "1_2",
                      "t": [1.0, 1.1, 1.2, 3.0, 3.1, 5.0],
                      "risk": [70, 95, 80, 65, 75, 10],
                      "ttc": [2.0, 1.0, 1.5, 2.5, 2.0, 9.0],
                      "heading_diff": 5, "abs_lat": 0.2, "lateral_closing": 0.0})
    ev = extract_events(f, threshold=60)
    assert len(ev) == 2
    first = ev.sort_values("t_start").iloc[0]
    assert first.risk_peak == 95 and first.min_ttc == 1.0 and first.t_end == 1.2
    assert first.conflict_type == "rear_end"


def test_classify_vru_subtypes_and_preserves_car_types():
    f = pd.DataFrame({
        "risk": [85, 85, 85, 85, 85, 20],
        "heading_diff": [90, 45, 5, 5, 90, 90],
        "abs_lat": [0.5, 2.0, 2.0, 0.2, 0.5, 0.5],
        "lateral_closing": [0.1, 1.2, 0.8, 0.0, 0.1, 0.1],
        "cls_a": ["car", "car", "car", "car", "car", "car"],
        "cls_b": ["person", "bicycle", "motorcycle", "person", "car", "person"],
    })
    got = list(classify(f))
    assert got == ["vru_crossing", "vru_side_conflict", "vru_merge", "vru_rear_end", "crossing", "safe"]
    assert list(classify(f, include_vru=False)) == ["crossing", "crossing", "unsafe_lane_merge", "rear_end", "crossing", "safe"]


def test_confirmed_conflict_event_is_never_classified_safe():
    """Extracted conflicts above threshold must keep their geometric type even if peak closing_speed crosses 0."""
    f = pd.DataFrame({
        "scene_id": ["s"] * 4,
        "pair_id": ["1_2"] * 4,
        "t": [0.0, 0.1, 0.2, 0.3],
        "risk": [55.0, 72.0, 86.0, 62.0],
        "ttc": [1.2, 1.1, float("inf"), float("inf")],
        "closing_speed": [6.0, 3.0, -0.5, -1.5],
        "distance": [4.0, 3.0, 2.8, 3.2],
        "heading_diff": [172.0, 172.0, 172.0, 172.0],
        "abs_lat": [0.5, 0.4, 0.3, 0.4],
        "lateral_closing": [0.0, 0.0, 0.0, 0.0],
    })
    ev = extract_events(f, threshold=30)
    assert len(ev) == 1
    assert ev.iloc[0]["conflict_type"] == "head_on"
