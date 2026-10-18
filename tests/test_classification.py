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
