from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from traffic_conflict.classification.conflict_types import classify
from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.pipeline import stream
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


def test_the_live_view_does_not_raise_a_conflict_from_a_pair_it_cannot_measure(monkeypatch):
    boxes = MagicMock()
    boxes.id.int().tolist.return_value = [1, 2]
    boxes.xyxy.tolist.return_value = [[100.0, 280.0, 155.0, 340.0], [290.0, 290.0, 345.0, 350.0]]
    boxes.cls.int().tolist.return_value = [2, 2]
    boxes.conf.tolist.return_value = [0.9, 0.9]
    enrich = stream.enrich_safety_indicators
    monkeypatch.setattr(stream, "enrich_safety_indicators", lambda p: enrich(p).assign(pair_validity="horizon_compressed"))
    monkeypatch.setattr(stream, "rule_score", lambda p: pd.Series(90.0, index=p.index))
    monkeypatch.setattr(stream, "kinematic_adjust", lambda p, r: r)
    with patch.object(stream, "YOLO") as yolo:
        yolo.return_value.track.return_value = [MagicMock(boxes=boxes)]
        det = stream.LiveConflictDetector(weights="mock_weights.pt", model_path=None)
        _, conflicts = det.process_frame(np.zeros((480, 640, 3), np.uint8), timestamp=0.0)
    assert conflicts == []
