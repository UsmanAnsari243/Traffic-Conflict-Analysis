"""DUMMY-3: a clip that could not be assessed is never reported as SAFE, 0 % or a measured zero."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from traffic_conflict.pipeline.stream import LiveConflictDetector
from traffic_conflict.server.api_server import (
    _build_report_dict,
    generate_markdown_report,
)
from traffic_conflict.storage.db import get_report, list_reports, save_report


def _traj(*track_ids):
    return pd.DataFrame([{"t": 1.0, "track_id": i} for i in track_ids], columns=["t", "track_id"])


def _pairs(*validities, risk=8.0):
    return pd.DataFrame([{"risk": risk, "track_id_a": 1, "track_id_b": 2, "t": 1.0 + i, "ttc": 4.0,
                          "distance": 9.0, "closing_speed": 1.0, "pair_validity": v}
                         for i, v in enumerate(validities)])


def _report(traj, pairs):
    return _build_report_dict("j_ne", "clip.mp4", pd.DataFrame(), pairs, traj, fps=25.0)


@pytest.mark.parametrize("traj, pairs, reason", [
    (_traj(), pd.DataFrame(), "No road users were detected"),
    (_traj(1), pd.DataFrame(), "No two road users"),
    (_traj(1, 2), _pairs("out_of_range", "geometrically_inconsistent"), "too unreliable"),
])
def test_nothing_assessed_gives_no_rating_and_no_score(traj, pairs, reason):
    rep = _report(traj, pairs)
    assert rep["overall_rating"] == "NOT EVALUATED"
    assert rep["accident_probability"] is None and rep["surrogate_conflict_score"] is None
    assert rep["assessment"]["status"] == "not_evaluated"
    assert reason in rep["assessment"]["reason"]


def test_some_moments_unmeasurable_is_partial_and_keeps_the_rating():
    rep = _report(_traj(1, 2), _pairs("valid", "out_of_range", "valid"))
    assert rep["assessment"] == {"status": "partial", "pair_moments": 3, "pair_moments_unmeasurable": 1,
                                 "reason": "1 of 3 pair moments could not be measured reliably."}
    assert rep["overall_rating"] == "SAFE" and rep["accident_probability"] == 8.0


def test_every_moment_measured_is_evaluated():
    rep = _report(_traj(1, 2), _pairs("valid", "parked_non_collision"))
    assert rep["assessment"]["status"] == "evaluated" and rep["overall_rating"] == "SAFE"


def test_export_of_a_clip_that_was_not_assessed_claims_nothing():
    md = generate_markdown_report(_report(_traj(), pd.DataFrame()))
    assert "NOT EVALUATED" in md and "No road users were detected" in md
    for claim in ("SAFE", "0.0%", "None%", "0.0 veh/hr", "0.0 m/s²", "Flagged:** 0"):
        assert claim not in md


def test_export_of_a_report_stored_before_this_change():
    old = {"job_id": "old", "vehicles_analyzed": 0, "overall_rating": "SAFE",
           "accident_probability": 0.0, "surrogate_conflict_score": 0.0, "total_conflicts": 0}
    md = generate_markdown_report(old)
    assert "NOT EVALUATED" in md and "SAFE" not in md and "0.0%" not in md


def test_the_database_stores_no_score_rather_than_zero(tmp_path):
    db = tmp_path / "t.db"
    save_report(_report(_traj(), pd.DataFrame()), db_path=db)
    row = next(r for r in list_reports(db_path=db) if r["job_id"] == "j_ne")
    assert row["accident_probability"] is None and row["overall_rating"] == "NOT EVALUATED"
    assert get_report("j_ne", db_path=db)["assessment"]["status"] == "not_evaluated"


def test_live_road_user_with_nothing_to_compare_against_is_not_called_safe():
    boxes = MagicMock()
    boxes.id.int().tolist.return_value = [1]
    boxes.xyxy.tolist.return_value = [[300.0, 300.0, 360.0, 360.0]]
    boxes.cls.int().tolist.return_value = [2]
    boxes.conf.tolist.return_value = [0.9]
    with patch("traffic_conflict.pipeline.stream.YOLO") as yolo:
        yolo.return_value.track.return_value = [MagicMock(boxes=boxes)]
        detector = LiveConflictDetector(weights="mock_weights.pt", model_path=None, conf=0.3, fps_default=25.0)
        for i in range(3):
            detector.process_frame(np.zeros((480, 640, 3), dtype=np.uint8), timestamp=i * 0.04)
    only = detector.latest_tracks[0]
    assert only["level"] == "not_evaluated" and only["risk"] is None


def test_a_clip_that_was_not_assessed_stays_out_of_the_trends():
    with patch("traffic_conflict.server.api_server.record_audit_history") as record:
        _report(_traj(), pd.DataFrame())
        assert not record.called
        _report(_traj(1, 2), _pairs("valid"))
        assert record.called


def test_export_of_an_incomplete_report_fills_no_gap_with_zero_or_safe():
    md = generate_markdown_report({"job_id": "partial_record"})
    for claim in ("SAFE", "0.0%", "Flagged:** 0", "Analyzed:** 0", "0.0 veh/hr", "0.0 m/s²", "Total 0"):
        assert claim not in md
