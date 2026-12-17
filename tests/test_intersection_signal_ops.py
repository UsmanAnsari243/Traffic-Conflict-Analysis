"""Tests for Intersection Intelligence, Queues, Crosswalk Blockage, and Traffic Signal Safety."""
import numpy as np
import pandas as pd

from traffic_conflict.analytics.intersection import (
    compare_intersection_reports,
    diagnose_intersection,
)
from traffic_conflict.analytics.signals import (
    analyze_signal_safety,
    classify_signal_roi_hsv,
)


def _synthetic_intersection_tracks():
    # Approach S->N straight moving vehicle (#1), queued slowing vehicle (#2 dwelling inside crosswalk),
    # parked static vehicle (#3), turning car (#4), crossing pedestrian (#5)
    rows = []
    for k in range(30):
        t = round(k * 0.1, 2)
        rows.append({"scene_id": "site", "frame": k, "t": t, "track_id": 1, "cls": "car", "x": 2.0, "y": -20.0 + 1.4 * k, "vx": 0.0, "vy": 14.0, "speed": 14.0, "accel": 0.0, "heading": np.pi / 2})
        # Queue inside crosswalk [-4..4, -4..4] for > 2s after decelerating
        y2 = min(-1.0, -8.0 + 0.6 * k)
        v2 = 6.0 if k < 6 else 0.3
        rows.append({"scene_id": "site", "frame": k, "t": t, "track_id": 2, "cls": "car", "x": -1.5, "y": y2, "vx": 0.0, "vy": v2, "speed": v2, "accel": 0.0, "heading": np.pi / 2})
        # Permanently parked roadside car should not count as traffic queue
        rows.append({"scene_id": "site", "frame": k, "t": t, "track_id": 3, "cls": "car", "x": 18.0, "y": 5.0, "vx": 0.0, "vy": 0.0, "speed": 0.05, "accel": 0.0, "heading": 0.0})
        # Pedestrian crossing
        rows.append({"scene_id": "site", "frame": k, "t": t, "track_id": 5, "cls": "person", "x": -5.0 + 0.35 * k, "y": 0.5, "vx": 3.5, "vy": 0.0, "speed": 3.5, "accel": 0.0, "heading": 0.0})
    return pd.DataFrame(rows)


def test_intersection_diagnostics_queues_and_matrix():
    traj = _synthetic_intersection_tracks()
    events = pd.DataFrame([{
        "event_id": "ev_1", "scene_id": "site", "track_id_a": 1, "track_id_b": 5,
        "cls_a": "car", "cls_b": "person", "risk_peak": 72.0, "risk_level": "high",
        "min_ttc": 0.9, "conflict_type": "vru_crossing", "vru_involved": True,
    }])
    cfg = {
        "id": "int_main",
        "name": "Sample Crosswalk Junction",
        "approaches": [{"name": "South", "polygon": [[-8, -25], [8, -25], [8, -5], [-8, -5]]}],
        "crosswalks": [{"name": "Main CW", "polygon": [[-6, -4], [6, -4], [6, 4], [-6, 4]]}],
        "stop_lines": [{"name": "SB Stop", "signal_group": "SG1", "p1": [-6, -4], "p2": [6, -4]}],
    }
    diag = diagnose_intersection(traj, events=events, intersection_cfg=cfg, speed_limit_kmh=50.0)
    assert diag["geometry_configured"] is True
    assert diag["queues_and_congestion"]["crosswalk_blockage_events"] >= 1
    assert diag["queues_and_congestion"]["max_queue_vehicles"] >= 1
    assert len(diag["conflict_matrix"]["pairs"]) == 1
    assert diag["indicators"]["safety_health_index"]["is_official_rating"] is False
    assert any(i["id"] == "vru_conflict_exposure" for i in diag["issues"])

    cmp_res = compare_intersection_reports(diag, {**diag, "exposure_rates": {**diag["exposure_rates"], "total_conflicts": 0, "high_risk_conflicts": 0}})
    assert cmp_res["deltas"]["conflicts_total"] == -1


def test_signal_roi_classification_and_stop_line_screening():
    import cv2

    # Build a synthetic vertical signal head frame (Red top housing brightly lit)
    frame = np.zeros((180, 120, 3), dtype=np.uint8)
    # BGR bright red in top third (y: 15..55, x: 35..85)
    cv2.circle(frame, (60, 35), 14, (20, 20, 250), -1)
    res_red = classify_signal_roi_hsv(frame, [30, 15, 90, 135], orientation="vertical")
    assert res_red["state"] == "red" and res_red["confidence"] >= 0.55

    # Unlit dark ROI must return unknown rather than guessing
    dark = np.full((180, 120, 3), 18, dtype=np.uint8)
    res_unk = classify_signal_roi_hsv(dark, [30, 15, 90, 135], orientation="vertical")
    assert res_unk["state"] == "unknown" and res_unk["occluded"] is True

    # Stop-line crossing during high-confidence red -> flags potential_red_light_entry with disclaimer
    traj = _synthetic_intersection_tracks()
    sig_tl = [{"signal_group": "SG1", "state": "red", "timestamp_s": t, "confidence": 0.92} for t in np.arange(0.0, 3.0, 0.5)]
    stop_lines = [{"name": "NB Stop", "signal_group": "SG1", "p1": [-5, -5], "p2": [5, -5]}]
    sig_res = analyze_signal_safety(traj, sig_tl, stop_lines, source_mode="visual_roi_detector")
    assert sig_res["potential_red_light_entries"] >= 1
    assert "not certified" in sig_res["events"][0]["legal_disclaimer"].lower()


def test_empty_site_is_not_scored_or_given_zero_speeds():
    import pandas as pd

    from traffic_conflict.analytics.history import record_audit_history
    from traffic_conflict.analytics.intersection import diagnose_intersection
    from traffic_conflict.utils.io import TRAJ_COLUMNS

    diag = diagnose_intersection(pd.DataFrame(columns=TRAJ_COLUMNS))
    assert diag["indicators"]["safety_health_index"]["score"] is None
    assert diag["indicators"]["operations_flow_index"]["score"] is None
    assert diag["speeds_kmh"]["p85_v85"] is None
    rec = record_audit_history({"job_id": "empty", "traffic_analytics": {"speeds_kmh": diag["speeds_kmh"]}})
    assert rec["mean_speed_kmh"] is None and rec["metrics"]["overall_rating"] == "NOT RATED"
    from traffic_conflict.storage.db import query_historical_metrics
    assert query_historical_metrics()[0]["mean_speed_kmh"] is None


def test_stop_line_screening_uses_duration_and_counts_a_sample_on_the_line():
    import pandas as pd

    traj = pd.DataFrame({"track_id": 1, "cls": "car", "t": [9.9, 10.0, 10.1],
                         "x": 0.0, "y": [-1.0, 0.0, 1.0], "speed": 10.0})
    lines = [{"p1": [-5, 0], "p2": [5, 0], "signal_group": "SG1"}]
    red = [{"signal_group": "SG1", "state": "red", "timestamp_s": 0.0, "duration_s": 30.0, "confidence": 0.9}]
    res = analyze_signal_safety(traj, red, lines)
    assert res["potential_red_light_entries"] == 1
    assert res["events"][0]["direction_checked"] is False


def test_stop_line_directionality_ignores_opposite_direction_exits():
    traj = pd.DataFrame([
        # Track 1 enters northbound (+y) across stop line y=0
        {"track_id": 1, "cls": "car", "t": 1.0, "x": 0.0, "y": -2.0, "speed": 10.0},
        {"track_id": 1, "cls": "car", "t": 1.2, "x": 0.0, "y": 2.0, "speed": 10.0},
        # Track 2 exits southbound (-y) across stop line y=0 (opposite direction)
        {"track_id": 2, "cls": "car", "t": 1.0, "x": 1.0, "y": 2.0, "speed": 10.0},
        {"track_id": 2, "cls": "car", "t": 1.2, "x": 1.0, "y": -2.0, "speed": 10.0},
    ])
    red = [{"signal_group": "SG1", "state": "red", "timestamp_s": 0.0, "duration_s": 10.0, "confidence": 0.95}]

    for spec in (
        {"normal_xy": [0.0, 1.0]},
        {"approach_heading_deg": 90.0},
        {"direction": "a_to_b_left"},
    ):
        lines = [{"name": "NB Stop", "signal_group": "SG1", "p1": [-5.0, 0.0], "p2": [5.0, 0.0], **spec}]
        res = analyze_signal_safety(traj, red, lines)
        assert res["potential_red_light_entries"] == 1
        assert len(res["events"]) == 1
        assert res["events"][0]["track_id"] == 1
        assert res["events"][0]["direction_checked"] is True
