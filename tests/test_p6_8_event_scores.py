"""Tests for P6-8 (risk_model_peak vs risk_peak) and DEAD-9 (evaluate_calibration_quality wiring)."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pandas as pd

from traffic_conflict.risk.events import extract_events
from traffic_conflict.server import api_server
from traffic_conflict.server.studio_bridge import (
    compute_calibration_diagnostics,
    convert_video_report_to_studio_dashboard,
)


def test_extract_events_computes_risk_model_peak_over_event_window():
    df = pd.DataFrame([
        {
            "scene_id": "s1", "pair_id": "1_2", "track_id_a": 1, "track_id_b": 2,
            "t": 1.0, "risk": 45.0, "risk_model": 44.0, "ttc": 2.4,
            "distance": 12.0, "closing_speed": 4.0,
            "heading_diff": 0.0, "abs_lat": 0.2, "lateral_closing": 0.0,
        },
        {
            "scene_id": "s1", "pair_id": "1_2", "track_id_a": 1, "track_id_b": 2,
            "t": 1.1, "risk": 80.0, "risk_model": 22.0, "ttc": 1.1,
            "distance": 5.0, "closing_speed": 8.0,
            "heading_diff": 0.0, "abs_lat": 0.2, "lateral_closing": 0.0,
        },
        {
            "scene_id": "s1", "pair_id": "1_2", "track_id_a": 1, "track_id_b": 2,
            "t": 1.2, "risk": 50.0, "risk_model": 39.0, "ttc": 1.8,
            "distance": 8.0, "closing_speed": 5.0,
            "heading_diff": 0.0, "abs_lat": 0.2, "lateral_closing": 0.0,
        },
    ])
    ev = extract_events(df, threshold=30.0, max_gap_s=0.5, min_steps=2)
    assert len(ev) == 1
    row = ev.iloc[0]
    assert row["risk_peak"] == 80.0
    assert row["risk_model"] == 22.0
    assert row["risk_model_peak"] == 44.0


def test_synthesize_short_spike_and_report_and_studio_bridge_expose_risk_model_peak(monkeypatch):
    monkeypatch.setattr(api_server, "_get_explainer", lambda: None)
    pairs = pd.DataFrame([
        {
            "scene_id": "s1", "pair_id": "1_2", "t": 2.5,
            "track_id_a": 1, "track_id_b": 2, "cls_a": "car", "cls_b": "person",
            "x_a": 0.0, "y_a": 0.0, "x_b": 4.0, "y_b": 0.0,
            "speed_a": 10.0, "speed_b": 1.0,
            "distance": 4.0, "rel_speed": 9.0, "closing_speed": 9.0,
            "ttc": 0.44, "ttc_2d": 0.44, "miss_distance": 0.0, "t_closest": 0.44,
            "heading_diff": 0.0, "abs_lat": 0.0, "lateral_closing": 0.0,
            "max_decel": 3.0, "density": 2.0,
            "risk": 78.0, "risk_model": 19.4,
        }
    ])
    traj = pd.DataFrame([
        {"t": 2.0, "track_id": 1, "cls": "car", "x": -5.0, "y": 0.0, "speed": 10.0},
        {"t": 2.5, "track_id": 1, "cls": "car", "x": 0.0, "y": 0.0, "speed": 10.0},
        {"t": 2.0, "track_id": 2, "cls": "person", "x": 4.0, "y": 0.0, "speed": 1.0},
        {"t": 2.5, "track_id": 2, "cls": "person", "x": 4.0, "y": 0.0, "speed": 1.0},
    ])

    synth = api_server._synthesize_short_spike_event(
        "job_spike", pairs, {"medium": 30.0, "high": 60.0}, {1: "car", 2: "person"}
    )
    assert float(synth.iloc[0]["risk_model_peak"]) == 19.4

    rep = api_server._build_report_dict(
        "job_spike", "clip.mp4", pd.DataFrame(), pairs, traj, fps=10.0, record_history=False
    )
    assert rep["events"][0]["risk_score"] == 78.0
    assert rep["events"][0]["risk_model_peak"] == 19.4
    assert rep["events"][0]["kinematic_override"] is True

    dash = convert_video_report_to_studio_dashboard(rep, baseline_dashboard={})
    unified_ev = dash["events"]["job_spike"]["events"][0]
    assert unified_ev["risk_peak"] == 78.0
    assert unified_ev["risk_model_peak"] == 19.4
    assert unified_ev["kinematic_override"] is True
    assert dash["events_list"][0]["risk_model_peak"] == 19.4
    assert dash["overview"]["job_spike"]["top_events"][0]["risk_model_peak"] == 19.4


def test_dead9_calibration_quality_wired_through_worker_report_and_bridge(tmp_path, monkeypatch):
    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    (tmp_path / "models/risk").mkdir(parents=True)
    (tmp_path / "models/risk/gbm.joblib").write_bytes(b"stub")

    vid = tmp_path / "calib_clip.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
    for _ in range(6):
        vw.write(np.zeros((480, 640, 3), dtype=np.uint8))
    vw.release()

    calib_path = tmp_path / "calib.json"
    calib_path.write_text(
        json.dumps({
            "pixel_pts": [[120, 420], [520, 420], [420, 180], [220, 180]],
            "world_pts": [[0.0, 0.0], [7.0, 0.0], [7.0, 25.0], [0.0, 25.0]],
        }),
        encoding="utf-8",
    )
    empty_tracks = pd.DataFrame(columns=["scene_id", "frame", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"])

    orig_jobs = dict(api_server.JOBS)
    orig_reports = dict(api_server.REPORTS)
    try:
        with (
            patch.object(api_server, "_get_yolo", return_value=MagicMock()),
            patch.object(api_server, "track_video", return_value=(empty_tracks, 10.0)),
            patch.object(api_server, "_get_scorer", return_value=None),
            patch.object(api_server, "_get_explainer", return_value=None),
            patch.object(api_server, "analyse", return_value=(pd.DataFrame(), pd.DataFrame())),
            patch.object(api_server, "render_video"),
        ):
            api_server.run_pipeline_worker("dead9_job", str(vid), calib_path=str(calib_path), mode="fast")

        rep = api_server.REPORTS["dead9_job"]
        cq = rep["calibration_quality"]
        assert isinstance(cq, dict)
        assert cq["valid"] is True
        assert cq["reprojection_error_m"] is not None
        assert cq["cond"] is not None

        diag = compute_calibration_diagnostics(rep)
        assert diag["reprojection_error_m"] == cq["reprojection_error_m"]
        assert diag["homography_cond"] == round(float(cq["cond"]), 2)
        assert diag["camera_mount_type"] == cq["camera_mount_type"]
        assert diag["calibration_limitations"] == cq["calibration_limitations"]
    finally:
        api_server.JOBS.clear()
        api_server.JOBS.update(orig_jobs)
        api_server.REPORTS.clear()
        api_server.REPORTS.update(orig_reports)
