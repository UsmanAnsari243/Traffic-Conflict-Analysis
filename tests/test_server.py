"""Unit tests for the video upload and AI analysis API server."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from traffic_conflict.server.api_server import (
    _build_report_dict,
    _fallback_motion_tracks,
    generate_markdown_report,
    REPORTS,
)
from traffic_conflict.trajectory.calibration import default_homography


def test_default_homography():
    H = default_homography(1280, 720)
    assert H is not None
    assert H.shape == (3, 3)

    # Test point transformation
    pt = np.array([[[640.0, 700.0]]], dtype=np.float32)
    import cv2
    world = cv2.perspectiveTransform(pt, H)[0][0]
    assert np.isfinite(world[0])
    assert np.isfinite(world[1])


def test_build_report_dict(tmp_path):
    events = pd.DataFrame([{
        "event_id": "test_1",
        "track_id_a": 1,
        "track_id_b": 2,
        "t_peak": 3.45,
        "risk_peak": 85.0,
        "risk_level": "high",
        "min_ttc": 0.8,
        "distance": 4.5,
        "closing_speed": 12.0,
        "conflict_type": "rear_end",
        "summary": "Dangerous tailgating with high closing velocity.",
    }])
    pairs = pd.DataFrame()
    traj = pd.DataFrame([{"t": 1.0, "track_id": 1}, {"t": 1.0, "track_id": 2}])

    report = _build_report_dict("job_test", "sample.mp4", events, pairs, traj, fps=25.0)
    assert report["job_id"] == "job_test"
    assert report["accident_probability"] == 85.0
    assert report["overall_rating"] == "HIGH RISK"
    assert report["total_conflicts"] == 1
    assert len(report["events"]) == 1
    assert report["events"][0]["track_a"] == 1
    assert len(report["primary_factors"]) > 0


def test_fallback_motion_tracks():
    # Test fallback tracker on generated demo video if available
    video_p = "data/samples/demo_traffic.mp4"
    if Path(video_p).exists():
        tracks = _fallback_motion_tracks(video_p, "test_job", 25.0, 1280, 720)
        assert len(tracks) > 0
        assert "track_id" in tracks.columns
        assert "x1" in tracks.columns


def test_api_upload_multipart():
    import io
    import json
    from unittest.mock import MagicMock
    from traffic_conflict.server.api_server import TrafficApiHandler

    handler = TrafficApiHandler.__new__(TrafficApiHandler)
    boundary = "----TestBoundary12345"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="video"; filename="unit_test.mp4"\r\n'
        "Content-Type: video/mp4\r\n\r\n"
        "dummy_video_bytes_content"
        f"\r\n--{boundary}--\r\n"
    ).encode("latin1")

    handler.headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Content-Length": str(len(body)),
    }
    handler.rfile = io.BytesIO(body)
    handler.wfile = io.BytesIO()
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()

    handler._handle_upload()
    response = json.loads(handler.wfile.getvalue().decode("utf-8"))
    assert response["success"] is True
    assert "job_id" in response
    assert response["filename"].endswith("unit_test.mp4")


def test_generate_markdown_report():
    sample_report = {
        "job_id": "test_audit_123",
        "video_filename": "junction_cam.mp4",
        "accident_probability": 78.5,
        "overall_rating": "HIGH RISK",
        "total_conflicts": 2,
        "vehicles_analyzed": 5,
        "video_duration_s": 12.0,
        "events": [
            {
                "event_id": "ev_1",
                "track_a": 10,
                "track_b": 12,
                "time_s": 4.5,
                "risk_score": 78.5,
                "risk_level": "HIGH",
                "min_ttc": 0.9,
                "distance_m": 3.2,
                "closing_speed_kmh": 34.0,
                "conflict_type": "Rear End",
                "reason": "Dangerous tailgating.",
            }
        ],
        "primary_factors": [
            {"factor": "Short Time-to-Collision (TTC)", "impact": "+35% risk contribution"}
        ],
    }

    md = generate_markdown_report(sample_report)
    assert "# 🚦 Traffic Conflict Analysis — Executive Safety Audit Report" in md
    assert "test_audit_123" in md
    assert "78.5%" in md
    assert "Rear End" in md
    assert "Recommended Counterfactual Interventions" in md


def test_api_export_report_endpoints():
    import io
    import json
    from unittest.mock import MagicMock
    from traffic_conflict.server.api_server import TrafficApiHandler

    test_id = "test_export_job"
    REPORTS[test_id] = {
        "job_id": test_id,
        "video_filename": "export_test.mp4",
        "accident_probability": 45.0,
        "overall_rating": "MEDIUM RISK",
        "total_conflicts": 1,
        "vehicles_analyzed": 3,
        "video_duration_s": 8.0,
        "events": [],
        "primary_factors": [],
    }

    # Test Markdown export
    handler_md = TrafficApiHandler.__new__(TrafficApiHandler)
    handler_md.path = f"/api/export-report?job_id={test_id}&format=markdown"
    handler_md.headers = {}
    handler_md.wfile = io.BytesIO()
    handler_md.send_response = MagicMock()
    handler_md.send_header = MagicMock()
    handler_md.end_headers = MagicMock()

    handler_md.do_GET()
    out_md = handler_md.wfile.getvalue().decode("utf-8")
    assert f"Report ID:** `{test_id}`" in out_md

    # Test JSON export
    handler_json = TrafficApiHandler.__new__(TrafficApiHandler)
    handler_json.path = f"/api/export-report?job_id={test_id}&format=json"
    handler_json.headers = {}
    handler_json.wfile = io.BytesIO()
    handler_json.send_response = MagicMock()
    handler_json.send_header = MagicMock()
    handler_json.end_headers = MagicMock()

    handler_json.do_GET()
    out_json = json.loads(handler_json.wfile.getvalue().decode("utf-8"))
    assert out_json["job_id"] == test_id
    assert out_json["accident_probability"] == 45.0


def test_render_video_multi_vehicle_hud(tmp_path):
    from traffic_conflict.utils.visualization import render_video
    video_p = "data/samples/demo_traffic.mp4"
    if not Path(video_p).exists():
        return
    out_mp4 = tmp_path / "test_annotated.mp4"
    tracks = pd.DataFrame([
        {"frame": 0, "track_id": 1, "cls": "car", "x1": 100, "y1": 100, "x2": 200, "y2": 200},
        {"frame": 0, "track_id": 2, "cls": "car", "x1": 300, "y1": 100, "x2": 400, "y2": 200},
    ])
    traj = pd.DataFrame([
        {"frame": 0, "track_id": 1, "speed": 12.0},
        {"frame": 0, "track_id": 2, "speed": 15.0},
    ])
    pairs = pd.DataFrame([
        {"frame": 0, "track_id_a": 1, "track_id_b": 2, "risk": 75.0, "ttc_capped": 1.2, "distance": 8.0},
    ])
    events = pd.DataFrame()

    render_video(video_p, tracks, events, str(out_mp4), traj=traj, pairs=pairs)
    assert out_mp4.exists()
    assert out_mp4.stat().st_size > 0



