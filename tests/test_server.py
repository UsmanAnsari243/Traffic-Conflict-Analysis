"""Unit tests for the video upload and AI analysis API server."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from traffic_conflict.server.api_server import _build_report_dict, _fallback_motion_tracks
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

