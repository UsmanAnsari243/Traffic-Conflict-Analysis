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
        "factors": {"ttc_capped": 1.5, "closing_speed": 0.5},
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
    # primary factors come from the events' SHAP attributions, not placeholder text
    assert [f["feature"] for f in report["primary_factors"]] == ["ttc_capped", "closing_speed"]
    assert report["primary_factors"][0]["impact"].startswith("75%")


def test_report_rating_uses_shared_tiers():
    traj = pd.DataFrame([{"t": 1.0, "track_id": 1}])
    pairs = pd.DataFrame([{"risk": 12.0, "track_id_a": 1, "track_id_b": 2, "t": 1.0, "ttc": 4.0,
                           "distance": 9.0, "closing_speed": 1.0}])
    rep = _build_report_dict("j", "x.mp4", pd.DataFrame(), pairs, traj, fps=25.0)
    assert rep["overall_rating"] == "LOW RISK"          # 10 <= 12 < 30 (configs/risk.yaml)
    assert rep["total_conflicts"] == 0                  # below 'medium' is not an incident
    assert rep["primary_factors"] == [] and rep["interventions"] == []


def _handler(path="/", headers=None):
    import io
    from unittest.mock import MagicMock
    from traffic_conflict.server.api_server import TrafficApiHandler
    h = TrafficApiHandler.__new__(TrafficApiHandler)
    h.path = path
    h.headers = headers or {}
    h.wfile = io.BytesIO()
    h.send_response = MagicMock()
    h.send_header = MagicMock()
    h.end_headers = MagicMock()
    h.send_error = MagicMock()
    return h


def test_static_serving_blocks_path_traversal():
    h = _handler("/outputs/../src/traffic_conflict/server/api_server.py")
    h.do_GET()
    h.send_error.assert_called_once()
    assert h.send_error.call_args[0][0] == 403
    h2 = _handler("/data/%2e%2e/requirements.txt")
    h2.do_GET()
    assert h2.send_error.call_args[0][0] == 403


def test_frontend_data_files_are_served():
    """/data/dashboard.json lives in frontend/data/, not the repo's data/: it must fall through, not 404."""
    import json
    h = _handler("/data/dashboard.json")
    h.do_GET = h.do_GET   # real handler; SimpleHTTPRequestHandler needs these attributes
    h.directory = str(Path(__file__).resolve().parents[1] / "frontend")
    h.request_version = "HTTP/1.1"
    h.command = "GET"
    h.do_GET()
    h.send_error.assert_not_called()
    h.send_response.assert_called_with(200)
    assert json.loads(h.wfile.getvalue())["generated_at"]


def test_range_requests(tmp_path):
    f = tmp_path / "clip.mp4"
    f.write_bytes(bytes(range(100)))
    h = _handler(headers={"Range": "bytes=-10"})
    h._serve_custom_file(f)
    h.send_response.assert_called_with(206)
    assert h.wfile.getvalue() == bytes(range(90, 100))      # suffix range = last 10 bytes
    h = _handler(headers={"Range": "bytes=10-19"})
    h._serve_custom_file(f)
    assert h.wfile.getvalue() == bytes(range(10, 20))
    h = _handler(headers={"Range": "bytes=500-"})
    h._serve_custom_file(f)
    h.send_response.assert_called_with(416)


def test_analyze_rejects_unknown_or_escaping_filename():
    import io
    import json
    for name in ("../../requirements.txt", "does_not_exist.mp4", ""):
        body = json.dumps({"job_id": "x", "filename": name}).encode()
        h = _handler(headers={"Content-Length": str(len(body))})
        h.rfile = io.BytesIO(body)
        h._handle_analyze()
        assert json.loads(h.wfile.getvalue())["error"]
        h.send_response.assert_called_with(400)


def test_kinematic_gate():
    from traffic_conflict.risk.scorer import kinematic_adjust
    inf = np.inf
    f = pd.DataFrame([
        # parked next to parked: model says 70 -> impossible
        dict(distance=3.0, closing_speed=0.0, ttc_2d=inf, miss_distance=3.0, speed_a=0.0, speed_b=0.0),
        # adjacent-lane overtake: closing but will clear by 4.5 m -> capped below medium
        dict(distance=12.0, closing_speed=3.0, ttc_2d=inf, miss_distance=4.5, speed_a=10.0, speed_b=13.0),
        # car pulling out across the path: model missed it, TTC 1.0 s -> floored to high
        dict(distance=8.0, closing_speed=8.0, ttc_2d=1.0, miss_distance=0.5, speed_a=8.0, speed_b=2.0),
        # ordinary risky following, untouched
        dict(distance=10.0, closing_speed=2.0, ttc_2d=4.0, miss_distance=0.2, speed_a=12.0, speed_b=10.0),
    ])
    r = kinematic_adjust(f, [70.0, 65.0, 5.0, 42.0])
    assert r[0] == 0.0
    assert r[1] < 30
    assert r[2] >= 60
    assert r[3] == 42.0


def test_fast_close_pass_is_flagged():
    """Oncoming car passing 3.6 m (centre to centre) away at 150 km/h closing: no collision course, still a near miss."""
    from traffic_conflict.risk.scorer import kinematic_adjust
    f = pd.DataFrame([dict(distance=18.0, closing_speed=42.0, ttc_2d=np.inf, miss_distance=3.6, t_closest=0.42,
                           speed_a=6.0, speed_b=45.0)])
    assert kinematic_adjust(f, [4.6])[0] >= 30


def test_short_high_risk_moment_becomes_an_event():
    """A head-on pass lasts 0.2 s (2 moments at 10 Hz): below min_steps, but kept when its peak is 'high'."""
    from traffic_conflict.risk.events import extract_events
    f = pd.DataFrame({"scene_id": "s", "pair_id": "0_8", "t": [3.8, 3.9], "risk": [60.0, 60.0], "ttc": [0.8, 0.5],
                      "heading_diff": [90.0, 90.0], "abs_lat": [1.0, 1.0], "lateral_closing": [0.0, 0.0]})
    assert extract_events(f, threshold=30, min_steps=3).empty                  # simulation rule: unchanged
    ev = extract_events(f, threshold=30, min_steps=3, keep_if_peak=60)
    assert len(ev) == 1 and ev.iloc[0].min_ttc == 0.5


def test_fallback_motion_tracks():
    # Test fallback tracker on generated demo video if available
    video_p = "data/samples/demo_traffic.mp4"
    if Path(video_p).exists():
        tracks = _fallback_motion_tracks(video_p, "test_job", 25.0, 1280, 720)
        assert len(tracks) > 0
        assert "track_id" in tracks.columns
        assert "x1" in tracks.columns


def test_api_upload_multipart(tmp_path, monkeypatch):
    import io
    import json
    from unittest.mock import MagicMock
    from traffic_conflict.server import api_server
    from traffic_conflict.server.api_server import TrafficApiHandler

    monkeypatch.setattr(api_server, "ROOT", tmp_path)   # never write test uploads into the repo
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
    assert (tmp_path / "data/raw/videos" / response["filename"]).read_bytes() == b"dummy_video_bytes_content"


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



