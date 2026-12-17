"""Unit tests for the video upload and AI analysis API server."""
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from traffic_conflict.server.api_server import (
    REPORTS,
    _build_report_dict,
    generate_markdown_report,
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
        {"distance": 3.0, "closing_speed": 0.0, "ttc_2d": inf, "miss_distance": 3.0, "speed_a": 0.0, "speed_b": 0.0},
        # adjacent-lane overtake: closing but will clear by 4.5 m -> capped below medium
        {"distance": 12.0, "closing_speed": 3.0, "ttc_2d": inf, "miss_distance": 4.5, "speed_a": 10.0, "speed_b": 13.0},
        # car pulling out across the path: model missed it, TTC 1.0 s -> floored to high
        {"distance": 8.0, "closing_speed": 8.0, "ttc_2d": 1.0, "miss_distance": 0.5, "speed_a": 8.0, "speed_b": 2.0},
        # ordinary risky following, untouched
        {"distance": 10.0, "closing_speed": 2.0, "ttc_2d": 4.0, "miss_distance": 0.2, "speed_a": 12.0, "speed_b": 10.0},
    ])
    r = kinematic_adjust(f, [70.0, 65.0, 5.0, 42.0])
    assert r[0] == 0.0
    assert r[1] < 30
    assert r[2] >= 60
    assert r[3] == 42.0


def test_fast_close_pass_is_flagged():
    """Oncoming car passing 3.6 m (centre to centre) away at 150 km/h closing: no collision course, still a near miss."""
    from traffic_conflict.risk.scorer import kinematic_adjust
    f = pd.DataFrame([{"distance": 18.0, "closing_speed": 42.0, "ttc_2d": np.inf, "miss_distance": 3.6, "t_closest": 0.42,
                           "speed_a": 6.0, "speed_b": 45.0}])
    assert kinematic_adjust(f, [4.6])[0] >= 30


def test_short_high_risk_moment_becomes_an_event():
    """A head-on pass lasts 0.2 s (2 moments at 10 Hz): below min_steps, but kept when its peak is 'high'."""
    from traffic_conflict.risk.events import extract_events
    f = pd.DataFrame({"scene_id": "s", "pair_id": "0_8", "t": [3.8, 3.9], "risk": [60.0, 60.0], "ttc": [0.8, 0.5],
                      "heading_diff": [90.0, 90.0], "abs_lat": [1.0, 1.0], "lateral_closing": [0.0, 0.0]})
    assert extract_events(f, threshold=30, min_steps=3).empty                  # simulation rule: unchanged
    ev = extract_events(f, threshold=30, min_steps=3, keep_if_peak=60)
    assert len(ev) == 1 and ev.iloc[0].min_ttc == 0.5


def test_api_upload_deduplicates_and_blocks_annotated(tmp_path, monkeypatch):
    import io
    import json
    from unittest.mock import MagicMock

    from traffic_conflict.server import api_server
    from traffic_conflict.server.api_server import TrafficApiHandler

    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    boundary = "----TestBoundaryDedup"

    def _upload_req(fname: str, content: bytes):
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="video"; filename="{fname}"\r\n'
            "Content-Type: video/mp4\r\n\r\n"
        ).encode("latin1") + content + f"\r\n--{boundary}--\r\n".encode("latin1")
        h = TrafficApiHandler.__new__(TrafficApiHandler)
        h.headers = {"Content-Type": f"multipart/form-data; boundary={boundary}", "Content-Length": str(len(body))}
        h.rfile = io.BytesIO(body)
        h.wfile = io.BytesIO()
        h.send_response = MagicMock()
        h.send_header = MagicMock()
        h.end_headers = MagicMock()
        h._handle_upload()
        return h, json.loads(h.wfile.getvalue().decode("utf-8"))

    _, r1 = _upload_req("first.mp4", b"identical_mp4_payload_12345")
    _, r2 = _upload_req("second_copy.mp4", b"identical_mp4_payload_12345")
    assert r1["filename"] == r2["filename"]
    assert r2["deduplicated"] is True
    assert len(list((tmp_path / "data/raw/videos").glob("*.mp4"))) == 1

    h_ann, r_ann = _upload_req("annotated_conflict_video_123_abc.mp4", b"other_bytes")
    h_ann.send_response.assert_called_with(400)
    assert "annotated" in r_ann["error"].lower()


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
    import cv2

    from traffic_conflict.utils.visualization import render_video

    video_p = tmp_path / "render_src.mp4"
    vw = cv2.VideoWriter(str(video_p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
    for _ in range(4):
        vw.write(np.full((360, 640, 3), 50, dtype=np.uint8))
    vw.release()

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

    render_video(str(video_p), tracks, events, str(out_mp4), traj=traj, pairs=pairs)
    assert out_mp4.exists()
    assert out_mp4.stat().st_size > 0


def test_empty_detections_on_blank_video_report_zero_vehicles(tmp_path, monkeypatch):
    """A video with 0 YOLO detections must report 0 vehicles/conflicts rather than inventing dummy boxes."""
    from unittest.mock import MagicMock, patch

    import cv2

    from traffic_conflict.server import api_server

    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    (tmp_path / "models/risk").mkdir(parents=True)
    (tmp_path / "models/risk/gbm.joblib").write_bytes(b"stub")
    blank = tmp_path / "blank.mp4"
    vw = cv2.VideoWriter(str(blank), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(12):
        vw.write(frame)
    vw.release()

    orig_jobs = dict(api_server.JOBS)
    orig_reports = dict(api_server.REPORTS)
    try:
        empty_tracks = pd.DataFrame(columns=["scene_id", "frame", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"])
        with (
            patch.object(api_server, "_get_yolo", return_value=MagicMock()),
            patch.object(api_server, "track_video", return_value=(empty_tracks, 10.0)),
            patch.object(api_server, "_get_scorer", return_value=None),
            patch.object(api_server, "_get_explainer", return_value=None),
            patch.object(api_server, "analyse", return_value=(pd.DataFrame(), pd.DataFrame())),
            patch.object(api_server, "render_video"),
        ):
            api_server.run_pipeline_worker("blank_job", str(blank), calib_path=None, mode="fast")
        rep = api_server.REPORTS["blank_job"]
        assert rep["vehicles_analyzed"] == 0
        assert rep["total_conflicts"] == 0

        calib = tmp_path / "calib.json"
        calib.write_text('{"pixel_pts": [[40, 200], [280, 200], [200, 80], [120, 80]], "world_pts": [[0, 0], [7, 0], [7, 30], [0, 30]]}', encoding="utf-8")
        with (
            patch.object(api_server, "_get_yolo", return_value=MagicMock()),
            patch.object(api_server, "track_video", return_value=(empty_tracks, 10.0)),
            patch.object(api_server, "_get_scorer", return_value=None),
            patch.object(api_server, "_get_explainer", return_value=None),
            patch.object(api_server, "analyse", return_value=(pd.DataFrame(), pd.DataFrame())),
            patch.object(api_server, "render_video"),
        ):
            api_server.run_pipeline_worker("calib_job", str(blank), calib_path=str(calib), mode="fast")
        assert api_server.REPORTS["calib_job"]["calibration_status"] == "manual_4pt_homography"
    finally:
        api_server.JOBS.clear()
        api_server.JOBS.update(orig_jobs)
        api_server.REPORTS.clear()
        api_server.REPORTS.update(orig_reports)


def test_api_predict_and_disk_report_persistence(tmp_path, monkeypatch):
    import io
    import json

    from traffic_conflict.server import api_server

    # 1. Test POST /api/predict
    body = json.dumps({
        "dist": 8, "v1": 75, "v2": 25, "angleDeg": 0, "decel": 5.0, "inZone": False, "density": "med"
    }).encode()
    h = _handler(path="/api/predict", headers={"Content-Length": str(len(body))})
    h.rfile = io.BytesIO(body)
    h._handle_predict()
    h.send_response.assert_called_with(200)
    pred = json.loads(h.wfile.getvalue().decode("utf-8"))
    assert 0 <= pred["riskScore"] <= 100
    assert "factors" in pred and len(pred["factors"]) > 0
    assert pred["drac"] >= 0

    # 2. Test /api/report loads persisted report.json after memory clear
    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    out_dir = tmp_path / "outputs" / "persisted_job"
    out_dir.mkdir(parents=True)
    rep_data = {"job_id": "persisted_job", "accident_probability": 42.0, "overall_rating": "MEDIUM RISK"}
    (out_dir / "report.json").write_text(json.dumps(rep_data), encoding="utf-8")
    REPORTS.pop("persisted_job", None)

    h2 = _handler(path="/api/report?job_id=persisted_job")
    h2.directory = str(tmp_path)
    h2.do_GET()
    h2.send_response.assert_called_with(200)
    got = json.loads(h2.wfile.getvalue().decode("utf-8"))
    assert got["job_id"] == "persisted_job" and got["accident_probability"] == 42.0


def test_streaming_multipart_upload_large_and_jobs_endpoint(tmp_path, monkeypatch):
    import io
    import json
    from unittest.mock import MagicMock

    from traffic_conflict.server import api_server
    from traffic_conflict.server.api_server import TrafficApiHandler

    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    boundary = "----StreamBoundary98765"
    # >1.2 MB payload to force multi-chunk boundary scanning across chunk borders
    binary_payload = (bytes(range(256)) * 5000) + b"TAIL_MARKER"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="meta"\r\n\r\n'
        "ignored_field\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="video"; filename="dashcam clip.mp4"\r\n'
        "Content-Type: video/mp4\r\n\r\n"
    ).encode() + binary_payload + f"\r\n--{boundary}--\r\n".encode()

    handler = TrafficApiHandler.__new__(TrafficApiHandler)
    handler.headers = {
        "Content-Type": f'multipart/form-data; boundary="{boundary}"',
        "Content-Length": str(len(body)),
    }
    handler.rfile = io.BytesIO(body)
    handler.wfile = io.BytesIO()
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()

    handler._handle_upload()
    res = json.loads(handler.wfile.getvalue().decode("utf-8"))
    assert res["success"] is True
    assert res["bytes"] == len(binary_payload)
    saved = (tmp_path / "data/raw/videos" / res["filename"]).read_bytes()
    assert saved == binary_payload

    # Verify /api/jobs discovers persisted outputs/*/report.json
    rep_dir = tmp_path / "outputs" / "job_alpha"
    rep_dir.mkdir(parents=True)
    (rep_dir / "report.json").write_text(json.dumps({
        "job_id": "job_alpha", "video_filename": "clip.mp4",
        "accident_probability": 64.0, "overall_rating": "HIGH RISK",
        "total_conflicts": 2, "video_duration_s": 5.0, "analysis_seconds": 1.8,
    }), encoding="utf-8")
    hj = _handler(path="/api/jobs")
    hj.do_GET()
    hj.send_response.assert_called_with(200)
    jobs_payload = json.loads(hj.wfile.getvalue().decode("utf-8"))
    assert any(j["job_id"] == "job_alpha" and j["accident_probability"] == 64.0 for j in jobs_payload["jobs"])


def test_upload_enforces_max_upload_bytes_413_and_cleans_part(tmp_path, monkeypatch):
    import io
    import json
    from unittest.mock import MagicMock

    from traffic_conflict.server import api_server
    from traffic_conflict.server.api_server import TrafficApiHandler

    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    monkeypatch.setattr(api_server, "MAX_UPLOAD_BYTES", 1024)

    # 1. Header Content-Length exceeding MAX_UPLOAD_BYTES -> immediate 413
    h1 = _handler(path="/api/upload", headers={
        "Content-Type": "multipart/form-data; boundary=----Bnd",
        "Content-Length": "2048",
    })
    h1.rfile = io.BytesIO(b"")
    h1._handle_upload()
    h1.send_response.assert_called_with(413)
    assert json.loads(h1.wfile.getvalue())["error"] == "File exceeds 500 MB upload limit"

    # 2. Streamed payload exceeding MAX_UPLOAD_BYTES mid-stream -> 413 and cleans .tmp_*.part
    boundary = "----OverflowBoundary"
    payload = b"X" * 1500
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="video"; filename="big.mp4"\r\n'
        "Content-Type: video/mp4\r\n\r\n"
    ).encode("latin1") + payload + f"\r\n--{boundary}--\r\n".encode("latin1")

    class _OversizedStream:
        def __init__(self, raw: bytes):
            self._bio = io.BytesIO(raw)

        def read(self, n: int = -1) -> bytes:
            # Force returning all remaining bytes to test mid-stream byte-cap guard & .part cleanup
            return self._bio.read() if n > 0 else b""

    h2 = TrafficApiHandler.__new__(TrafficApiHandler)
    h2.headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Content-Length": "1024",
    }
    h2.rfile = _OversizedStream(body)
    h2.wfile = io.BytesIO()
    h2.send_response = MagicMock()
    h2.send_header = MagicMock()
    h2.end_headers = MagicMock()
    h2._handle_upload()
    h2.send_response.assert_called_with(413)
    assert json.loads(h2.wfile.getvalue())["error"] == "File exceeds 500 MB upload limit"
    raw_dir = tmp_path / "data/raw/videos"
    if raw_dir.exists():
        assert list(raw_dir.glob(".tmp_*.part")) == []


def test_calibrate_preview_perspective_projection_and_validation():
    import io
    import json

    from traffic_conflict.trajectory.calibration import fit_homography, pixels_to_metres

    # Trapezoidal perspective view (horizon narrowing at top)
    pixel_pts = [[360, 260], [920, 260], [1180, 680], [100, 680]]
    world_pts = [[0.0, 30.0], [10.0, 30.0], [10.0, 0.0], [0.0, 0.0]]
    zone_pts = [[500, 360], [780, 360], [880, 560], [400, 560]]
    tripwires_px = [{"name": "North Gate", "p1": [420, 300], "p2": [860, 300]}]

    body = json.dumps({
        "pixel_pts": pixel_pts,
        "world_pts": world_pts,
        "zone_pts": zone_pts,
        "tripwires_px": tripwires_px,
        "img_w": 1280,
        "img_h": 720,
    }).encode("utf-8")

    h = _handler(path="/api/calibrate-preview", headers={"Content-Length": str(len(body))})
    h.rfile = io.BytesIO(body)
    h._handle_calibrate_preview()
    h.send_response.assert_called_with(200)
    res = json.loads(h.wfile.getvalue().decode("utf-8"))
    assert res["ok"] is True
    assert res["reprojection_error_m"] < 0.05
    assert len(res["zone_world"]) == 4
    assert len(res["tripwires"]) == 1
    assert res["tripwires"][0]["name"] == "North Gate"
    assert len(res["grid_lines"]) >= 4

    # Verify true perspective projection matches cv2.perspectiveTransform (NOT a linear bounding box!)
    H = fit_homography(pixel_pts, world_pts)
    expected_zone = pixels_to_metres(H, zone_pts)
    assert np.allclose(res["zone_world"], expected_zone, atol=1e-2)
    # Naive linear y mapping of v=360 inside [260, 680] would give (1 - 100/420)*30 = 22.86m,
    # whereas perspective projection correctly puts v=360 closer to the far edge (~14-18m)
    naive_linear_y = (1.0 - (360.0 - 260.0) / (680.0 - 260.0)) * 30.0
    assert abs(res["zone_world"][0][1] - naive_linear_y) > 2.0

    # Invalid < 4 points -> HTTP 400
    bad_body = json.dumps({"pixel_pts": pixel_pts[:3], "world_pts": world_pts[:3]}).encode()
    hb1 = _handler(path="/api/calibrate-preview", headers={"Content-Length": str(len(bad_body))})
    hb1.rfile = io.BytesIO(bad_body)
    hb1._handle_calibrate_preview()
    hb1.send_response.assert_called_with(400)

    # Collinear / singular points -> HTTP 400
    col_body = json.dumps({
        "pixel_pts": [[0, 0], [10, 10], [20, 20], [30, 30]],
        "world_pts": world_pts,
    }).encode()
    hb2 = _handler(path="/api/calibrate-preview", headers={"Content-Length": str(len(col_body))})
    hb2.rfile = io.BytesIO(col_body)
    hb2._handle_calibrate_preview()
    hb2.send_response.assert_called_with(400)


def test_reanalyze_analytics_updates_report_fast(tmp_path, monkeypatch):
    import io
    import json

    from traffic_conflict.server import api_server

    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    job_id = "reanalyze_job_1"
    out_dir = tmp_path / "outputs" / job_id
    out_dir.mkdir(parents=True)

    # Persisted trajectories moving West -> East across x = 10 gate
    traj_rows = []
    for k in range(12):
        t = k * 0.5
        traj_rows.append({"scene_id": job_id, "source": "video", "frame": k * 5, "t": t, "track_id": 1,
                          "cls": "car", "x": 2.0 + k * 2.0, "y": 5.0, "vx": 4.0, "vy": 0.0,
                          "speed": 4.0, "accel": 0.0, "heading": 0.0, "u": 100.0, "v": 200.0})
        traj_rows.append({"scene_id": job_id, "source": "video", "frame": k * 5, "t": t, "track_id": 2,
                          "cls": "person", "x": 12.0, "y": 2.0 + k * 0.5, "vx": 0.0, "vy": 1.0,
                          "speed": 1.0, "accel": 0.0, "heading": 1.57, "u": 150.0, "v": 220.0})
    pd.DataFrame(traj_rows).to_csv(out_dir / "trajectories.csv", index=False)
    pd.DataFrame([{
        "event_id": "ev_1", "track_id_a": 1, "track_id_b": 2, "risk_peak": 65.0, "risk_level": "high",
    }]).to_csv(out_dir / "events.csv", index=False)
    (out_dir / "report.json").write_text(json.dumps({
        "job_id": job_id, "video_filename": "clip.mp4", "bev_map": {"tracks": [], "pins": [], "zone": None}
    }), encoding="utf-8")

    try:
        REPORTS.pop(job_id, None)
        body = json.dumps({
            "job_id": job_id,
            "tripwires": [{"name": "Eastbound Gate", "p1": [10.0, 0.0], "p2": [10.0, 10.0]}],
            "zone_world": [[8.0, 0.0], [16.0, 0.0], [16.0, 10.0], [8.0, 10.0]],
            "speed_limit_kmh": 30.0,
        }).encode()
        h = _handler(path="/api/reanalyze-analytics", headers={"Content-Length": str(len(body))})
        h.rfile = io.BytesIO(body)
        h._handle_reanalyze_analytics()
        h.send_response.assert_called_with(200)
        res = json.loads(h.wfile.getvalue().decode("utf-8"))
        assert res["ok"] is True
        ta = res["traffic_analytics"]
        assert ta["turning_movements"]["mode"] == "virtual_tripwires"
        assert ta["turning_movements"]["gate_counts"]["Eastbound Gate"]["in"] + ta["turning_movements"]["gate_counts"]["Eastbound Gate"]["out"] >= 1
        assert ta["speeds_kmh"]["speed_limit_kmh"] == 30.0
        assert ta["exposure_rates"]["vru_conflicts"] == 1
        # Persisted report.json + REPORTS updated
        persisted = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        assert persisted["traffic_analytics"]["speeds_kmh"]["speed_limit_kmh"] == 30.0
        assert REPORTS[job_id]["traffic_analytics"]["turning_movements"]["mode"] == "virtual_tripwires"
    finally:
        REPORTS.pop(job_id, None)


def test_predict_sandbox_extended_ssm_and_override_fields():
    import io
    import json

    # Tight fast rear-end closing -> triggers kinematic safety floor / override + extended SSM fields
    body = json.dumps({
        "dist": 7, "v1": 80, "v2": 20, "angleDeg": 0, "decel": 4.0, "inZone": False, "density": "med"
    }).encode()
    h = _handler(path="/api/predict", headers={"Content-Length": str(len(body))})
    h.rfile = io.BytesIO(body)
    h._handle_predict()
    h.send_response.assert_called_with(200)
    pred = json.loads(h.wfile.getvalue().decode("utf-8"))
    for key in ("riskScore", "rawModelScore", "kinematicOverride", "ttcObb", "mttc", "psd", "deltaV"):
        assert key in pred
    assert isinstance(pred["kinematicOverride"], bool)
    assert pred["psd"] is not None and pred["psd"] < 1.0
    assert pred["deltaV"] > 0.0
    assert pred["rawModelScore"] >= 0.0

    # Fast close-pass scenario (miss < 4m, closing > 8 m/s, t_closest < 1.5s) -> kinematicOverride True
    cp_body = json.dumps({
        "dist": 14, "v1": 40, "v2": 90, "angleDeg": 180, "latOffset": 2.8, "decel": 0.0, "inZone": False, "density": "low"
    }).encode()
    h2 = _handler(path="/api/predict", headers={"Content-Length": str(len(cp_body))})
    h2.rfile = io.BytesIO(cp_body)
    h2._handle_predict()
    h2.send_response.assert_called_with(200)
    pred2 = json.loads(h2.wfile.getvalue().decode("utf-8"))
    assert pred2["riskScore"] >= 30.0
    assert pred2["kinematicOverride"] is True


def test_bounded_executor_fifo_and_disk_pruning(tmp_path, monkeypatch):
    import os
    import time

    from traffic_conflict.server import api_server

    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    assert api_server._EXECUTOR._max_workers == api_server.MAX_WORKERS

    # Test FIFO bounds on JOBS and REPORTS
    orig_jobs = dict(api_server.JOBS)
    orig_reports = dict(api_server.REPORTS)
    try:
        api_server.JOBS.clear()
        api_server.REPORTS.clear()
        for i in range(api_server.MAX_MEMORY_JOBS + 5):
            api_server._store_job(f"j_{i}", {"job_id": f"j_{i}", "status": "completed"})
            api_server._store_report(f"r_{i}", {"job_id": f"r_{i}"})
        assert len(api_server.JOBS) == api_server.MAX_MEMORY_JOBS
        assert "j_0" not in api_server.JOBS and f"j_{api_server.MAX_MEMORY_JOBS + 4}" in api_server.JOBS
        assert len(api_server.REPORTS) == api_server.MAX_MEMORY_JOBS
        assert "r_0" not in api_server.REPORTS and f"r_{api_server.MAX_MEMORY_JOBS + 4}" in api_server.REPORTS
    finally:
        api_server.JOBS.clear()
        api_server.JOBS.update(orig_jobs)
        api_server.REPORTS.clear()
        api_server.REPORTS.update(orig_reports)

    # Only stale partial uploads are cleaned; user files survive and outputs/ is untouched
    raw_dir = tmp_path / "data/raw/videos"
    raw_dir.mkdir(parents=True)
    out_dir = tmp_path / "outputs/keep_job"
    out_dir.mkdir(parents=True)
    (out_dir / "report.json").write_text("{}", encoding="utf-8")
    (out_dir / "annotated.mp4").write_bytes(b"mp4")

    stale_part = raw_dir / ".tmp_old.part"
    stale_part.write_bytes(b"part")
    old_ts = time.time() - 7200
    os.utime(stale_part, (old_ts, old_ts))

    fresh_part = raw_dir / ".tmp_fresh.part"
    fresh_part.write_bytes(b"part")

    notes = raw_dir / "field_notes.txt"
    notes.write_text("user file", encoding="utf-8")
    os.utime(notes, (old_ts, old_ts))

    base_t = time.time() - 100
    for idx in range(19):
        vf = raw_dir / f"vid_{idx:02d}.mp4"
        vf.write_bytes(b"v")
        os.utime(vf, (base_t + idx, base_t + idx))

    api_server._prune_raw_uploads()
    assert not stale_part.exists()
    assert fresh_part.exists()
    remaining_vids = sorted(p.name for p in raw_dir.glob("vid_*.mp4"))
    assert remaining_vids == [f"vid_{i:02d}.mp4" for i in range(19)], "user videos must never be pruned"
    assert notes.exists()
    assert (out_dir / "report.json").exists() and (out_dir / "annotated.mp4").exists()


def test_short_spike_shap_parity_traffic_analytics_and_markdown():
    traj = pd.DataFrame([
        {"scene_id": "s1", "frame": 0, "t": 0.0, "track_id": 1, "cls": "car", "x": 0.0, "y": 0.0, "vx": 15.0, "vy": 0.0, "speed": 15.0, "accel": -5.0, "heading": 0.0},
        {"scene_id": "s1", "frame": 5, "t": 0.5, "track_id": 1, "cls": "car", "x": 7.5, "y": 0.0, "vx": 15.0, "vy": 0.0, "speed": 15.0, "accel": -5.0, "heading": 0.0},
        {"scene_id": "s1", "frame": 0, "t": 0.0, "track_id": 2, "cls": "bicycle", "x": 12.0, "y": 0.0, "vx": 2.0, "vy": 0.0, "speed": 2.0, "accel": 0.0, "heading": 0.0},
        {"scene_id": "s1", "frame": 5, "t": 0.5, "track_id": 2, "cls": "bicycle", "x": 13.0, "y": 0.0, "vx": 2.0, "vy": 0.0, "speed": 2.0, "accel": 0.0, "heading": 0.0},
    ])
    # Single moment high risk (events DataFrame empty) -> triggers short-spike synthesis + SHAP + override parity
    pairs = pd.DataFrame([{
        "scene_id": "s1", "pair_id": "1_2", "frame": 5, "t": 0.5,
        "track_id_a": 1, "track_id_b": 2, "cls_a": "car", "cls_b": "bicycle",
        "x_a": 7.5, "y_a": 0.0, "x_b": 13.0, "y_b": 0.0,
        "vx_a": 15.0, "vy_a": 0.0, "vx_b": 2.0, "vy_b": 0.0,
        "speed_a": 15.0, "speed_b": 2.0, "accel_a": -5.0, "accel_b": 0.0,
        "distance": 5.5, "rel_speed": 13.0, "closing_speed": 13.0,
        "ttc": 0.35, "ttc_2d": 0.35, "ttc_obb": 0.3, "mttc": 0.32, "drac": 28.0,
        "miss_distance": 0.0, "t_closest": 0.4, "heading_diff": 0.0, "abs_lat": 0.0,
        "lateral_closing": 0.0, "max_decel": 5.0, "density": 1.0,
        "risk": 72.0, "risk_model": 15.0,
    }])
    cf = pd.DataFrame([{
        "event_id": "j_spike_peak", "vehicle": 1, "intervention": "slow_down",
        "risk_before": 72.0, "risk_after": 22.0, "reduction_pct": 69.4,
        "secondary_risk_created": True, "max_secondary_risk": 38.5,
    }])
    rep = _build_report_dict(
        "j_spike", "dashcam.mp4", pd.DataFrame(), pairs, traj, fps=10.0,
        counterfactuals=cf, motion_info={"vfr": True, "auto_calibrated": True},
    )
    assert rep["total_conflicts"] == 1
    assert rep["vfr"] is True
    assert rep["auto_calibrated"] is True
    assert rep["device"] in ("cpu", "cuda")
    assert len(rep["primary_factors"]) >= 1
    ev0 = rep["events"][0]
    assert ev0["subtype"].startswith("vru_")
    assert ev0["kinematic_override"] is True
    assert "override" in ev0["reason"].lower() or "ttc" in ev0["reason"].lower()
    assert rep["interventions"][0]["secondary_risk_created"] is True
    assert rep["interventions"][0]["max_secondary_risk"] == 38.5
    ta = rep["traffic_analytics"]
    assert "volume_and_mix" in ta and "speeds_kmh" in ta and "exposure_rates" in ta

    md = generate_markdown_report(rep)
    assert "hourly_flow_rate" in md
    assert "p85_v85" in md
    assert "tailgating_events" in md
    assert "conflicts_per_1k_vehicles" in md
    assert "Compliance Violations" in md


def test_live_endpoints_telemetry_stream_security_and_stop(tmp_path, monkeypatch):
    import json
    from unittest.mock import MagicMock, patch

    import cv2

    from traffic_conflict.server import api_server

    monkeypatch.setattr(api_server, "ROOT", tmp_path)

    # 1. GET /api/live-telemetry returns expected schema
    ht = _handler(path="/api/live-telemetry")
    ht.do_GET()
    ht.send_response.assert_called_with(200)
    tele = json.loads(ht.wfile.getvalue().decode("utf-8"))
    for k in ("running", "source", "fps", "vehicles", "alerts", "recent_conflicts"):
        assert k in tele

    # 2. Path traversal outside data/ blocked with 403
    hb = _handler(path="/api/live-stream?source=../../secret.mp4")
    hb.do_GET()
    hb.send_response.assert_called_with(403)

    # 3. Valid real video MJPEG stream inside data/raw/videos bounded by max_frames
    real_vid = tmp_path / "data/raw/videos/live_clip.mp4"
    real_vid.parent.mkdir(parents=True)
    vw = cv2.VideoWriter(str(real_vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for _ in range(5):
        vw.write(np.zeros((120, 160, 3), dtype=np.uint8))
    vw.release()

    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "t.db"))
    from traffic_conflict.pipeline import camera_manager

    with patch.object(camera_manager, "LiveConflictDetector") as mock_det_cls:   # detector is mocked
        det = MagicMock()
        det.current_fps = 24.5
        det.tracks_history = {1: [{"t": 0.1}], 2: [{"t": 0.1}]}
        det.latest_tracks = [
            {"id": 1, "cls": "car", "conf": 0.9, "speed_kmh": 42.0, "distance_m": 11.2, "risk": 62.0, "level": "high"},
            {"id": 2, "cls": "car", "conf": 0.88, "speed_kmh": 30.0, "distance_m": 15.2, "risk": 62.0, "level": "high"},
        ]
        det.ego_speed_kmh = 35.0
        det.ego_motion, det.world_origin, det.ml_error, det.ml_scorer = "measured", (0.0, 0.0), None, None
        det.camera_mode = "moving"
        det.process_frame.side_effect = lambda fr, timestamp=None: (
            fr, [{"id_a": 1, "id_b": 2, "risk": 62.0, "level": "high", "ttc": 1.1, "distance": 4.0, "vru_involved": False}]
        )
        mock_det_cls.return_value = det

        hs = _handler(path="/api/live-stream?source=raw/videos/live_clip.mp4&mode=fast&max_frames=2")
        hs.do_GET()
        hs.send_response.assert_called_with(200)
        raw_stream = hs.wfile.getvalue()
        assert 1 <= raw_stream.count(b"--frame\r\n") <= 2      # the engine drops stale frames rather than lag
        assert b"Content-Type: image/jpeg" in raw_stream

    # Telemetry reflects last streamed frame & stopped state after stream exits
    ht2 = _handler(path="/api/live-telemetry")
    ht2.do_GET()
    tele2 = json.loads(ht2.wfile.getvalue().decode("utf-8"))
    assert tele2["running"] is False
    assert tele2["frame"] >= 1 and tele2["ego_speed_kmh"] == 35.0

    # 4. POST /api/live-stop sets stop flag cleanly
    hp = _handler(path="/api/live-stop")
    hp.do_POST()
    hp.send_response.assert_called_with(200)
    assert json.loads(hp.wfile.getvalue())["stopped"] is True


def test_run_pipeline_worker_uses_auto_estimate_homography(tmp_path, monkeypatch):
    from unittest.mock import MagicMock, patch

    import cv2

    from traffic_conflict.server import api_server

    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    (tmp_path / "models/risk").mkdir(parents=True)
    (tmp_path / "models/risk/gbm.joblib").write_bytes(b"stub")
    vid = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(12):
        vw.write(np.zeros((240, 320, 3), dtype=np.uint8))
    vw.release()

    custom_H = np.array([[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, -0.001, 1.0]], dtype=float)
    tracks_df = pd.DataFrame([
        {"scene_id": "auto_j", "frame": f, "track_id": 1, "cls": "car", "conf": 0.9, "x1": 50.0, "y1": 100.0, "x2": 100.0, "y2": 150.0}
        for f in range(12)
    ])
    traj_df = pd.DataFrame([
        {"scene_id": "auto_j", "source": "video", "frame": 0, "t": 0.0, "track_id": 1, "cls": "car",
         "x": 1.0, "y": 1.0, "vx": 5.0, "vy": 0.0, "speed": 5.0, "accel": 0.0, "heading": 0.0, "u": 75.0, "v": 150.0}
    ])

    orig_jobs = dict(api_server.JOBS)
    orig_reports = dict(api_server.REPORTS)
    try:
        with (
            patch.object(api_server, "_get_yolo", return_value=MagicMock()),
            patch.object(api_server, "track_video", return_value=(tracks_df, 25.0)),
            patch.object(api_server, "detect_active_area", return_value=None),
            patch.object(api_server, "auto_estimate_homography", return_value=custom_H) as mock_auto_h,
            patch.object(api_server, "tracks_to_trajectories", return_value=traj_df),
            patch.object(api_server, "_get_scorer", return_value=None),
            patch.object(api_server, "_get_explainer", return_value=None),
            patch.object(api_server, "analyse", return_value=(pd.DataFrame(), pd.DataFrame())),
            patch.object(api_server, "render_video"),
        ):
            api_server.run_pipeline_worker("auto_j", str(vid), calib_path=None, mode="fast", speed_limit_kmh=40.0)
        mock_auto_h.assert_called_once()
        rep = api_server.REPORTS["auto_j"]
        assert rep["auto_calibrated"] is True
        assert rep["traffic_analytics"]["speeds_kmh"]["speed_limit_kmh"] == 40.0
    finally:
        api_server.JOBS.clear()
        api_server.JOBS.update(orig_jobs)
        api_server.REPORTS.clear()
        api_server.REPORTS.update(orig_reports)







def test_finished_job_is_not_overwritten_by_a_reused_id(monkeypatch):
    from traffic_conflict.server import api_server

    monkeypatch.setitem(api_server.REPORTS, "job_done_1", {"job_id": "job_done_1"})
    assert api_server._analysis_job_id("job_done_1") != "job_done_1"
    assert api_server._analysis_job_id("job_fresh_1") == "job_fresh_1"


def test_detector_failure_fails_the_job_without_a_report(tmp_path, monkeypatch):
    from traffic_conflict.server import api_server

    model = tmp_path / "models/risk/gbm.joblib"   # fixture: only its existence is checked
    model.parent.mkdir(parents=True)
    model.write_bytes(b"fixture")

    def broken_detector(_weights):
        raise OSError("weights unavailable")

    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    monkeypatch.setattr(api_server, "_get_yolo", broken_detector)
    api_server.run_pipeline_worker("job_nodet_1", str(tmp_path / "missing.mp4"))

    assert api_server.JOBS["job_nodet_1"]["status"] == "failed"
    assert "detection failed" in api_server.JOBS["job_nodet_1"]["error"]
    assert "job_nodet_1" not in api_server.REPORTS
    assert not (tmp_path / "outputs/job_nodet_1/report.json").exists()
    api_server.JOBS.pop("job_nodet_1", None)


def test_data_folder_serves_videos_only(tmp_path, monkeypatch):
    from traffic_conflict.server import api_server

    (tmp_path / "data/raw/videos").mkdir(parents=True)
    for name in ("app_state.sqlite", "app_state.sqlite-wal", "raw/videos/notes.txt"):
        (tmp_path / "data" / name).write_bytes(b"fixture")
    (tmp_path / "data/raw/videos/clip.mp4").write_bytes(b"fixture")
    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    monkeypatch.delenv("TCA_API_TOKEN", raising=False)

    for path in ("/data/app_state.sqlite", "/data/app_state.sqlite-wal",
                 "/data/raw/videos/notes.txt", "/data/%61pp_state.sqlite"):
        h = _handler(path)
        h.do_GET()
        assert h.send_error.call_args[0][0] == 403, path
        assert h.wfile.getvalue() == b""

    h = _handler("/data/raw/videos/clip.mp4")
    h.do_GET()
    h.send_error.assert_not_called()
    assert h.wfile.getvalue() == b"fixture"


def test_export_filename_and_upload_response_leak_nothing(monkeypatch):
    from traffic_conflict.server import api_server

    job_id = 'job_x"\r\nSet-Cookie: a=b'
    monkeypatch.setitem(api_server.REPORTS, job_id, {"job_id": job_id})
    monkeypatch.delenv("TCA_API_TOKEN", raising=False)
    h = _handler("/api/export-report?format=json&job_id=" + urllib.parse.quote(job_id))
    h.do_GET()
    disposition = dict(c[0] for c in h.send_header.call_args_list)["Content-Disposition"]
    assert "\r" not in disposition and "\n" not in disposition and disposition.count('"') == 2


@pytest.mark.parametrize("payload,closing", [(b"half a video", b""), (b"", b"\r\n--B--\r\n")])
def test_upload_rejects_truncated_or_empty_video(tmp_path, monkeypatch, payload, closing):
    import io
    import json

    from traffic_conflict.server import api_server

    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    body = (b'--B\r\nContent-Disposition: form-data; name="video"; filename="cut.mp4"\r\n\r\n'
            + payload + closing)
    declared = len(body) + (0 if closing else 500)     # client disconnects before sending it all
    h = _handler("/api/upload", {"Content-Type": "multipart/form-data; boundary=B",
                                 "Content-Length": str(declared)})
    h.rfile = io.BytesIO(body)
    h._handle_upload()

    h.send_response.assert_called_with(400)
    assert "cut off" in json.loads(h.wfile.getvalue())["error"]
    assert list((tmp_path / "data/raw/videos").iterdir()) == []


def test_prewarmed_detector_is_claimable_by_a_worker(monkeypatch):
    import threading

    import ultralytics

    from traffic_conflict.server import api_server

    monkeypatch.setattr(ultralytics, "YOLO", lambda _path: object())
    monkeypatch.setattr(api_server, "_CACHED_YOLO", {})
    monkeypatch.setattr(api_server, "_YOLO_IN_USE", set())
    monkeypatch.setattr(api_server, "_YOLO_THREAD_LOCAL", threading.local())
    warmed = []
    t = threading.Thread(target=lambda: warmed.append(api_server._get_yolo("w.pt", claim=False)))
    t.start()
    t.join()
    assert not api_server._YOLO_IN_USE
    assert api_server._get_yolo("w.pt") is warmed[0]


@pytest.mark.parametrize("error,status", [(KeyError("state"), 400), (ValueError("bad limit"), 400), (RuntimeError("boom"), 500)])
def test_unexpected_route_errors_answer_with_json(monkeypatch, error, status):
    import json

    from traffic_conflict.server import api_server

    def explode(*_a, **_k):
        raise error

    monkeypatch.setattr(api_server, "handle_v1_get", explode)
    monkeypatch.delenv("TCA_API_TOKEN", raising=False)
    h = _handler("/api/v1/history?limit=x")
    h.do_GET()
    h.send_response.assert_called_with(status)
    assert json.loads(h.wfile.getvalue())["error"]


def test_studio_payload_reports_unknowns_as_unknown():
    from traffic_conflict.server.studio_bridge import (
        convert_video_report_to_studio_dashboard,
    )

    out = convert_video_report_to_studio_dashboard({"job_id": "sparse"}, baseline_dashboard={})
    source = out["data_source"]
    assert source["fps"] is None
    assert source["detector"] == "not reported" and source["device"] == "not reported"
    assert source["overall_rating"] == "NOT RATED"
    assert source["surrogate_conflict_score"] is None
    assert out["kpis"]["peak_risk_pct"] is None


def test_clip_level_factors_are_not_attributed_to_events():
    from traffic_conflict.server.studio_bridge import (
        convert_video_report_to_studio_dashboard,
    )

    report = {"job_id": "clip", "video_duration_s": 4.0,
              "primary_factors": [{"factor": "TTC", "feature": "ttc_capped", "impact": "80% of SHAP risk attribution"}],
              "events": [{"event_id": "clip_1", "track_a": 1, "track_b": 2, "time_s": 1.0, "risk_score": 70}]}
    out = convert_video_report_to_studio_dashboard(report, baseline_dashboard={})
    event = out["events"]["clip"]["events"][0]
    assert event["factors"] == {} and event["primary_factor"] == ""
    assert event["attribution_source"] == "not_reported"


def test_server_never_downloads_missing_official_weights(tmp_path, monkeypatch):
    import threading

    import ultralytics

    from traffic_conflict.server import api_server

    loaded = []
    monkeypatch.setattr(ultralytics, "YOLO", loaded.append)
    monkeypatch.setattr(api_server, "_CACHED_YOLO", {})
    monkeypatch.setattr(api_server, "_YOLO_THREAD_LOCAL", threading.local())
    for claim in (True, False):
        with pytest.raises(FileNotFoundError, match="download_weights"):
            api_server._get_yolo(str(tmp_path / "yolo26s.pt"), claim=claim)
    assert loaded == []


def test_server_rejects_non_finite_and_chunked_json_and_emits_strict_json():
    import io

    from traffic_conflict.server import api_server

    def read(headers, body):
        fake = type("H", (), {"headers": headers, "rfile": io.BytesIO(body)})()
        return api_server.TrafficApiHandler._read_json_body(fake)

    assert read({"Content-Length": "10"}, b'{"w": NaN}')[0] is None
    assert "Content-Length" in read({"Transfer-Encoding": "chunked"}, b"")[1]
    assert api_server._finite({"a": [float("nan"), 1.5], "b": float("inf")}) == {"a": [None, 1.5], "b": None}


def test_jobs_left_processing_by_a_restart_are_failed():
    from traffic_conflict.storage.db import fail_interrupted_jobs, get_job, upsert_job

    upsert_job("orphan", {"status": "processing", "progress": 5})
    upsert_job("done", {"status": "completed"})
    assert fail_interrupted_jobs() == 1
    assert get_job("orphan")["status"] == "failed" and get_job("done")["status"] == "completed"


def test_report_cache_uses_one_key_per_report(monkeypatch):
    from traffic_conflict.server import api_server

    monkeypatch.setattr(api_server, "REPORTS", {})
    monkeypatch.setattr(api_server, "db_get_report", lambda _id: {"job_id": _id})
    for alias in ("abc", "abc!", "abc!!", "a.b.c"):
        api_server._get_report(alias)
    assert list(api_server.REPORTS) == ["abc"]


def test_api_server_listen_backlog_and_static_mime_types():
    from traffic_conflict.server import api_server

    assert api_server._ApiServer.request_queue_size >= 64
    assert api_server.TrafficApiHandler.extensions_map[".js"] == "application/javascript"
    assert api_server.TrafficApiHandler.extensions_map[".mjs"] == "application/javascript"
    assert api_server.TrafficApiHandler.extensions_map[".css"] == "text/css"
    assert api_server.TrafficApiHandler.extensions_map[".json"] == "application/json"
