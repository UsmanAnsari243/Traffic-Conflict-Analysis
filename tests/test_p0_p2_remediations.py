"""Comprehensive P0–P2 Remediation Regression Test Suite.

Verifies all P0, P1, and P2 fixes across CLI validation, Model Registry confinement & persistence,
YOLO thread-local concurrency, Camera settings persistence & live ego conflict enrichment,
API Bearer auth / body limit / streaming hash / SSRF metadata blocking, and scientific CV/SSM fixes.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import socketserver
import threading
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pandas as pd
import pytest

import scripts.run_video as run_video_cli
from traffic_conflict.counterfactual.interventions import slow_down
from traffic_conflict.metrics.ttc import psd_2d, psd_emergency_2d
from traffic_conflict.models.registry import (
    MODELS_ROOT,
    activate_model,
    list_registered_models,
    register_model,
    sync_local_models,
    validate_model_artifact_path,
)
from traffic_conflict.pipeline.camera_manager import CameraSession
from traffic_conflict.risk.evt import (
    COMFORTABLE_DECEL_MPS2,
    EMERGENCY_DECEL_MPS2,
    enrich_safety_indicators,
    evt_safety_summary,
)
from traffic_conflict.server import api_server
from traffic_conflict.server.routes_platform import handle_v1_post
from traffic_conflict.server.security import validate_stream_url
from traffic_conflict.storage.db import get_camera, save_report, transaction, upsert_camera
from traffic_conflict.tracking.tracker import _densify_strided_tracks, deduplicate_overlapping_tracks
from traffic_conflict.trajectory.calibration import (
    calibrate_camera_from_tracks,
    evaluate_calibration_quality,
    fit_homography,
)
from traffic_conflict.trajectory.motion import EGO_TRACK_ID
from traffic_conflict.trajectory.uncertainty import VEHICLE_LENGTH_PRIOR_M, apparent_size_depth_and_sigma


# ==============================================================================
# 1. CLI (scripts/run_video.py)
# ==============================================================================

def test_cli_missing_video_returns_exit_code_2(capsys, tmp_path):
    missing = tmp_path / "does_not_exist_12345.mp4"
    with pytest.raises(SystemExit) as exc_info:
        run_video_cli.main(["--video", str(missing)])
    assert exc_info.value.code == 2
    err_out = capsys.readouterr().err
    assert "Error: Video file not found" in err_out


def test_cli_malformed_calib_and_singular_homography_return_exit_code_2(capsys, tmp_path):
    # Create a small valid video so video validation passes
    vid = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(3):
        vw.write(np.full((240, 320, 3), 80, dtype=np.uint8))
    vw.release()

    # 1. Malformed JSON
    bad_json = tmp_path / "bad_calib.json"
    bad_json.write_text("{not_valid_json: [1, 2", encoding="utf-8")
    with pytest.raises(SystemExit) as exc_bad:
        run_video_cli.main(["--video", str(vid), "--calib", str(bad_json)])
    assert exc_bad.value.code == 2
    assert "Malformed JSON" in capsys.readouterr().err

    # 2. Singular homography matrix (det == 0)
    singular_json = tmp_path / "singular_calib.json"
    singular_json.write_text(json.dumps({"H": [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]}), encoding="utf-8")
    with pytest.raises(SystemExit) as exc_sing:
        run_video_cli.main(["--video", str(vid), "--calib", str(singular_json)])
    assert exc_sing.value.code == 2
    assert "non-singular 3x3 matrix" in capsys.readouterr().err


def test_cli_uncalibrated_run_with_spaces_and_unicode_executes_np_allclose_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    vid = tmp_path / "test clip — 路口 01.mp4"
    w, h = 320, 240
    # Use imwrite + VideoWriter or mock validate_video_path if OpenCV on Windows has narrow-char issues,
    # or test direct VideoWriter first:
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    for _ in range(5):
        vw.write(np.full((h, w, 3), 90, dtype=np.uint8))
    vw.release()
    if not vid.exists() or vid.stat().st_size == 0:
        # Fallback copy from ASCII temp file so Windows OpenCV mp4v writer creates a real file with Unicode name
        ascii_vid = tmp_path / "ascii.mp4"
        vw2 = cv2.VideoWriter(str(ascii_vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
        for _ in range(5):
            vw2.write(np.full((h, w, 3), 90, dtype=np.uint8))
        vw2.release()
        ascii_vid.replace(vid)

    fake_tracks = pd.DataFrame([
        {
            "scene_id": vid.stem, "frame": f, "track_id": 1, "cls": "car", "conf": 0.92,
            "x1": 100.0 + f * 4.0, "y1": 140.0, "x2": 150.0 + f * 4.0, "y2": 190.0,
        }
        for f in range(8)
    ])

    with (
        patch.object(run_video_cli, "track_video", return_value=(fake_tracks, 42.0)) as mock_trk,
        patch.object(run_video_cli, "render_video") as mock_rnd,
        patch.object(
            run_video_cli,
            "analyse",
            return_value=(pd.DataFrame(), pd.DataFrame()),
        ),
    ):
        rc = run_video_cli.main(["--video", str(vid)])
    assert rc == 0
    mock_trk.assert_called_once()
    mock_rnd.assert_called_once()
    assert (tmp_path / "outputs" / vid.stem / "traffic_analytics.json").is_file()


# ==============================================================================
# 2. Model Registry Security & Persistence (models/registry.py, routes_platform.py)
# ==============================================================================

def test_model_registry_rejects_traversal_outside_paths_urls_and_invalid_extensions(tmp_path):
    db_file = tmp_path / "reg_sec.sqlite"
    outside_joblib = tmp_path / "outside.joblib"
    outside_joblib.write_bytes(b"fake")

    bad_inputs = [
        ("../outside.joblib", "risk"),
        ("models/risk/../../outside.joblib", "risk"),
        (str(outside_joblib), "risk"),
        ("C:/Windows/System32/cmd.exe", "risk"),
        ("http://evil.example.com/model.joblib", "risk"),
        ("https://evil.example.com/model.pt", "detector"),
        ("models/risk/bad_ext.pkl", "risk"),
        ("models/risk/bad_ext.txt", "risk"),
        ("models/detector/bad_ext.joblib", "detector"),
    ]
    for bad_path, mtype in bad_inputs:
        with pytest.raises(ValueError):
            validate_model_artifact_path(bad_path, model_type=mtype)
        with pytest.raises(ValueError):
            register_model(bad_path, model_type=mtype, db_path=db_file)
        body, status = handle_v1_post("/api/v1/models/register", {"path": bad_path, "model_type": mtype})
        assert status == 400
        assert "error" in body


def test_model_registry_failed_smoke_test_preserves_active_model_and_sync_preserves_metrics(tmp_path, monkeypatch):
    import joblib
    from sklearn.dummy import DummyClassifier

    db_file = tmp_path / "reg_persist.sqlite"
    models_root = (tmp_path / "models").resolve()          # never write into the repository's models/
    monkeypatch.setattr("traffic_conflict.models.registry.ROOT", tmp_path.resolve())
    monkeypatch.setattr("traffic_conflict.models.registry.MODELS_ROOT", models_root)
    risk_dir = models_root / "risk"
    risk_dir.mkdir(parents=True, exist_ok=True)

    # Model artifacts are intentionally gitignored. Create a small valid fixture on clean CI clones.
    gbm_path = risk_dir / "gbm.joblib"
    created_fixture = not gbm_path.is_file()
    if created_fixture:
        fixture = DummyClassifier(strategy="prior").fit([[0], [1]], [0, 1])
        joblib.dump(fixture, gbm_path)

    # Create a temporary corrupt .joblib inside models/risk/ and verify smoke test failure
    corrupt_path = risk_dir / f"_tmp_corrupt_{uuid.uuid4().hex[:8]}.joblib"
    valid_alt_path = risk_dir / f"_tmp_alt_{uuid.uuid4().hex[:8]}.joblib"
    try:
        # Register a valid active model first (with run_smoke=False and custom metrics)
        reg_active = register_model(
            gbm_path,
            model_type="risk",
            version="v_custom_active",
            metrics={"pr_auc": 0.942, "custom_tag": "keep_me"},
            activate=True,
            run_smoke=False,
            db_path=db_file,
        )
        assert reg_active["is_active"] is True

        corrupt_path.write_bytes(b"not a valid joblib archive")
        with pytest.raises(ValueError, match="smoke test failed"):
            register_model(corrupt_path, model_type="risk", activate=True, run_smoke=True, db_path=db_file,
                           expected_sha256=hashlib.sha256(corrupt_path.read_bytes()).hexdigest())

        # Verify active model was NOT deactivated by the failed registration
        models_after_fail = list_registered_models("risk", db_path=db_file)
        active_ids = [m["model_id"] for m in models_after_fail if m["is_active"]]
        assert active_ids == [reg_active["model_id"]]

        # Register a second model with custom metrics and activate it, then call sync_local_models()
        valid_alt_path.write_bytes(gbm_path.read_bytes() + b"\n")
        alt_reg = register_model(
            valid_alt_path,
            model_type="risk",
            version="v_user_selected",
            metrics={"f1": 0.91, "user_metric": 123},
            activate=True,
            run_smoke=False,
            db_path=db_file,
        )
        corrupt_path.unlink(missing_ok=True)

        sync_local_models(db_path=db_file)
        synced_models = {m["model_id"]: m for m in list_registered_models("risk", db_path=db_file)}
        assert synced_models[alt_reg["model_id"]]["is_active"] is True
        assert synced_models[alt_reg["model_id"]]["metrics"]["user_metric"] == 123
        assert synced_models[reg_active["model_id"]]["is_active"] is False
        assert synced_models[reg_active["model_id"]]["metrics"]["custom_tag"] == "keep_me"
    finally:
        corrupt_path.unlink(missing_ok=True)
        valid_alt_path.unlink(missing_ok=True)
        if created_fixture:
            gbm_path.unlink(missing_ok=True)


# ==============================================================================
# 3. YOLO Thread-Local Concurrency (server/api_server.py)
# ==============================================================================

def test_yolo_thread_local_concurrency_returns_isolated_instances(tmp_path):
    stub = tmp_path / "yolo26n.pt"
    stub.write_bytes(b"stub")          # YOLO is mocked; the file only has to exist
    weights_key = str(stub.resolve())
    barrier = threading.Barrier(2)
    results: list[object] = []
    lock = threading.Lock()

    with (
        patch.dict(api_server._CACHED_YOLO, {}, clear=True),
        patch.object(api_server, "_YOLO_IN_USE", set()),
        patch("ultralytics.YOLO", side_effect=lambda w: MagicMock(name=f"yolo_{uuid.uuid4().hex[:4]}")),
        patch.object(api_server, "verify_weights"),          # the stub is not a registered checkpoint
    ):
        # Clear thread-local on main thread
        if hasattr(api_server._YOLO_THREAD_LOCAL, "models"):
            delattr(api_server._YOLO_THREAD_LOCAL, "models")

        def worker():
            if hasattr(api_server._YOLO_THREAD_LOCAL, "models"):
                delattr(api_server._YOLO_THREAD_LOCAL, "models")
            barrier.wait(timeout=5.0)
            inst = api_server._get_yolo(weights_key)
            # Calling again in the same thread returns the same thread-local instance
            assert api_server._get_yolo(weights_key) is inst
            with lock:
                results.append(inst)

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

    assert len(results) == 2
    assert results[0] is not results[1]


# ==============================================================================
# 4. Camera Settings Persistence & Live Cadence (storage/db.py, pipeline/camera_manager.py)
# ==============================================================================

def test_camera_settings_preserved_across_session_state_transitions(tmp_path, monkeypatch):
    db_file = tmp_path / "cam_settings.sqlite"
    monkeypatch.setenv("TCA_DB_PATH", str(db_file))

    custom_H = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    upsert_camera(
        {
            "id": "cam_persist_1",
            "name": "Intersection North CCTV",
            "source_type": "rtsp",
            "source_uri": "rtsp://192.168.1.55:554/live",
            "intersection_id": "int_01",
            "allow_private_network": True,
            "calibration": {"H": custom_H},
            "geometry": {"approaches": [1]},
            "priority": 9,
            "profile": "accurate",
        }
    )

    sess = CameraSession(
        "cam_persist_1",
        source="rtsp://192.168.1.55:554/live",
        name="Intersection North CCTV",
        source_type="rtsp",
        intersection_id="int_01",
        mode="accurate",
    )
    sess._set_state("running")
    sess._set_state("stopped")

    cam = get_camera("cam_persist_1")
    assert cam is not None
    assert cam["status"] == "stopped"
    assert cam["allow_private_network"] is True
    assert cam["calibration"] == {"H": custom_H}
    assert cam["geometry"] == {"approaches": [1]}
    assert cam["priority"] == 9


def test_camera_session_enriches_ego_vehicle_conflicts_with_prediction(tmp_path, monkeypatch):
    db_file = tmp_path / "cam_ego.sqlite"
    monkeypatch.setenv("TCA_DB_PATH", str(db_file))

    class FakeEgoDetector:
        def __init__(self, **kwargs):
            self.current_fps = 25.0
            self.ego_speed_kmh = 36.0  # 10 m/s
            self.camera_mode = "moving"
            self.latest_tracks = [
                {"id": 5, "cls": "car", "x": 0.5, "y": 14.0, "vx": 0.0, "vy": -5.0, "speed": 5.0}
            ]

        def process_frame(self, frame, timestamp=0.0):
            return frame, [
                {
                    "id_a": EGO_TRACK_ID,
                    "id_b": 5,
                    "risk": 78.0,
                    "confidence": 0.9,
                    "level": "high",
                    "ttc": 0.9,
                    "distance": 14.0,
                    "closing_speed": 15.0,
                    "delta_v_kmh": 42.0,
                    "vru_involved": False,
                }
            ]

    sess = CameraSession(
        "cam_ego_test",
        source="0",
        detector_factory=lambda **kw: FakeEgoDetector(**kw),
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    sess._enqueue_latest(0, 0.0, frame, media_ts=0.04)
    sess._stop_event.set()
    sess._process_frames()          # _process_loop would also close the warnings on exit

    snap = sess.snapshot()
    assert len(snap["active_warnings"]) == 1
    w0 = snap["active_warnings"][0]
    assert w0["cls_a"] == "ego_vehicle"
    assert w0["cls_b"] == "car"
    assert w0["evidence"]["prediction"] is not None
    assert "min_predicted_dist_m" in w0["evidence"]["prediction"]


# ==============================================================================
# 5. API Security, Auth, Body Limit, Streaming Dedupe & SSRF
# ==============================================================================

def test_api_bearer_auth_on_legacy_get_endpoints_and_public_health(monkeypatch):
    monkeypatch.setenv("TCA_API_TOKEN", "super_secret_test_token_123")

    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), api_server.TrafficApiHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        def _req(method: str, path: str, headers: dict[str, str] | None = None, body: bytes | None = None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            data = resp.read()
            status = resp.status
            conn.close()
            return status, data

        # Unauthenticated requests to protected legacy GET endpoints must return 401
        for protected_path in (
            "/api/jobs",
            "/api/videos",
            "/api/report?job_id=real_scooter_nearmiss",
            "/outputs/real_scooter_nearmiss/report.json",
        ):
            st, _ = _req("GET", protected_path)
            assert st == 401, f"Expected 401 for unauthenticated {protected_path}, got {st}"

        # Public endpoints (/health and /) remain 200 without auth
        st_health, _ = _req("GET", "/health")
        assert st_health == 200
        st_root, _ = _req("GET", "/")
        assert st_root == 200

        # With valid Bearer token, /api/jobs succeeds with 200
        auth_hdr = {"Authorization": "Bearer super_secret_test_token_123"}
        st_authed, _ = _req("GET", "/api/jobs", headers=auth_hdr)
        assert st_authed == 200
    finally:
        server.shutdown()
        server.server_close()


def test_sha256_file_streams_accurately_and_validate_stream_url_blocks_cloud_metadata(tmp_path):
    payload = b"traffic_conflict_stream_hash_verification_" * 60000  # ~2.5 MB across multiple chunks
    f = tmp_path / "sample.bin"
    f.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert api_server._sha256_file(f, chunk_size=65536) == expected

    # Cloud metadata IP 169.254.169.254 must be blocked even when allow_private=True
    ok, err, code = validate_stream_url(
        "http://169.254.169.254/latest/meta-data/",
        registered_sources={"http://169.254.169.254/latest/meta-data/"},
        allow_registered_private=True,
        allow_private=True,
    )
    assert ok is False
    assert code == 403
    assert err is not None and ("metadata" in err.lower() or "link-local" in err.lower())


# ==============================================================================
# 6. P1 Scientific & CV Fixes
# ==============================================================================

def test_calibrate_camera_from_tracks_allows_elevated_cctv_and_quality_reports_mount():
    w, h = 1280, 720
    vp_x, vp_y = 640.0, 120.0
    # Elevated CCTV camera at h_cam = 6.5 m: h_px = H_cls * (v2 - vp_y) / h_cam
    true_h_cam = 6.5
    rows = []
    for i, v2 in enumerate(np.linspace(260.0, 560.0, 10)):
        bh = 1.48 * (v2 - vp_y) / true_h_cam
        bw = bh * 1.25
        u = 450.0 + i * 15.0
        rows.append({
            "track_id": (i % 3) + 1,
            "frame": i,
            "cls": "car",
            "x1": u - 0.5 * bw,
            "x2": u + 0.5 * bw,
            "y1": v2 - bh,
            "y2": v2,
        })
    _, h_cam_est, _ = calibrate_camera_from_tracks(pd.DataFrame(rows), vp_x, vp_y, w, h)
    assert h_cam_est > 2.5
    assert h_cam_est <= 12.0
    assert abs(h_cam_est - true_h_cam) < 1.0

    H = fit_homography([[200, 650], [1080, 650], [820, 200], [460, 200]], [[0, 0], [25, 0], [25, 40], [0, 40]])
    qual = evaluate_calibration_quality(H, cam_height_m=h_cam_est, img_w=w, img_h=h)
    assert qual["camera_mount_type"] == "elevated_cctv_or_roadside"
    assert isinstance(qual["calibration_limitations"], list) and len(qual["calibration_limitations"]) >= 1


def test_apparent_size_depth_orientation_aware_blends_vehicle_length_for_wide_aspect():
    focal_px = 1000.0
    box_w = 150.0
    # Frontal aspect ratio (ar = 150 / 130 = 1.15 <= 1.25) -> uses car width (1.80 m)
    y_front, _ = apparent_size_depth_and_sigma(box_w, focal_px, cls_name="car", box_h_px=130.0)
    # Side-profile aspect ratio (ar = 150 / 60 = 2.50 >= 2.1) -> uses car length (VEHICLE_LENGTH_PRIOR_M['car'] = 4.5 m)
    y_side, _ = apparent_size_depth_and_sigma(box_w, focal_px, cls_name="car", box_h_px=60.0)

    assert VEHICLE_LENGTH_PRIOR_M["car"] == 4.5
    assert float(y_front) == pytest.approx(focal_px * 1.80 / box_w, rel=1e-3)
    assert float(y_side) == pytest.approx(focal_px * VEHICLE_LENGTH_PRIOR_M["car"] / box_w, rel=1e-3)
    assert float(y_side) > float(y_front) * 2.0


def test_decel_constants_and_psd_emergency_2d():
    assert COMFORTABLE_DECEL_MPS2 == 3.4
    assert EMERGENCY_DECEL_MPS2 == 6.0

    psd_comf = float(psd_2d(15.0, 12.0, radius=2.5))
    psd_emerg = float(psd_emergency_2d(15.0, 12.0, radius=2.5))
    # Emergency braking (6.0 m/s^2) requires shorter stopping distance -> higher PSD ratio than comfortable (3.4 m/s^2)
    assert psd_emerg > psd_comf
    assert psd_emerg / psd_comf == pytest.approx(EMERGENCY_DECEL_MPS2 / COMFORTABLE_DECEL_MPS2, rel=1e-2)


def test_evt_safety_summary_all_carriageway_separated_returns_no_eligible_pairs():
    pairs = pd.DataFrame([
        {
            "t": float(i),
            "track_id_a": 1,
            "track_id_b": 2,
            "distance": 4.0,
            "closing_speed": 20.0,
            "ttc": 0.3,
            "ttc_2d": 0.3,
            "drac": 18.0,
            "mttc": 0.3,
            "vx_a": 10.0, "vy_a": 0.0, "vx_b": -10.0, "vy_b": 0.0,
            "cls_a": "car", "cls_b": "car",
            "carriageway_separated": True,
        }
        for i in range(12)
    ])
    summary = evt_safety_summary(pairs)
    assert summary["evt_method"] == "no_eligible_pairs"
    assert summary["declustered_exceedances"] == 0
    assert summary["gpd_samples"] == 0


def test_multi_scene_deduplicate_tracks_and_densify_preserves_display_and_raw_ids():
    rows = []
    # Scene A: track 1 (8 frames, low conf) overlaps track 2 (4 frames, high conf) -> track 2 dropped in scene_a
    for f in range(8):
        rows.append({"scene_id": "scene_a", "frame": f, "track_id": 1, "cls": "car", "conf": 0.70,
                     "x1": 100.0, "y1": 100.0, "x2": 200.0, "y2": 180.0})
    for f in range(4):
        rows.append({"scene_id": "scene_a", "frame": f, "track_id": 2, "cls": "car", "conf": 0.90,
                     "x1": 101.0, "y1": 101.0, "x2": 201.0, "y2": 181.0})
    # Scene B: track 1 and track 2 are completely separate non-overlapping vehicles -> both must survive in scene_b
    for f in range(5):
        rows.append({"scene_id": "scene_b", "frame": f, "track_id": 1, "cls": "car", "conf": 0.80,
                     "x1": 20.0, "y1": 100.0, "x2": 90.0, "y2": 170.0})
        rows.append({"scene_id": "scene_b", "frame": f, "track_id": 2, "cls": "car", "conf": 0.85,
                     "x1": 300.0, "y1": 100.0, "x2": 380.0, "y2": 170.0})

    dedup = deduplicate_overlapping_tracks(pd.DataFrame(rows))
    scene_a_ids = set(dedup.loc[dedup["scene_id"] == "scene_a", "track_id"])
    scene_b_ids = set(dedup.loc[dedup["scene_id"] == "scene_b", "track_id"])
    assert scene_a_ids == {1}
    assert scene_b_ids == {1, 2}

    # Verify _densify_strided_tracks preserves non-NaN display_id and raw_track_id on interpolated frames
    sparse = pd.DataFrame([
        {"scene_id": "s", "frame": 0, "track_id": 1, "raw_track_id": 42, "display_id": 1,
         "cls": "car", "conf": 0.9, "x1": 100.0, "y1": 200.0, "x2": 160.0, "y2": 260.0},
        {"scene_id": "s", "frame": 3, "track_id": 1, "raw_track_id": 42, "display_id": 1,
         "cls": "car", "conf": 0.9, "x1": 130.0, "y1": 200.0, "x2": 190.0, "y2": 260.0},
    ])
    dense = _densify_strided_tracks(sparse, stride=3, total_frames=5)
    assert list(dense["frame"]) == [0, 1, 2, 3, 4]
    assert dense["display_id"].isna().sum() == 0
    assert dense["raw_track_id"].isna().sum() == 0
    assert (dense["raw_track_id"] == 42).all()
    assert (dense["display_id"] == 1).all()


def test_slow_down_smooth_velocity_ramp_and_save_report_valid_json_provenance(tmp_path):
    t = np.linspace(0.0, 5.0, 51)
    v0 = 15.0
    traj = pd.DataFrame({
        "scene_id": "s",
        "frame": np.arange(len(t)),
        "t": t,
        "track_id": 1,
        "cls": "car",
        "x": v0 * t,
        "y": np.zeros_like(t),
        "vx": np.full_like(t, v0),
        "vy": np.zeros_like(t),
        "speed": np.full_like(t, v0),
        "accel": np.zeros_like(t),
        "heading": np.zeros_like(t),
    })
    mod = slow_down(traj, track_id=1, t0=2.0, factor=0.8, ramp_s=1.0, max_decel_mps2=6.0)
    # Before ramp start (t <= 1.0), speed is unchanged (15.0 m/s); at t >= 2.0, speed reaches 0.8 * 15.0 = 12.0 m/s
    spd_before = float(mod.loc[np.isclose(mod["t"], 0.8), "speed"].iloc[0])
    spd_mid_ramp = float(mod.loc[np.isclose(mod["t"], 1.5), "speed"].iloc[0])
    spd_at_t0 = float(mod.loc[np.isclose(mod["t"], 2.0), "speed"].iloc[0])
    assert spd_before == pytest.approx(15.0, abs=1e-2)
    assert 12.1 < spd_mid_ramp < 14.9
    assert spd_at_t0 == pytest.approx(12.0, abs=1e-2)
    assert float(mod["accel"].min()) >= -6.0 - 1e-6

    # Verify save_report stores dict data_provenance as valid JSON (never Python dict repr with single quotes)
    db_file = tmp_path / "rep_prov.sqlite"
    prov_dict = {"source": "real_world_video_eval", "camera": "cctv_01", "verified": True}
    save_report(
        {
            "job_id": "job_prov_json",
            "video_filename": "clip.mp4",
            "overall_rating": "MODERATE",
            "accident_probability": 32.5,
            "total_conflicts": 1,
            "vehicles_analyzed": 4,
            "video_duration_s": 12.0,
            "data_provenance": prov_dict,
        },
        db_path=db_file,
    )
    with transaction(db_file) as conn:
        row = conn.execute("SELECT data_provenance FROM reports WHERE job_id = ?", ("job_prov_json",)).fetchone()
    assert row is not None
    parsed_prov = json.loads(row["data_provenance"])
    assert parsed_prov == prov_dict
