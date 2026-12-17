"""Tests for SQLite persistence, SSRF/CORS/Auth/RateLimit security, hardware probes & model registry."""
from pathlib import Path

import pandas as pd
import pytest

from traffic_conflict.compute.hardware import detect_hardware, resolve_compute_profile
from traffic_conflict.models.registry import (
    activate_model,
    list_registered_models,
    register_model,
)
from traffic_conflict.risk.annotations import (
    audit_trajectory_quality,
    load_conflict_annotations,
)
from traffic_conflict.server.security import (
    SlidingWindowRateLimiter,
    allowed_cors_origin,
    check_bearer_auth,
    default_bind_host,
    safe_error_message,
    validate_stream_url,
)
from traffic_conflict.storage.db import (
    backup_database,
    ensure_initialized,
    get_camera,
    get_intersection,
    get_job,
    get_report,
    save_report,
    upsert_camera,
    upsert_intersection,
    upsert_job,
    verify_integrity,
)


def test_sqlite_persistence_migrations_and_backup(tmp_path):
    db = tmp_path / "test_state.sqlite"
    ensure_initialized(db)
    chk = verify_integrity(db)
    assert chk["ok"] is True

    upsert_job("job_1", {"status": "processing", "progress": 30, "video_filename": "a.mp4"}, db_path=db)
    assert get_job("job_1", db_path=db)["progress"] == 30

    save_report({"job_id": "job_1", "video_filename": "a.mp4", "overall_rating": "HIGH RISK", "accident_probability": 72.0, "total_conflicts": 1}, db_path=db)
    assert get_report("job_1", db_path=db)["overall_rating"] == "HIGH RISK"

    cam = upsert_camera({"id": "cam_1", "name": "North Gate", "source_type": "rtsp", "source_uri": "rtsp://192.168.1.20/s1", "allow_private_network": True}, db_path=db)
    assert cam["allow_private_network"] is True
    assert get_camera("cam_1", db_path=db)["name"] == "North Gate"

    upsert_intersection({"id": "int_1", "name": "Main St & 5th", "stop_lines": [{"name": "NB", "p1": [0, -5], "p2": [4, -5]}]}, db_path=db)
    assert len(get_intersection("int_1", db_path=db)["stop_lines"]) == 1

    bak = backup_database(tmp_path / "bak.sqlite", db_path=db)
    assert verify_integrity(bak)["ok"] is True


def test_ssrf_and_security_controls(monkeypatch):
    # Link-local / cloud metadata always blocked
    ok, _, code = validate_stream_url("http://169.254.169.254/latest/meta-data/")
    assert not ok and code == 403

    # Loopback & unregistered RFC1918 blocked by default
    ok_lo, _, code_lo = validate_stream_url("http://127.0.0.1:8080/video")
    assert not ok_lo and code_lo == 403
    ok_priv, _, code_priv = validate_stream_url("rtsp://192.168.1.50/live")
    assert not ok_priv and code_priv == 403

    # A registered private camera works only once the owner has enabled private cameras on the server
    monkeypatch.setenv("TCA_ALLOW_PRIVATE_CAMERAS", "1")
    ok_reg, _, code_reg = validate_stream_url(
        "rtsp://192.168.1.50/live",
        registered_sources={"rtsp://192.168.1.50/live"},
        allow_registered_private=True,
    )
    assert ok_reg and code_reg == 200

    # Scheme check
    ok_ftp, _, code_ftp = validate_stream_url("ftp://example.com/clip.mp4")
    assert not ok_ftp and code_ftp == 400

    # Bind & CORS defaults
    monkeypatch.delenv("TCA_HOST", raising=False)
    monkeypatch.delenv("TCA_CORS_ORIGINS", raising=False)
    assert default_bind_host() == "127.0.0.1"
    assert allowed_cors_origin("http://localhost:3000") is None      # the Studio is same-origin and needs none
    assert allowed_cors_origin("https://evil.example.com") is None

    # Bearer token
    monkeypatch.setenv("TCA_API_TOKEN", "secret-token-123")
    assert not check_bearer_auth({"Authorization": "Bearer wrong"})[0]
    assert check_bearer_auth({"Authorization": "Bearer secret-token-123"})[0]

    # Rate limiter & safe error masking
    rl = SlidingWindowRateLimiter(max_requests=2, window_s=10.0)
    assert rl.allow("c1") and rl.allow("c1") and not rl.allow("c1")
    assert safe_error_message(RuntimeError("C:\\Users\\secret\\file.py failed")) == "Internal request failure"


def test_hardware_detection_and_model_registry(tmp_path, monkeypatch):
    hw = detect_hardware()
    assert hw["cpu_logical"] >= 1
    assert hw["recommended_profile"] in ("lightweight", "balanced", "high_performance")
    prof = resolve_compute_profile("lightweight")
    assert prof["imgsz"] == 640

    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "reg.sqlite"))
    from traffic_conflict.models import registry as reg_mod
    monkeypatch.setattr(reg_mod, "ROOT", Path(__file__).resolve().parents[1])
    gbm = Path(__file__).resolve().parents[1] / "models/risk/gbm.joblib"
    if not gbm.is_file():
        pytest.skip("needs models/risk/gbm.joblib; registration was not exercised")
    else:
        entry = register_model(gbm, model_type="risk", version="v_test", activate=True, run_smoke=True)
        assert entry["is_active"] is True
        assert entry["metrics"]["smoke_test"]["danger_score"] > entry["metrics"]["smoke_test"]["safe_score"]
        assert len(list_registered_models("risk")) >= 1
        act = activate_model(entry["model_id"])
        assert act["is_active"] is True


def test_annotation_schema_and_quality_audit(tmp_path):
    good_df = pd.DataFrame([
        {"scene_id": "s1", "frame": 0, "t": 0.0, "track_id": 1, "cls": "car", "speed": 10.0, "accel": 0.0},
        {"scene_id": "s1", "frame": 1, "t": 0.1, "track_id": 1, "cls": "car", "speed": 10.2, "accel": 2.0},
    ])
    assert audit_trajectory_quality(good_df)["valid"] is True

    bad_df = pd.DataFrame([
        {"scene_id": "s1", "frame": 0, "t": 1.0, "track_id": 1, "cls": "car", "speed": 99.0, "accel": 0.0},
        {"scene_id": "s1", "frame": 0, "t": 0.5, "track_id": 1, "cls": "car", "speed": 10.0, "accel": -25.0},
    ])
    rep = audit_trajectory_quality(bad_df)
    assert rep["valid"] is False and rep["duplicate_rows"] == 1 and rep["impossible_speed_rows"] == 1

    ann_csv = tmp_path / "ann.csv"
    ann_csv.write_text("track_id_a,track_id_b,conflict_type,t_crit,severity\n1,2,vru_crossing,4.5,high\n", encoding="utf-8")
    loaded = load_conflict_annotations(ann_csv)
    assert loaded.iloc[0]["conflict_type"] == "vru_crossing"


def test_concurrent_job_upserts_do_not_collide(tmp_path):
    import threading

    from traffic_conflict.storage.db import get_job, upsert_job

    db = tmp_path / "jobs.sqlite"
    upsert_job("seed", {"status": "queued"}, db_path=db)
    errors = []

    def write(barrier, job_id):
        barrier.wait()
        try:
            upsert_job(job_id, {"status": "processing", "progress": 5}, db_path=db)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    for n in range(30):
        barrier = threading.Barrier(4)
        threads = [threading.Thread(target=write, args=(barrier, f"job_{n}")) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert errors == []
    assert get_job("job_29", db_path=db)["progress"] == 5


def test_partial_intersection_update_keeps_other_fields(tmp_path):
    from traffic_conflict.storage.db import upsert_intersection

    db = tmp_path / "sites.sqlite"
    line = {"name": "NB", "p1": [0, -5], "p2": [4, -5]}
    upsert_intersection({"id": "s1", "name": "Site", "stop_lines": [line], "settings": {"limit": 40}}, db_path=db)
    site = upsert_intersection({"id": "s1", "name": "Renamed"}, db_path=db)
    assert site["name"] == "Renamed"
    assert site["stop_lines"] == [line] and site["settings"] == {"limit": 40}
    assert upsert_intersection({"id": "s1", "stop_lines": []}, db_path=db)["stop_lines"] == []


def test_reregistering_a_model_keeps_it_active(tmp_path, monkeypatch):
    from traffic_conflict.models import registry

    monkeypatch.setattr(registry, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "MODELS_ROOT", tmp_path / "models")
    model = tmp_path / "models/risk/fixture.joblib"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"fixture")
    db = tmp_path / "reg.sqlite"
    first = registry.register_model(model, activate=True, run_smoke=False, db_path=db)
    again = registry.register_model(model, run_smoke=False, db_path=db)
    assert first["is_active"] and again["is_active"]
    assert [m["is_active"] for m in registry.list_registered_models("risk", db_path=db)].count(True) == 1
