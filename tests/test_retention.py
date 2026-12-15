"""SEC-5: nothing is deleted unless asked or a retention policy is switched on."""

import json
import sqlite3
from contextlib import closing

import pytest

from traffic_conflict.storage import db, retention

VIDEO = "video_1790000000_aaaaaa_clip.mp4"


def _analysis(root, dbp, job_id, video=VIDEO, status="completed", updated="2026-01-01T00:00:00+00:00"):
    uploads = root / "data" / "raw" / "videos"
    uploads.mkdir(parents=True, exist_ok=True)
    (uploads / video).write_bytes(b"v")
    out = root / "outputs" / job_id
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps({"job_id": job_id, "video_filename": video}), encoding="utf-8")
    db.upsert_job(job_id, {"status": status, "video_filename": video}, db_path=dbp)
    db.save_report({"job_id": job_id, "video_filename": video}, db_path=dbp)
    db.record_historical_metric({"record_id": job_id, "source_id": job_id}, db_path=dbp)
    with closing(sqlite3.connect(dbp)) as con, con:
        for table, column in (("jobs", "updated_at"), ("reports", "updated_at"), ("historical_metrics", "recorded_at")):
            con.execute(f"UPDATE {table} SET {column}=?", (updated,))


def _rows(dbp, job_id):
    with closing(sqlite3.connect(dbp)) as con:
        return [con.execute(f"SELECT COUNT(*) FROM {t} WHERE {c}=?", (job_id,)).fetchone()[0]
                for t, c in (("jobs", "job_id"), ("reports", "job_id"), ("historical_metrics", "source_id"))]


@pytest.fixture
def site(tmp_path):
    return tmp_path, tmp_path / "t.db"


def test_delete_removes_one_analysis_and_nothing_else(site):
    root, dbp = site
    _analysis(root, dbp, "job_a")
    _analysis(root, dbp, "job_b", video="video_1790000001_bbbbbb_other.mp4")
    done = retention.delete_analysis(root, "job_a", db_path=dbp)
    assert done["video_deleted"] is True
    assert not (root / "outputs" / "job_a").exists() and not (root / "data/raw/videos" / VIDEO).exists()
    assert _rows(dbp, "job_a") == [0, 0, 0]
    assert _rows(dbp, "job_b") == [1, 1, 1] and (root / "outputs" / "job_b").is_dir()


def test_a_video_another_analysis_uses_is_kept(site):
    root, dbp = site
    _analysis(root, dbp, "job_a")
    _analysis(root, dbp, "job_b")
    assert retention.delete_analysis(root, "job_a", db_path=dbp)["video_deleted"] is False
    assert (root / "data/raw/videos" / VIDEO).is_file()


def test_a_video_the_application_did_not_store_is_kept(site):
    root, dbp = site
    _analysis(root, dbp, "job_a", video="my_own_recording.mp4")
    assert retention.delete_analysis(root, "job_a", db_path=dbp)["video_deleted"] is False
    assert (root / "data/raw/videos/my_own_recording.mp4").is_file()


@pytest.mark.parametrize("job_id", ["..", "../data", "", "job_a/../..", "never_existed"])
def test_delete_refuses_anything_that_is_not_an_analysis(site, job_id):
    root, dbp = site
    _analysis(root, dbp, "job_a")
    assert retention.delete_analysis(root, job_id, db_path=dbp) is None
    assert (root / "outputs" / "job_a").is_dir() and (root / "data/raw/videos" / VIDEO).is_file()


def test_delete_refuses_a_running_analysis(site):
    root, dbp = site
    _analysis(root, dbp, "job_a", status="processing")
    with pytest.raises(retention.StillRunning):
        retention.delete_analysis(root, "job_a", db_path=dbp)
    assert (root / "outputs" / "job_a").is_dir()


@pytest.mark.parametrize("value", [None, "", "0", "-3", "soon"])
def test_without_a_policy_the_sweep_deletes_nothing(site, monkeypatch, value):
    root, dbp = site
    _analysis(root, dbp, "job_old", updated="2000-01-01T00:00:00+00:00")
    for name in ("TCA_RETENTION_DAYS", "TCA_HISTORY_RETENTION_DAYS"):
        monkeypatch.delenv(name, raising=False) if value is None else monkeypatch.setenv(name, value)
    assert retention.apply_policy(root, db_path=dbp) == {"analyses": 0, "history_rows": 0}
    assert _rows(dbp, "job_old") == [1, 1, 1]


def test_an_enabled_policy_deletes_only_what_is_older(site, monkeypatch):
    root, dbp = site
    _analysis(root, dbp, "job_new", video="video_1790000001_bbbbbb_new.mp4", updated=db._utc_now())
    _analysis(root, dbp, "job_old", updated="2000-01-01T00:00:00+00:00")
    with closing(sqlite3.connect(dbp)) as con, con:          # _analysis stamps every row, so restore the new one
        for table, column, key in (("jobs", "updated_at", "job_id"), ("reports", "updated_at", "job_id")):
            con.execute(f"UPDATE {table} SET {column}=? WHERE {key}='job_new'", (db._utc_now(),))
    monkeypatch.setenv("TCA_RETENTION_DAYS", "30")
    monkeypatch.delenv("TCA_HISTORY_RETENTION_DAYS", raising=False)
    assert retention.apply_policy(root, db_path=dbp)["analyses"] == 1
    assert _rows(dbp, "job_old")[:2] == [0, 0] and _rows(dbp, "job_new")[:2] == [1, 1]


def test_the_id_check_alone_stops_a_path_that_would_otherwise_look_like_an_analysis(site, monkeypatch):
    """A report.json one level up makes '..' look like a saved analysis; only the id pattern refuses it."""
    root, dbp = site
    (root / "outputs").mkdir()
    (root / "report.json").write_text("{}", encoding="utf-8")
    assert retention.delete_analysis(root, "..", db_path=dbp) is None
    assert (root / "report.json").is_file()
    # with the pattern loosened, the same call would go on to delete: proves the test sees the guard
    monkeypatch.setattr(retention, "_JOB_ID", __import__("re").compile(".*"))
    try:
        retention.delete_analysis(root, "..", db_path=dbp)
    except Exception:  # noqa: BLE001, S110
        pass
    assert not (root / "report.json").is_file()
