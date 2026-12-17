"""Persistent SQLite storage and schema migrations for Traffic Conflict AI."""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = ROOT / "data" / "app_state.sqlite"
SCHEMA_VERSION = 3
# statements that take a database from the previous version to this one; SCHEMA_SQL stays at version 1
MIGRATIONS = {
    2: ("CREATE INDEX IF NOT EXISTS idx_hist_source ON historical_metrics(source_id)",
        "CREATE INDEX IF NOT EXISTS idx_reports_video ON reports(video_filename)"),
    3: (
        """
        CREATE TABLE IF NOT EXISTS experiment_runs (
            run_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            model_type TEXT NOT NULL,
            dataset_manifest_sha256 TEXT,
            config_hash TEXT,
            gpu_profile TEXT,
            usage_scope TEXT NOT NULL DEFAULT 'agpl_commercial_clean',
            metrics_json TEXT NOT NULL,
            artifact_path TEXT
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_experiment_runs_created ON experiment_runs(created_at DESC)",
        "CREATE INDEX IF NOT EXISTS idx_experiment_runs_model ON experiment_runs(model_type, created_at DESC)",
    ),
}

_INIT_LOCK = threading.Lock()
_INITIALIZED_PATHS: set[str] = set()


def get_db_path() -> Path:
    """Resolve active SQLite database path cleanly (honoring TCA_DB_PATH override)."""
    env = os.environ.get("TCA_DB_PATH")
    if env:
        return Path(env)
    return DEFAULT_DB_PATH


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) if obj is not None else "{}"


def _json_loads(raw: str | None, default: Any = None) -> Any:
    if not raw:
        return {} if default is None else default
    try:
        return json.loads(raw)
    except ValueError:
        return {} if default is None else default


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS intersections (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    location_desc TEXT DEFAULT '',
    timezone TEXT DEFAULT 'UTC',
    approaches_json TEXT DEFAULT '[]',
    lanes_json TEXT DEFAULT '[]',
    stop_lines_json TEXT DEFAULT '[]',
    crosswalks_json TEXT DEFAULT '[]',
    conflict_zones_json TEXT DEFAULT '[]',
    queue_zones_json TEXT DEFAULT '[]',
    signal_groups_json TEXT DEFAULT '[]',
    movements_json TEXT DEFAULT '[]',
    geometry_json TEXT DEFAULT '{}',
    calibration_json TEXT DEFAULT '{}',
    settings_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cameras (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'file',
    source_uri TEXT NOT NULL,
    intersection_id TEXT DEFAULT '',
    location_desc TEXT DEFAULT '',
    calibration_json TEXT DEFAULT '{}',
    geometry_json TEXT DEFAULT '{}',
    enabled_modules_json TEXT DEFAULT '["detection","tracking","risk","operations"]',
    profile TEXT NOT NULL DEFAULT 'balanced',
    priority INTEGER NOT NULL DEFAULT 5,
    status TEXT NOT NULL DEFAULT 'configured',
    health_json TEXT DEFAULT '{}',
    allow_private_network INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    progress INTEGER NOT NULL DEFAULT 0,
    stage TEXT DEFAULT '',
    step TEXT DEFAULT '',
    elapsed_s REAL DEFAULT 0.0,
    video_filename TEXT DEFAULT '',
    video_path TEXT DEFAULT '',
    mode TEXT DEFAULT 'balanced',
    camera_id TEXT DEFAULT '',
    intersection_id TEXT DEFAULT '',
    report_path TEXT DEFAULT '',
    summary_json TEXT DEFAULT '{}',
    error TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reports (
    job_id TEXT PRIMARY KEY,
    video_filename TEXT DEFAULT '',
    camera_id TEXT DEFAULT '',
    intersection_id TEXT DEFAULT '',
    overall_rating TEXT DEFAULT 'SAFE',
    accident_probability REAL DEFAULT 0.0,
    total_conflicts INTEGER DEFAULT 0,
    vehicles_analyzed INTEGER DEFAULT 0,
    duration_s REAL DEFAULT 0.0,
    data_provenance TEXT DEFAULT 'real_world_video_eval',
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS warning_events (
    warning_id TEXT PRIMARY KEY,
    camera_id TEXT DEFAULT '',
    intersection_id TEXT DEFAULT '',
    job_id TEXT DEFAULT '',
    state TEXT NOT NULL DEFAULT 'developing_risk',
    event_type TEXT DEFAULT 'conflict',
    severity TEXT DEFAULT 'medium',
    risk_score REAL DEFAULT 0.0,
    confidence REAL DEFAULT 0.0,
    uncertainty_m REAL DEFAULT 0.0,
    track_a INTEGER,
    track_b INTEGER,
    cls_a TEXT DEFAULT '',
    cls_b TEXT DEFAULT '',
    movement TEXT DEFAULT '',
    min_ttc REAL,
    distance_m REAL,
    closing_speed_mps REAL,
    delta_v_kmh REAL,
    vru_involved INTEGER NOT NULL DEFAULT 0,
    evidence_json TEXT DEFAULT '{}',
    first_seen_t REAL DEFAULT 0.0,
    last_seen_t REAL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS historical_metrics (
    record_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    source_kind TEXT NOT NULL DEFAULT 'video_audit',
    camera_id TEXT DEFAULT '',
    intersection_id TEXT DEFAULT '',
    recorded_at TEXT NOT NULL,
    duration_s REAL DEFAULT 0.0,
    total_users INTEGER DEFAULT 0,
    vru_count INTEGER DEFAULT 0,
    conflicts_total INTEGER DEFAULT 0,
    conflicts_high INTEGER DEFAULT 0,
    vru_conflicts INTEGER DEFAULT 0,
    max_queue_len INTEGER DEFAULT 0,
    mean_speed_kmh REAL DEFAULT 0.0,
    congestion_index REAL DEFAULT 0.0,
    exposure_rate_per_1k REAL DEFAULT 0.0,
    metrics_json TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS signal_observations (
    obs_id TEXT PRIMARY KEY,
    camera_id TEXT DEFAULT '',
    intersection_id TEXT DEFAULT '',
    signal_group TEXT DEFAULT 'SG1',
    state TEXT NOT NULL DEFAULT 'unknown',
    timestamp_s REAL DEFAULT 0.0,
    duration_s REAL DEFAULT 0.0,
    confidence REAL DEFAULT 0.0,
    source_mode TEXT NOT NULL DEFAULT 'visual_roi_detector',
    anomalies_json TEXT DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_registry (
    model_id TEXT PRIMARY KEY,
    model_type TEXT NOT NULL,
    version TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    backend TEXT DEFAULT '',
    provenance TEXT DEFAULT '',
    metrics_json TEXT DEFAULT '{}',
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS compute_jobs (
    job_id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL,
    target_env TEXT NOT NULL DEFAULT 'local',
    status TEXT NOT NULL DEFAULT 'prepared',
    config_json TEXT DEFAULT '{}',
    artifacts_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_updated ON jobs(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_reports_created ON reports(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_warnings_state ON warning_events(state, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_warnings_cam ON warning_events(camera_id, intersection_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_hist_time ON historical_metrics(recorded_at DESC);
CREATE INDEX IF NOT EXISTS idx_hist_int ON historical_metrics(intersection_id, camera_id, recorded_at DESC);
"""


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    ensure_initialized(path)
    conn = sqlite3.connect(str(path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _schema_version(conn: sqlite3.Connection) -> int:
    """0 for a new database."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'schema_migrations'").fetchone() is None:
        return 0
    return int(conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()[0])


def ensure_initialized(db_path: Path | None = None) -> Path:
    """Create database schema once per database path."""
    path = (db_path or get_db_path()).resolve()
    key = str(path)
    if key in _INITIALIZED_PATHS and path.exists():
        return path
    with _INIT_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=30.0)
        try:
            version = _schema_version(conn)
            if version > SCHEMA_VERSION:
                raise RuntimeError(f"{path.name} was written by a newer version of this application "
                                   f"(schema {version}, this one reads {SCHEMA_VERSION}); it was not changed")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            if 0 < version < SCHEMA_VERSION:       # keep a consistent copy before changing an existing database
                with contextlib.closing(sqlite3.connect(str(path.with_name(f"{path.name}.v{version}.bak")))) as copy:
                    conn.backup(copy)
            conn.executescript(SCHEMA_SQL)
            for target in range(max(version, 1) + 1, SCHEMA_VERSION + 1):
                for statement in MIGRATIONS[target]:
                    conn.execute(statement)
            if version < SCHEMA_VERSION:
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (SCHEMA_VERSION, _utc_now()),
                )
            conn.commit()
        finally:
            conn.close()
        _INITIALIZED_PATHS.add(key)
    return path


@contextmanager
def transaction(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Thread-safe SQLite transaction context manager."""
    conn = _connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def verify_integrity(db_path: Path | None = None) -> dict[str, Any]:
    """Run SQLite PRAGMA integrity_check and return table counts."""
    path = ensure_initialized(db_path)
    with transaction(path) as conn:
        chk = conn.execute("PRAGMA integrity_check").fetchone()[0]
        tables = ("intersections", "cameras", "jobs", "reports", "warning_events", "historical_metrics", "model_registry")
        counts = {t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}
    return {"ok": chk == "ok", "integrity": str(chk), "path": str(path), "counts": counts}


def backup_database(dest_path: Path | str, db_path: Path | None = None) -> Path:
    """Create an online consistent SQLite backup file."""
    src_path = ensure_initialized(db_path)
    dst = Path(dest_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(str(src_path), timeout=30.0)
    dst_conn = sqlite3.connect(str(dst), timeout=30.0)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return dst


# --------------------------------------------------------------------------- Jobs & Reports
def fail_interrupted_jobs(db_path: Path | None = None) -> int:
    """Mark jobs left processing by an earlier server process as failed, so clients stop polling."""
    with transaction(db_path) as conn:
        return conn.execute(
            "UPDATE jobs SET status='failed', error=?, updated_at=? WHERE status IN ('processing', 'queued')",
            ("Interrupted by a server restart; run the analysis again.", _utc_now()),
        ).rowcount


def upsert_job(job_id: str, fields: dict[str, Any], db_path: Path | None = None) -> None:
    now = _utc_now()
    with transaction(db_path) as conn:
        # insert first: a read-then-insert lets two threads both see a missing row
        inserted = conn.execute(
                """
                INSERT OR IGNORE INTO jobs (job_id, status, progress, stage, step, elapsed_s,
                    video_filename, video_path, mode, camera_id, intersection_id,
                    report_path, summary_json, error, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    str(fields.get("status", "queued")),
                    int(fields.get("progress", 0)),
                    str(fields.get("stage", "")),
                    str(fields.get("step", "")),
                    float(fields.get("elapsed_s", 0.0)),
                    str(fields.get("video_filename", "")),
                    str(fields.get("video_path", "")),
                    str(fields.get("mode", "balanced")),
                    str(fields.get("camera_id", "")),
                    str(fields.get("intersection_id", "")),
                    str(fields.get("report_path", "")),
                    _json_dumps(fields.get("summary") or {}),
                    str(fields.get("error", "")),
                    now,
                    now,
                ),
        ).rowcount
        if not inserted:
            merged = dict(conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone())
            conn.execute(
                """
                UPDATE jobs SET status=?, progress=?, stage=?, step=?, elapsed_s=?,
                    video_filename=?, video_path=?, mode=?, camera_id=?, intersection_id=?,
                    report_path=?, summary_json=?, error=?, updated_at=?
                WHERE job_id=?
                """,
                (
                    str(fields.get("status", merged["status"])),
                    int(fields.get("progress", merged["progress"])),
                    str(fields.get("stage", merged["stage"])),
                    str(fields.get("step", merged["step"])),
                    float(fields.get("elapsed_s", merged["elapsed_s"])),
                    str(fields.get("video_filename", merged["video_filename"])),
                    str(fields.get("video_path", merged["video_path"])),
                    str(fields.get("mode", merged["mode"])),
                    str(fields.get("camera_id", merged["camera_id"])),
                    str(fields.get("intersection_id", merged["intersection_id"])),
                    str(fields.get("report_path", merged["report_path"])),
                    _json_dumps(fields["summary"]) if "summary" in fields else merged["summary_json"],
                    str(fields.get("error", merged["error"])),
                    now,
                    job_id,
                ),
            )


def get_job(job_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with transaction(db_path) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["summary"] = _json_loads(d.pop("summary_json", None), {})
    return d


def list_jobs(limit: int = 40, db_path: Path | None = None) -> list[dict[str, Any]]:
    with transaction(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY updated_at DESC LIMIT ?", (int(limit),)
        ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        d = dict(row)
        d["summary"] = _json_loads(d.pop("summary_json", None), {})
        out.append(d)
    return out


def save_report(report: dict[str, Any], db_path: Path | None = None) -> None:
    job_id = str(report.get("job_id") or "")
    if not job_id:
        return
    now = _utc_now()
    dur = float(report.get("video_duration_s") or report.get("duration_s") or 0.0)
    raw_prov = report.get("data_provenance")
    if isinstance(raw_prov, dict):
        prov = _json_dumps(raw_prov)
    else:
        prov = str(raw_prov or "real_world_video_eval")
    with transaction(db_path) as conn:
        conn.execute(
            """
            INSERT INTO reports (
                job_id, video_filename, camera_id, intersection_id, overall_rating,
                accident_probability, total_conflicts, vehicles_analyzed, duration_s,
                data_provenance, payload_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                video_filename=excluded.video_filename,
                camera_id=excluded.camera_id,
                intersection_id=excluded.intersection_id,
                overall_rating=excluded.overall_rating,
                accident_probability=excluded.accident_probability,
                total_conflicts=excluded.total_conflicts,
                vehicles_analyzed=excluded.vehicles_analyzed,
                duration_s=excluded.duration_s,
                data_provenance=excluded.data_provenance,
                payload_json=excluded.payload_json,
                updated_at=excluded.updated_at
            """,
            (
                job_id,
                str(report.get("video_filename", "")),
                str(report.get("camera_id", "")),
                str(report.get("intersection_id", "")),
                str(report.get("overall_rating") or "NOT RATED"),
                None if report.get("accident_probability") is None else float(report["accident_probability"]),
                int(report.get("total_conflicts", 0) or 0),
                int(report.get("vehicles_analyzed", 0) or 0),
                dur,
                prov,
                _json_dumps(report),
                now,
                now,
            ),
        )


def get_report(job_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with transaction(db_path) as conn:
        row = conn.execute("SELECT payload_json FROM reports WHERE job_id = ?", (job_id,)).fetchone()
    if row is None:
        return None
    return _json_loads(row["payload_json"], None)


def list_reports(limit: int = 40, db_path: Path | None = None) -> list[dict[str, Any]]:
    with transaction(db_path) as conn:
        rows = conn.execute(
            """
            SELECT job_id, video_filename, camera_id, intersection_id, overall_rating,
                   accident_probability, total_conflicts, vehicles_analyzed, duration_s,
                   data_provenance, created_at, updated_at
            FROM reports
            ORDER BY updated_at DESC LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------- Cameras
def upsert_camera(cam: dict[str, Any], db_path: Path | None = None) -> dict[str, Any]:
    cid = str(cam.get("id") or f"cam_{int(time.time())}")
    now = _utc_now()
    with transaction(db_path) as conn:
        existing = conn.execute("SELECT * FROM cameras WHERE id = ?", (cid,)).fetchone()
        created = existing["created_at"] if existing else now

        def _pick(key: str, default: Any, existing_col: str | None = None) -> Any:
            if key in cam and cam[key] is not None:
                return cam[key]
            if existing is not None:
                col = existing_col or key
                if col in set(existing.keys()) and existing[col] is not None:
                    return existing[col]
            return default

        name_val = str(_pick("name", cid))
        source_type_val = str(_pick("source_type", "file"))
        source_uri_val = str(_pick("source_uri", ""))
        intersection_id_val = str(_pick("intersection_id", ""))
        location_desc_val = str(_pick("location_desc", ""))
        calib_json_val = (
            _json_dumps(cam["calibration"])
            if ("calibration" in cam and cam["calibration"] is not None)
            else (existing["calibration_json"] if existing is not None else "{}")
        )
        geom_json_val = (
            _json_dumps(cam["geometry"])
            if ("geometry" in cam and cam["geometry"] is not None)
            else (existing["geometry_json"] if existing is not None else "{}")
        )
        enabled_src = cam.get("enabled_modules") if "enabled_modules" in cam else cam.get("enabled")
        enabled_json_val = (
            _json_dumps(enabled_src)
            if (enabled_src is not None)
            else (
                existing["enabled_modules_json"]
                if existing is not None
                else _json_dumps(["detection", "tracking", "risk", "operations"])
            )
        )
        profile_val = str(_pick("profile", "balanced"))
        priority_val = int(_pick("priority", 5))
        status_val = str(_pick("status", "configured"))
        health_json_val = (
            _json_dumps(cam["health"])
            if ("health" in cam and cam["health"] is not None)
            else (existing["health_json"] if existing is not None else "{}")
        )
        if "allow_private_network" in cam and cam["allow_private_network"] is not None:
            allow_priv_val = 1 if cam["allow_private_network"] else 0
        elif existing is not None:
            allow_priv_val = int(existing["allow_private_network"])
        else:
            allow_priv_val = 0

        conn.execute(
            """
            INSERT INTO cameras (
                id, name, source_type, source_uri, intersection_id, location_desc,
                calibration_json, geometry_json, enabled_modules_json, profile,
                priority, status, health_json, allow_private_network, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name=excluded.name,
                source_type=excluded.source_type,
                source_uri=excluded.source_uri,
                intersection_id=excluded.intersection_id,
                location_desc=excluded.location_desc,
                calibration_json=excluded.calibration_json,
                geometry_json=excluded.geometry_json,
                enabled_modules_json=excluded.enabled_modules_json,
                profile=excluded.profile,
                priority=excluded.priority,
                status=excluded.status,
                health_json=excluded.health_json,
                allow_private_network=excluded.allow_private_network,
                updated_at=excluded.updated_at
            """,
            (
                cid,
                name_val,
                source_type_val,
                source_uri_val,
                intersection_id_val,
                location_desc_val,
                calib_json_val,
                geom_json_val,
                enabled_json_val,
                profile_val,
                priority_val,
                status_val,
                health_json_val,
                allow_priv_val,
                created,
                now,
            ),
        )
    return get_camera(cid, db_path=db_path) or {}


def update_camera_state(
    camera_id: str,
    status: str,
    health: dict[str, Any] | None = None,
    db_path: Path | None = None,
    *,
    fallback_fields: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Update only runtime status and health_json of a camera without clobbering user config."""
    cid = str(camera_id or "")
    if not cid:
        return None
    now = _utc_now()
    with transaction(db_path) as conn:
        existing = conn.execute("SELECT id, health_json FROM cameras WHERE id = ?", (cid,)).fetchone()
        if existing is not None:
            health_json_val = _json_dumps(health) if health is not None else existing["health_json"]
            conn.execute(
                "UPDATE cameras SET status = ?, health_json = ?, updated_at = ? WHERE id = ?",
                (str(status), health_json_val, now, cid),
            )
            return get_camera(cid, db_path=db_path)
    if fallback_fields:
        payload = {**fallback_fields, "id": cid, "status": status}
        if health is not None:
            payload["health"] = health
        return upsert_camera(payload, db_path=db_path)
    return None


update_camera_Runtime_state = update_camera_state


def get_camera(camera_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with transaction(db_path) as conn:
        row = conn.execute("SELECT * FROM cameras WHERE id = ?", (camera_id,)).fetchone()
    if row is None:
        return None
    return _hydrate_camera(row)


def _hydrate_camera(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["calibration"] = _json_loads(d.pop("calibration_json", None), {})
    d["geometry"] = _json_loads(d.pop("geometry_json", None), {})
    d["enabled_modules"] = _json_loads(d.pop("enabled_modules_json", None), [])
    d["health"] = _json_loads(d.pop("health_json", None), {})
    d["allow_private_network"] = bool(d.get("allow_private_network"))
    return d


def list_cameras(db_path: Path | None = None) -> list[dict[str, Any]]:
    with transaction(db_path) as conn:
        rows = conn.execute("SELECT * FROM cameras ORDER BY priority DESC, updated_at DESC").fetchall()
    return [_hydrate_camera(r) for r in rows]


def delete_camera(camera_id: str, db_path: Path | None = None) -> bool:
    with transaction(db_path) as conn:
        cur = conn.execute("DELETE FROM cameras WHERE id = ?", (camera_id,))
    return cur.rowcount > 0


# --------------------------------------------------------------------------- Intersections
def _hydrate_intersection(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for key in (
        "approaches", "lanes", "stop_lines", "crosswalks",
        "conflict_zones", "queue_zones", "signal_groups", "movements",
    ):
        d[key] = _json_loads(d.pop(f"{key}_json", None), [])
    for key in ("geometry", "calibration", "settings"):
        d[key] = _json_loads(d.pop(f"{key}_json", None), {})
    return d


def upsert_intersection(item: dict[str, Any], db_path: Path | None = None) -> dict[str, Any]:
    iid = str(item.get("id") or item.get("intersection_id") or f"int_{int(time.time())}")
    now = _utc_now()
    # a partial update keeps stored fields; send an empty value to clear one
    item = {**(get_intersection(iid, db_path=db_path) or {}), **item}
    with transaction(db_path) as conn:
        existing = conn.execute("SELECT created_at FROM intersections WHERE id = ?", (iid,)).fetchone()
        created = existing["created_at"] if existing else now
        conn.execute(
            """
            INSERT INTO intersections (
                id, name, location_desc, timezone,
                approaches_json, lanes_json, stop_lines_json, crosswalks_json,
                conflict_zones_json, queue_zones_json, signal_groups_json, movements_json,
                geometry_json, calibration_json, settings_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name=excluded.name,
                location_desc=excluded.location_desc,
                timezone=excluded.timezone,
                approaches_json=excluded.approaches_json,
                lanes_json=excluded.lanes_json,
                stop_lines_json=excluded.stop_lines_json,
                crosswalks_json=excluded.crosswalks_json,
                conflict_zones_json=excluded.conflict_zones_json,
                queue_zones_json=excluded.queue_zones_json,
                signal_groups_json=excluded.signal_groups_json,
                movements_json=excluded.movements_json,
                geometry_json=excluded.geometry_json,
                calibration_json=excluded.calibration_json,
                settings_json=excluded.settings_json,
                updated_at=excluded.updated_at
            """,
            (
                iid,
                str(item.get("name") or iid),
                str(item.get("location_desc") or ""),
                str(item.get("timezone") or "UTC"),
                _json_dumps(item.get("approaches") or []),
                _json_dumps(item.get("lanes") or []),
                _json_dumps(item.get("stop_lines") or []),
                _json_dumps(item.get("crosswalks") or []),
                _json_dumps(item.get("conflict_zones") or []),
                _json_dumps(item.get("queue_zones") or []),
                _json_dumps(item.get("signal_groups") or []),
                _json_dumps(item.get("movements") or []),
                _json_dumps(item.get("geometry") or {}),
                _json_dumps(item.get("calibration") or {}),
                _json_dumps(item.get("settings") or {}),
                created,
                now,
            ),
        )
    return get_intersection(iid, db_path=db_path) or {}


def get_intersection(intersection_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with transaction(db_path) as conn:
        row = conn.execute("SELECT * FROM intersections WHERE id = ?", (intersection_id,)).fetchone()
    return _hydrate_intersection(row) if row else None


def list_intersections(db_path: Path | None = None) -> list[dict[str, Any]]:
    with transaction(db_path) as conn:
        rows = conn.execute("SELECT * FROM intersections ORDER BY updated_at DESC").fetchall()
    return [_hydrate_intersection(r) for r in rows]


def delete_intersection(intersection_id: str, db_path: Path | None = None) -> bool:
    with transaction(db_path) as conn:
        cur = conn.execute("DELETE FROM intersections WHERE id = ?", (intersection_id,))
    return cur.rowcount > 0


# --------------------------------------------------------------------------- Warnings & Historical
def upsert_warning(warn: dict[str, Any], db_path: Path | None = None) -> None:
    wid = str(warn.get("warning_id") or "")
    if not wid:
        return
    now = _utc_now()
    with transaction(db_path) as conn:
        existing = conn.execute("SELECT created_at FROM warning_events WHERE warning_id = ?", (wid,)).fetchone()
        created = existing["created_at"] if existing else now
        conn.execute(
            """
            INSERT INTO warning_events (
                warning_id, camera_id, intersection_id, job_id, state, event_type,
                severity, risk_score, confidence, uncertainty_m, track_a, track_b,
                cls_a, cls_b, movement, min_ttc, distance_m, closing_speed_mps,
                delta_v_kmh, vru_involved, evidence_json, first_seen_t, last_seen_t,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(warning_id) DO UPDATE SET
                state=excluded.state,
                event_type=excluded.event_type,
                severity=excluded.severity,
                risk_score=excluded.risk_score,
                confidence=excluded.confidence,
                uncertainty_m=excluded.uncertainty_m,
                min_ttc=excluded.min_ttc,
                distance_m=excluded.distance_m,
                closing_speed_mps=excluded.closing_speed_mps,
                delta_v_kmh=excluded.delta_v_kmh,
                evidence_json=excluded.evidence_json,
                last_seen_t=excluded.last_seen_t,
                updated_at=excluded.updated_at
            """,
            (
                wid,
                str(warn.get("camera_id") or ""),
                str(warn.get("intersection_id") or ""),
                str(warn.get("job_id") or ""),
                str(warn.get("state") or "developing_risk"),
                str(warn.get("event_type") or "conflict"),
                str(warn.get("severity") or "medium"),
                float(warn.get("risk_score", 0.0) or 0.0),
                float(warn["confidence"]) if warn.get("confidence") is not None else None,
                float(warn["uncertainty_m"]) if warn.get("uncertainty_m") is not None else None,
                warn.get("track_a"),
                warn.get("track_b"),
                str(warn.get("cls_a") or ""),
                str(warn.get("cls_b") or ""),
                str(warn.get("movement") or ""),
                warn.get("min_ttc"),
                warn.get("distance_m"),
                warn.get("closing_speed_mps"),
                warn.get("delta_v_kmh"),
                1 if warn.get("vru_involved") else 0,
                _json_dumps(warn.get("evidence") or {}),
                float(warn.get("first_seen_t", 0.0) or 0.0),
                float(warn.get("last_seen_t", 0.0) or 0.0),
                created,
                now,
            ),
        )


def list_warnings(
    *,
    camera_id: str | None = None,
    intersection_id: str | None = None,
    state: str | None = None,
    severity: str | None = None,
    limit: int = 100,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if camera_id:
        clauses.append("camera_id = ?")
        params.append(camera_id)
    if intersection_id:
        clauses.append("intersection_id = ?")
        params.append(intersection_id)
    if state:
        clauses.append("state = ?")
        params.append(state)
    if severity:
        clauses.append("severity = ?")
        params.append(severity)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    with transaction(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM warning_events {where} ORDER BY updated_at DESC LIMIT ?",
            tuple(params),
        ).fetchall()
    out = []
    for row in rows:
        d = dict(row)
        d["vru_involved"] = bool(d.get("vru_involved"))
        d["evidence"] = _json_loads(d.pop("evidence_json", None), {})
        out.append(d)
    return out


def update_warning_state(warning_id: str, new_state: str, db_path: Path | None = None) -> dict[str, Any] | None:
    now = _utc_now()
    with transaction(db_path) as conn:
        conn.execute(
            # a finished warning stays finished: acknowledging it must not reopen it
            "UPDATE warning_events SET state = ?, updated_at = ? WHERE warning_id = ?"
            " AND NOT (state IN ('resolved', 'expired') AND ? != 'resolved')",
            (str(new_state), now, warning_id, str(new_state)),
        )
        row = conn.execute("SELECT * FROM warning_events WHERE warning_id = ?", (warning_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["vru_involved"] = bool(d.get("vru_involved"))
    d["evidence"] = _json_loads(d.pop("evidence_json", None), {})
    return d


def record_historical_metric(rec: dict[str, Any], db_path: Path | None = None) -> None:
    rid = str(rec.get("record_id") or rec.get("source_id") or f"hist_{int(time.time())}")
    now = str(rec.get("recorded_at") or _utc_now())
    with transaction(db_path) as conn:
        conn.execute(
            """
            INSERT INTO historical_metrics (
                record_id, source_id, source_kind, camera_id, intersection_id,
                recorded_at, duration_s, total_users, vru_count, conflicts_total,
                conflicts_high, vru_conflicts, max_queue_len, mean_speed_kmh,
                congestion_index, exposure_rate_per_1k, metrics_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(record_id) DO UPDATE SET
                duration_s=excluded.duration_s,
                total_users=excluded.total_users,
                vru_count=excluded.vru_count,
                conflicts_total=excluded.conflicts_total,
                conflicts_high=excluded.conflicts_high,
                vru_conflicts=excluded.vru_conflicts,
                max_queue_len=excluded.max_queue_len,
                mean_speed_kmh=excluded.mean_speed_kmh,
                congestion_index=excluded.congestion_index,
                exposure_rate_per_1k=excluded.exposure_rate_per_1k,
                metrics_json=excluded.metrics_json
            """,
            (
                rid,
                str(rec.get("source_id") or rid),
                str(rec.get("source_kind") or "video_audit"),
                str(rec.get("camera_id") or ""),
                str(rec.get("intersection_id") or ""),
                now,
                float(rec.get("duration_s", 0.0) or 0.0),
                int(rec.get("total_users", 0) or 0),
                int(rec.get("vru_count", 0) or 0),
                int(rec.get("conflicts_total", 0) or 0),
                int(rec.get("conflicts_high", 0) or 0),
                int(rec.get("vru_conflicts", 0) or 0),
                int(rec.get("max_queue_len", 0) or 0),
                float(rec["mean_speed_kmh"]) if rec.get("mean_speed_kmh") is not None else None,
                float(rec.get("congestion_index", 0.0) or 0.0),
                float(rec.get("exposure_rate_per_1k", 0.0) or 0.0),
                _json_dumps(rec.get("metrics") or {}),
            ),
        )


def query_historical_metrics(
    *,
    camera_id: str | None = None,
    intersection_id: str | None = None,
    source_kind: str | None = None,
    start_ts: str | None = None,
    end_ts: str | None = None,
    limit: int = 500,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if camera_id:
        clauses.append("camera_id = ?")
        params.append(camera_id)
    if intersection_id:
        clauses.append("intersection_id = ?")
        params.append(intersection_id)
    if source_kind:
        clauses.append("source_kind = ?")
        params.append(source_kind)
    if start_ts:
        clauses.append("recorded_at >= ?")
        params.append(start_ts)
    if end_ts:
        clauses.append("recorded_at <= ?")
        params.append(end_ts)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    with transaction(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM historical_metrics {where} ORDER BY recorded_at DESC LIMIT ?",
            tuple(params),
        ).fetchall()
    out = []
    for row in rows:
        d = dict(row)
        d["metrics"] = _json_loads(d.pop("metrics_json", None), {})
        out.append(d)
    return out


# --------------------------------------------------------------------------- Experiment Runs (Schema v3)
def record_experiment_run(run: dict[str, Any], db_path: Path | None = None) -> dict[str, Any]:
    """Insert or update an experiment tracking run in SQLite (schema v3+)."""
    rid = str(run.get("run_id") or f"run_{int(time.time() * 1000)}")
    created_at = str(run.get("created_at") or _utc_now())
    model_type = str(run.get("model_type") or "unknown")
    manifest_sha = str(run["dataset_manifest_sha256"]) if run.get("dataset_manifest_sha256") else None
    config_hash = str(run["config_hash"]) if run.get("config_hash") else None
    gpu_raw = run.get("gpu_profile")
    if isinstance(gpu_raw, dict):
        gpu_profile = _json_dumps(gpu_raw)
    elif gpu_raw is None:
        gpu_profile = None
    else:
        gpu_profile = str(gpu_raw)
    usage_scope = str(run.get("usage_scope") or "agpl_commercial_clean")
    metrics_json = _json_dumps(run.get("metrics") or {})
    artifact_path = str(run["artifact_path"]) if run.get("artifact_path") else None

    with transaction(db_path) as conn:
        conn.execute(
            """
            INSERT INTO experiment_runs (
                run_id, created_at, model_type, dataset_manifest_sha256,
                config_hash, gpu_profile, usage_scope, metrics_json, artifact_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                model_type=excluded.model_type,
                dataset_manifest_sha256=excluded.dataset_manifest_sha256,
                config_hash=excluded.config_hash,
                gpu_profile=excluded.gpu_profile,
                usage_scope=excluded.usage_scope,
                metrics_json=excluded.metrics_json,
                artifact_path=excluded.artifact_path
            """,
            (
                rid,
                created_at,
                model_type,
                manifest_sha,
                config_hash,
                gpu_profile,
                usage_scope,
                metrics_json,
                artifact_path,
            ),
        )
    return get_experiment_run(rid, db_path=db_path) or {}


def get_experiment_run(run_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with transaction(db_path) as conn:
        row = conn.execute("SELECT * FROM experiment_runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["metrics"] = _json_loads(d.pop("metrics_json", None), {})
    return d


def list_experiment_runs(
    *,
    model_type: str | None = None,
    limit: int = 100,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if model_type:
        clauses.append("model_type = ?")
        params.append(str(model_type))
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    with transaction(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM experiment_runs {where} ORDER BY created_at DESC LIMIT ?",
            tuple(params),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        d = dict(row)
        d["metrics"] = _json_loads(d.pop("metrics_json", None), {})
        out.append(d)
    return out
