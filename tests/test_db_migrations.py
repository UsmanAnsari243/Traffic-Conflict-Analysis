"""OPS-1: a schema upgrade keeps the rows and a copy of the old database; a newer database is left alone."""

import sqlite3
from contextlib import closing

import pytest

from traffic_conflict.storage import db


def test_upgrading_an_older_database_keeps_rows_and_a_backup(tmp_path):
    dbp = tmp_path / "old.db"
    with closing(sqlite3.connect(dbp)) as con, con:
        con.executescript(db.SCHEMA_SQL)
        con.execute("INSERT INTO schema_migrations (version, applied_at) VALUES (1, 'then')")
        con.execute("INSERT INTO jobs (job_id, status, created_at, updated_at) VALUES ('j', 'completed', 't', 't')")
    db.ensure_initialized(dbp)
    with closing(sqlite3.connect(dbp)) as con:
        assert con.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == db.SCHEMA_VERSION > 1
        assert con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1
    backup = tmp_path / "old.db.v1.bak"
    with closing(sqlite3.connect(backup)) as con:
        assert con.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1


def test_a_database_from_a_newer_version_is_refused(tmp_path):
    dbp = tmp_path / "new.db"
    with closing(sqlite3.connect(dbp)) as con, con:
        con.executescript(db.SCHEMA_SQL)
        con.execute("INSERT INTO schema_migrations (version, applied_at) VALUES (99, 'later')")
    with pytest.raises(RuntimeError, match="newer"):
        db.ensure_initialized(dbp)
