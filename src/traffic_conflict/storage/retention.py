"""Deleting stored analyses: only on an explicit request, or under a retention policy that is off by default.

TCA_RETENTION_DAYS          delete finished analyses (their outputs, rows and the uploaded video) older than this
TCA_HISTORY_RETENTION_DAYS  delete trend history and closed warnings older than this
Unset, empty, zero or unreadable means keep everything.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from traffic_conflict.storage.db import transaction

UPLOAD_DIR = "data/raw/videos"
_JOB_ID = re.compile(r"[A-Za-z0-9_-]+")
_STORED_UPLOAD = re.compile(r"video_\d+_[0-9a-f]{6}_.+")      # the name the upload handler gives a file


class StillRunning(RuntimeError):
    """The analysis is still being processed."""


def delete_analysis(root: Path, job_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """Delete one analysis. None if there is no such analysis; nothing is touched then."""
    if not _JOB_ID.fullmatch(job_id or ""):
        return None
    out_dir = Path(root) / "outputs" / job_id
    with transaction(db_path) as conn:
        job = conn.execute("SELECT status, video_filename FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        report = conn.execute("SELECT video_filename FROM reports WHERE job_id=?", (job_id,)).fetchone()
        saved = out_dir / "report.json"
        if job is None and report is None and not saved.is_file():
            return None
        if job is not None and job["status"] in ("processing", "queued"):
            raise StillRunning(job_id)

        video = (report and report["video_filename"]) or (job and job["video_filename"]) or ""
        if not video and saved.is_file():
            try:
                video = json.loads(saved.read_text(encoding="utf-8")).get("video_filename", "")
            except (OSError, ValueError):
                video = ""

        conn.execute("DELETE FROM jobs WHERE job_id=?", (job_id,))
        conn.execute("DELETE FROM reports WHERE job_id=?", (job_id,))
        conn.execute("DELETE FROM warning_events WHERE job_id=?", (job_id,))
        conn.execute("DELETE FROM historical_metrics WHERE source_id=?", (job_id,))

        video_path = Path(root) / UPLOAD_DIR / Path(video).name if video else None
        removable = bool(video_path and _STORED_UPLOAD.fullmatch(video_path.name) and video_path.is_file())
        if removable:
            used = conn.execute(
                "SELECT (SELECT COUNT(*) FROM jobs WHERE video_filename=?) + "
                "(SELECT COUNT(*) FROM reports WHERE video_filename=?) + "
                "(SELECT COUNT(*) FROM cameras WHERE source_uri LIKE ?)",
                (video_path.name, video_path.name, f"%{video_path.name}")).fetchone()[0]
            removable = not used

    if out_dir.is_dir() and not out_dir.is_symlink():
        shutil.rmtree(out_dir)
    if removable:
        video_path.unlink(missing_ok=True)
    return {"job_id": job_id, "video_filename": video, "video_deleted": removable}


def _days(name: str) -> float:
    try:
        return max(0.0, float(os.environ.get(name, "") or 0))
    except ValueError:
        return 0.0


def _cutoff(days: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


def apply_policy(root: Path, db_path: Path | None = None) -> dict[str, int]:
    """Delete what the configured policy says is too old. With no policy this does nothing."""
    removed = {"analyses": 0, "history_rows": 0}
    days = _days("TCA_RETENTION_DAYS")
    if days:
        with transaction(db_path) as conn:
            old = [r[0] for r in conn.execute(
                "SELECT job_id FROM jobs WHERE status IN ('completed', 'failed') AND updated_at < ? "
                "UNION SELECT job_id FROM reports WHERE updated_at < ?", (_cutoff(days), _cutoff(days)))]
        for job_id in old:
            try:
                removed["analyses"] += delete_analysis(root, job_id, db_path=db_path) is not None
            except StillRunning:
                continue
    days = _days("TCA_HISTORY_RETENTION_DAYS")
    if days:
        with transaction(db_path) as conn:
            removed["history_rows"] += conn.execute(
                "DELETE FROM historical_metrics WHERE recorded_at < ?", (_cutoff(days),)).rowcount
            removed["history_rows"] += conn.execute(
                "DELETE FROM warning_events WHERE state = 'resolved' AND updated_at < ?", (_cutoff(days),)).rowcount
    return removed
