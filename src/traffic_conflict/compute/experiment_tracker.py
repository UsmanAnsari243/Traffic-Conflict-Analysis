# Copyright (C) 2026 Traffic Conflict Analysis Contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unified experiment tracking across JSONL logs and SQLite schema v3 (`experiment_runs`)."""
from __future__ import annotations

import hashlib
import json
import math
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..storage.db import get_db_path, list_experiment_runs, record_experiment_run
from .colab_gpu import detect_gpu_profile, resolve_artifact_dir

STANDARD_METRIC_KEYS: tuple[str, ...] = (
    "pr_auc",
    "roc_auc",
    "f1",
    "ece",
    "brier_score",
    "event_recall",
    "event_precision",
    "false_alarms_per_min",
    "median_lead_s",
    "map50",
    "map50_95",
    "latency_ms",
)


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    if hasattr(val, "item") and callable(val.item):
        try:
            return _sanitize_json_value(val.item())
        except (ValueError, TypeError):
            return str(val)
    return val


def normalize_metrics(metrics: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize metrics dictionary, preserving standard R1 keys and finite JSON values."""
    src = dict(metrics or {})
    alias_map = {
        "mAP50": "map50",
        "mAP50_95": "map50_95",
        "brier": "brier_score",
        "lead_time_s": "median_lead_s",
    }
    normalized: dict[str, Any] = {}
    for k, v in src.items():
        key = alias_map.get(str(k), str(k))
        normalized[key] = _sanitize_json_value(v)
    for k in STANDARD_METRIC_KEYS:
        normalized.setdefault(k, None)
    return normalized


def compute_config_hash(config: dict[str, Any] | None) -> str:
    """Deterministic SHA-256 hash of a normalized training/evaluation configuration."""
    payload = json.dumps(_sanitize_json_value(config or {}), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ExperimentTracker:
    """Logs training, evaluation, and ablation runs to ARTIFACT_DIR/logs/experiments.jsonl and SQLite."""

    def __init__(
        self,
        *,
        artifact_dir: str | Path | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        self.artifact_dir = (
            Path(artifact_dir) if artifact_dir is not None else resolve_artifact_dir()
        )
        (self.artifact_dir / "logs").mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.artifact_dir / "logs" / "experiments.jsonl"
        self.db_path = Path(db_path) if db_path is not None else get_db_path()

    def log_run(
        self,
        *,
        model_type: str,
        metrics: dict[str, Any],
        run_id: str | None = None,
        dataset_manifest_sha256: str | None = None,
        config: dict[str, Any] | None = None,
        config_hash: str | None = None,
        gpu_profile: dict[str, Any] | str | None = None,
        usage_scope: str = "agpl_commercial_clean",
        artifact_path: str | Path | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist an experiment record to JSONL and SQLite `experiment_runs`."""
        now = datetime.now(UTC).isoformat(timespec="seconds")
        rid = str(run_id or f"{model_type}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}")
        cfg_hash = str(config_hash or compute_config_hash(config))
        prof = gpu_profile if gpu_profile is not None else detect_gpu_profile()
        if isinstance(prof, dict):
            gpu_summary = str(prof.get("gpu_name") or prof.get("tier") or prof.get("device") or "cpu")
        else:
            gpu_summary = str(prof)

        norm_metrics = normalize_metrics(metrics)
        if extra:
            norm_metrics["extra"] = _sanitize_json_value(extra)

        record: dict[str, Any] = {
            "run_id": rid,
            "created_at": now,
            "model_type": str(model_type),
            "dataset_manifest_sha256": str(dataset_manifest_sha256) if dataset_manifest_sha256 else None,
            "config_hash": cfg_hash,
            "gpu_profile": gpu_summary,
            "usage_scope": str(usage_scope or "agpl_commercial_clean"),
            "metrics": norm_metrics,
            "artifact_path": str(artifact_path) if artifact_path is not None else None,
        }

        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        record_experiment_run(record, db_path=self.db_path)
        return record

    def list_runs(
        self,
        *,
        model_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query logged experiment runs from SQLite (with JSONL fallback)."""
        rows = list_experiment_runs(model_type=model_type, limit=limit, db_path=self.db_path)
        if rows:
            return rows
        if not self.jsonl_path.is_file():
            return []
        parsed: list[dict[str, Any]] = []
        for line in self.jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if model_type and item.get("model_type") != model_type:
                continue
            parsed.append(item)
        return list(reversed(parsed[-int(limit):]))


def log_experiment_run(
    *,
    model_type: str,
    metrics: dict[str, Any],
    artifact_dir: str | Path | None = None,
    db_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience helper to log a single experiment run."""
    tracker = ExperimentTracker(artifact_dir=artifact_dir, db_path=db_path)
    return tracker.log_run(model_type=model_type, metrics=metrics, **kwargs)
