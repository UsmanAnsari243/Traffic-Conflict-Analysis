"""Historical Trend Analysis, Recurrent Hotspots, Exposure Comparison & Rollup Queries."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .traffic_stats import is_high_risk
from ..storage.db import list_warnings, query_historical_metrics, record_historical_metric

TREND_LIMIT = 500          # newest sessions listed one by one; totals always cover all of them
TIME_BASIS = "UTC time of analysis, not the time of day in the footage"


def record_audit_history(
    report: dict[str, Any],
    *,
    camera_id: str | None = None,
    intersection_id: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Extract compact historical rollups from any completed video/intersection audit and persist."""
    job_id = str(report.get("job_id") or "")
    ta = report.get("traffic_analytics") or {}
    vol = ta.get("volume_and_mix") or {}
    exp = ta.get("exposure_rates") or {}
    spd = ta.get("speeds_kmh") or {}
    inter = report.get("intersection_diagnostics") or {}
    queues = inter.get("queues_and_congestion") or {}

    dur_s = float(report.get("video_duration_s") or vol.get("duration_s") or 0.0)
    tot_users = int(vol.get("total_road_users") or vol.get("total_users") or report.get("vehicles_analyzed") or 0)
    n_conf = int(report.get("total_conflicts") or exp.get("total_conflicts") or 0)
    n_high = int(exp.get("high_risk_conflicts") or sum(1 for e in report.get("events", []) if is_high_risk(e.get("risk_score", 0), e.get("risk_level"))))
    n_vru = int(vol.get("vru_count") or 0)
    n_vru_c = int(exp.get("vru_conflicts") or sum(1 for e in report.get("events", []) if e.get("vru_involved")))
    rate_1k = round(n_conf * 1000.0 / max(tot_users, 1), 2)

    cam_val = str(camera_id if camera_id is not None else (report.get("camera_id") or ""))
    int_val = str(intersection_id if intersection_id is not None else (report.get("intersection_id") or ""))

    rec = {
        "record_id": f"audit_{job_id}",
        "source_id": job_id,
        "source_kind": "video_audit",
        "camera_id": cam_val,
        "intersection_id": int_val,
        "recorded_at": str(report.get("completed_at") or report.get("generated_at") or datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds") + "Z"),
        "duration_s": dur_s,
        "total_users": tot_users,
        "vru_count": n_vru,
        "conflicts_total": n_conf,
        "conflicts_high": n_high,
        "vru_conflicts": n_vru_c,
        "max_queue_len": int(queues.get("max_queue_vehicles", 0) or 0),
        "mean_speed_kmh": next((float(v) for v in (spd.get("mean"), spd.get("mean_kmh")) if v is not None), None),
        "congestion_index": float(queues.get("congestion_index", 0.0) or 0.0),
        "exposure_rate_per_1k": rate_1k,
        "metrics": {
            "video_filename": report.get("video_filename", ""),
            "accident_probability": report.get("accident_probability"),
            "surrogate_conflict_score": report.get("surrogate_conflict_score", report.get("accident_probability")),
            "score_semantics": report.get("score_semantics", "calibrated_surrogate_conflict_score"),
            "overall_rating": report.get("overall_rating", "NOT RATED"),
            "data_provenance": report.get("data_provenance", "not reported"),
            "event_types": _count_event_types(report.get("events", [])),
        },
    }
    record_historical_metric(rec, db_path=db_path)
    return rec


def _count_event_types(events: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for ev in events or []:
        t = str(ev.get("conflict_type") or ev.get("subtype") or "conflict")
        out[t] = out.get(t, 0) + 1
    return out


def build_historical_summary(
    *,
    camera_id: str | None = None,
    intersection_id: str | None = None,
    source_kind: str | None = None,
    start_ts: str | None = None,
    end_ts: str | None = None,
    event_type: str | None = None,
    severity: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Aggregate historical metrics, diurnal buckets, recurrent conflict patterns & warnings."""
    records = query_historical_metrics(
        camera_id=camera_id,
        intersection_id=intersection_id,
        source_kind=source_kind,
        start_ts=start_ts,
        end_ts=end_ts,
        limit=-1,              # SQLite: no limit
        db_path=db_path,
    )
    warnings = list_warnings(
        camera_id=camera_id,
        intersection_id=intersection_id,
        severity=severity,
        limit=-1,
        db_path=db_path,
    )
    # warnings come from live streams: the same time window applies, and a video-audit filter excludes them
    if source_kind == "video_audit":
        warnings = []
    warnings = [w for w in warnings
                if (not start_ts or str(w.get("created_at", "")) >= start_ts)
                and (not end_ts or str(w.get("created_at", "")) <= end_ts)]
    if event_type:
        et = event_type.lower()
        warnings = [w for w in warnings if et in str(w.get("event_type", "")).lower()]

    total_dur = sum(float(r.get("duration_s", 0.0)) for r in records)
    total_users = sum(int(r.get("total_users", 0)) for r in records)
    total_vru = sum(int(r.get("vru_count", 0)) for r in records)
    total_conf = sum(int(r.get("conflicts_total", 0)) for r in records)
    total_high = sum(int(r.get("conflicts_high", 0)) for r in records)
    total_vru_conf = sum(int(r.get("vru_conflicts", 0)) for r in records)

    # Buckets use recorded_at: see TIME_BASIS
    by_hour: dict[str, dict[str, Any]] = defaultdict(lambda: {"records": 0, "users": 0, "conflicts": 0, "high_risk": 0, "duration_s": 0.0})
    type_totals: dict[str, int] = defaultdict(int)
    trend_series: list[dict[str, Any]] = []

    for r in reversed(records):
        ts = str(r.get("recorded_at") or "")
        hr_key = ts[11:13] + ":00" if len(ts) >= 13 else "Unknown"
        by_hour[hr_key]["records"] += 1
        by_hour[hr_key]["users"] += int(r.get("total_users", 0))
        by_hour[hr_key]["conflicts"] += int(r.get("conflicts_total", 0))
        by_hour[hr_key]["high_risk"] += int(r.get("conflicts_high", 0))
        by_hour[hr_key]["duration_s"] += float(r.get("duration_s", 0.0))

        for k, v in (r.get("metrics", {}).get("event_types") or {}).items():
            type_totals[str(k)] += int(v)

        trend_series.append({
            "recorded_at": ts,
            "source_id": r.get("source_id"),
            "label": (r.get("metrics") or {}).get("video_filename") or r.get("source_id"),
            "conflicts": int(r.get("conflicts_total", 0)),
            "high_risk": int(r.get("conflicts_high", 0)),
            "users": int(r.get("total_users", 0)),
            "exposure_rate_per_1k": float(r.get("exposure_rate_per_1k", 0.0)),
            "congestion_index": float(r.get("congestion_index", 0.0)),
        })

    warning_types: dict[str, int] = defaultdict(int)
    for w in warnings:
        warning_types[str(w.get("event_type") or "conflict")] += 1

    # Statistical reliability note
    stat_note = None
    if len(records) < 3 or total_dur < 300.0:
        stat_note = (
            f"Limited historical baseline ({len(records)} sessions, {total_dur:.0f}s observed): "
            "trend comparisons remain descriptive rather than statistically significant."
        )

    return {
        "totals": {
            "sessions": len(records),
            "observation_s": round(total_dur, 1),
            "total_users": total_users,
            "total_vrus": total_vru,
            "total_conflicts": total_conf,
            "high_risk_conflicts": total_high,
            "vru_conflicts": total_vru_conf,
            "exposure_rate_per_1k": round(total_conf * 1000.0 / max(total_users, 1), 2),
            "conflicts_per_hour": round(total_conf * 3600.0 / max(total_dur, 1.0), 1) if total_dur > 0 else 0.0,
            "active_warnings_logged": sum(w.get("state") not in ("resolved", "expired") for w in warnings),
        },
        "recurrent_types": sorted(
            [{"type": k, "count": v} for k, v in type_totals.items()],
            key=lambda x: -x["count"],
        ),
        "warning_types": sorted(
            [{"type": k, "count": v} for k, v in warning_types.items()], key=lambda x: -x["count"]),
        "by_hour": [{"hour": k, **v} for k, v in sorted(by_hour.items())],
        "trend": trend_series[-TREND_LIMIT:],
        "trend_truncated": len(trend_series) > TREND_LIMIT,
        "time_basis": TIME_BASIS,
        "recent_warnings": warnings[:50],
        "statistical_caution": stat_note,
    }
