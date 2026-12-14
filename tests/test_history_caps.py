"""N-H-17: history totals cover every stored session, shortened lists say so, and the hour buckets name their clock."""

from traffic_conflict.analytics.history import build_historical_summary
from traffic_conflict.storage import db


def test_totals_are_not_silently_capped(tmp_path):
    dbp = tmp_path / "t.db"
    for i in range(501):
        db.record_historical_metric({"record_id": f"r{i}", "source_id": f"s{i}", "duration_s": 1.0,
                                     "conflicts_total": 1, "recorded_at": "2026-12-14T09:00:00Z"}, db_path=dbp)
    for i in range(301):
        db.upsert_warning({"warning_id": f"w{i}", "event_type": "x"}, db_path=dbp)
    out = build_historical_summary(db_path=dbp)
    assert out["totals"]["sessions"] == 501 and out["totals"]["total_conflicts"] == 501
    assert out["totals"]["active_warnings_logged"] == 301
    assert len(out["trend"]) == 500 and out["trend_truncated"] is True and len(out["recent_warnings"]) == 50
    assert out["by_hour"][0]["records"] == 501
    assert out["time_basis"] == "UTC time of analysis, not the time of day in the footage"
