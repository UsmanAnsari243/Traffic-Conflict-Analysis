"""Signal gaps and the history split between audits and live warnings (ANA-2)."""
import pytest

from traffic_conflict.analytics.history import build_historical_summary
from traffic_conflict.analytics.signals import summarize_signal_timeline
from traffic_conflict.storage.db import record_historical_metric, upsert_warning


def test_time_between_two_signal_windows_is_unknown_not_more_of_the_first():
    timeline = [{"signal_group": "SG1", "timestamp_s": t, "state": "red", "duration_s": 10.0} for t in (0.0, 60.0)]
    group = summarize_signal_timeline(timeline, source_mode="supplied")["signal_groups"]["SG1"]
    assert group["durations_s"]["red"] == pytest.approx(20.0)
    assert group["durations_s"]["unknown"] == pytest.approx(50.0)
    assert group["estimated_cycle_s"] == pytest.approx(60.0)


def test_history_keeps_audit_findings_and_live_warnings_apart(tmp_path):
    db = tmp_path / "h.db"
    record_historical_metric({"record_id": "r", "source_id": "j", "source_kind": "video_audit", "conflicts_total": 1,
                              "metrics": {"event_types": {"rear_end": 1}}}, db_path=db)
    upsert_warning({"warning_id": "w", "state": "resolved", "event_type": "rear_end"}, db_path=db)
    both = build_historical_summary(db_path=db)
    assert both["recurrent_types"] == [{"type": "rear_end", "count": 1}]
    assert both["warning_types"] == [{"type": "rear_end", "count": 1}]
    assert both["totals"]["active_warnings_logged"] == 0
    assert build_historical_summary(source_kind="video_audit", db_path=db)["recent_warnings"] == []
    assert build_historical_summary(start_ts="2999-01-01", db_path=db)["recent_warnings"] == []
