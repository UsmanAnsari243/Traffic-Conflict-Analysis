"""The audit list carries the counts the Compare page shows (B-04)."""
import json

from traffic_conflict.server import api_server


def test_the_audit_list_reports_risk_counts_and_road_users(tmp_path, monkeypatch):
    out = tmp_path / "outputs" / "j1"
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps({
        "job_id": "j1", "total_conflicts": 3, "vehicles_analyzed": 5, "overall_rating": "HIGH",
        "events": [{"risk_level": "HIGH"}, {"risk_level": "MEDIUM"}, {"risk_level": "LOW"}]}), encoding="utf-8")
    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    monkeypatch.setattr(api_server, "JOBS", {})
    row = api_server._list_recent_jobs()[0]
    assert (row["vehicles_analyzed"], row["high_risk_conflicts"], row["medium_risk_conflicts"]) == (5, 1, 1)
