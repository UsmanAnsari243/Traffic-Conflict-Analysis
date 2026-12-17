"""Each analytics number has to mean what its label says."""
import pandas as pd
import pytest

from traffic_conflict.analytics.intersection import (
    analyze_queues_and_congestion,
    build_movement_conflict_matrix,
    compare_intersection_reports,
)
from traffic_conflict.analytics.signals import analyze_signal_safety
from traffic_conflict.analytics.traffic_stats import (
    _parked_track_keys,
    _prepare_trajectories,
    _track_mode_classes,
    compute_traffic_analytics,
)


def _track(tid, cls, x0, y0, vx, n, t0=0.0, dt=0.1):
    return [{"scene_id": "s", "frame": round((t0 + i * dt) / dt), "t": round(t0 + i * dt, 2), "track_id": tid,
             "cls": cls, "x": x0 + vx * i * dt, "y": y0, "vx": vx, "vy": 0.0, "speed": abs(vx), "accel": 0.0,
             "heading": 0.0} for i in range(n)]


def _queues(rows, cfg=None):
    _, non_ego, _ = _prepare_trajectories(pd.DataFrame(rows))
    return analyze_queues_and_congestion(non_ego, _parked_track_keys(non_ego), _track_mode_classes(non_ego), cfg)


def _violations(rows, **kw):
    return compute_traffic_analytics(pd.DataFrame(rows), **kw)["compliance_violations"]


def test_without_a_crosswalk_nobody_is_accused_of_not_yielding_at_one():
    rows = _track(1, "person", 15.0, 1.0, 0.0, 5) + _track(2, "car", 0.0, 0.0, 10.0, 5)
    cv = _violations(rows)
    assert cv["counts"]["crosswalk_non_yield"] is None and cv["counts"]["vru_non_yield"] == 1
    here = [[(10, -3), (20, -3), (20, 3), (10, 3)]]
    away = [[(100, -3), (110, -3), (110, 3), (100, 3)]]
    assert _violations(rows, crosswalks=here)["counts"]["crosswalk_non_yield"] == 1
    assert _violations(rows, crosswalks=away)["counts"]["crosswalk_non_yield"] == 0


def test_flow_is_vehicles_arriving_not_vehicles_still_there():
    # one vehicle in view for the whole 100 s is 36 per hour, in one bin and nowhere else
    res = compute_traffic_analytics(pd.DataFrame(_track(1, "car", 0.0, 0.0, 2.0, 1001)))
    flows = [p["flow_vph"] for p in res["time_series"]]
    assert res["volume_and_mix"]["hourly_flow_rate"] == pytest.approx(36.0)
    assert sum(f > 0 for f in flows) == 1
    assert sum(flows) / len(flows) == pytest.approx(36.0)


def test_each_road_user_counts_once_in_the_speed_figures():
    rows = _track(1, "car", 0.0, 0.0, 5.0, 100) + _track(2, "car", 0.0, 4.0, 15.0, 10)
    spd = compute_traffic_analytics(pd.DataFrame(rows))["speeds_kmh"]
    assert spd["mean"] == pytest.approx(36.0) and sum(b["count"] for b in spd["histogram"]) == 2


def test_queue_is_the_vehicles_standing_together_not_every_slow_one_in_the_scene():
    far_apart = [r for i in range(4) for r in _track(i + 1, "car", 150.0 * i, 0.0, 0.5, 20)]
    q = _queues(far_apart)
    assert q["max_queue_vehicles"] == 1
    assert q["crosswalk_blockage_events"] is None and q["queue_spillback_events"] is None


def test_dwell_is_one_unbroken_stay():
    # slow in the box for 1 s, away for 8 s, slow again for 1 s: never 2 s in one go
    rows = _track(1, "car", 0.0, 0.0, 0.5, 11) + _track(1, "car", 0.0, 0.0, 0.5, 11, t0=9.0)
    q = _queues(rows, {"conflict_zones": [[(-5, -5), (5, -5), (5, 5), (-5, 5)]]})
    assert q["queue_spillback_events"] == 0


def test_one_rule_for_high_risk_everywhere():
    events = pd.DataFrame([{"track_id_a": 1, "track_id_b": 2, "risk_peak": 75.0, "risk_level": "medium"}])
    moves = {("s", i): {"movement_label": "north to south"} for i in (1, 2)}
    matrix = build_movement_conflict_matrix(events, moves)
    assert [p["high_risk"] for p in matrix["pairs"]] == [0]


LINE = [{"name": "stop", "p1": [5, -5], "p2": [5, 5], "signal_group": "SG1"}]


@pytest.mark.parametrize("timeline", [
    [{"signal_group": "OTHER", "timestamp_s": 0.0, "state": "red", "confidence": 0.9, "duration_s": 30}],
    [{"signal_group": "SG1", "timestamp_s": 60.0, "state": "red", "confidence": 0.9, "duration_s": 5}],
    [],
])
def test_a_crossing_nobody_could_judge_is_not_reported_as_zero_red_entries(timeline):
    out = analyze_signal_safety(pd.DataFrame(_track(1, "car", 0.0, 0.0, 10.0, 20)), timeline, LINE)
    assert out["potential_red_light_entries"] is None


def test_hourly_flow_is_per_hour_of_footage_not_of_the_time_something_was_tracked():
    rows = _track(1, "car", 0.0, 0.0, 10.0, 61)                        # tracked for 6 s of a 60 s video
    vm = compute_traffic_analytics(pd.DataFrame(rows), duration_s=60.0)["volume_and_mix"]
    assert vm["hourly_flow_rate"] == pytest.approx(60.0) and vm["observation_duration_s"] == 60.0


def test_a_timeline_entry_without_a_confidence_is_taken_as_supplied():
    timeline = [{"signal_group": "SG1", "timestamp_s": 0.0, "state": "red", "duration_s": 30}]
    out = analyze_signal_safety(pd.DataFrame(_track(1, "car", 0.0, 0.0, 10.0, 20)), timeline, LINE)
    assert out["potential_red_light_entries"] == 1


def test_periods_that_cannot_be_compared_say_why():
    short = {"duration_s": 20.0}
    out = compare_intersection_reports(short, short)
    assert out["comparable_exposure"] is False and "60 s" in out["caveat"]
