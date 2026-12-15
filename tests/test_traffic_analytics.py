"""Comprehensive tests for the Section 4B SOTA Traffic Analytics Engine."""
import json
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from traffic_conflict.analytics import compute_traffic_analytics
from traffic_conflict.utils.io import TRAJ_COLUMNS


def _make_track(
    track_id: int,
    cls: str,
    x0: float,
    y0: float,
    vx: float,
    vy: float,
    n_frames: int = 20,
    dt: float = 0.1,
    t0: float = 0.0,
    accel: float = 0.0,
    scene_id: str = "scene_1",
    source: str = "video",
) -> list[dict[str, Any]]:
    speed = float(math.hypot(vx, vy))
    heading = float(math.atan2(vy, vx)) if speed > 1e-6 else 0.0
    rows = []
    for k in range(n_frames):
        t = round(t0 + k * dt, 4)
        rows.append({
            "scene_id": scene_id,
            "source": source,
            "frame": int(round(t / dt)),
            "t": t,
            "track_id": track_id,
            "cls": cls,
            "x": x0 + vx * (k * dt),
            "y": y0 + vy * (k * dt),
            "vx": vx,
            "vy": vy,
            "speed": speed,
            "accel": accel,
            "heading": heading,
            "u": 100.0 + k,
            "v": 200.0 + k,
        })
    return rows


def _assert_strict_json_native(obj: Any) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str)
            _assert_strict_json_native(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_strict_json_native(item)
    elif isinstance(obj, float):
        assert math.isfinite(obj)
    elif isinstance(obj, (int, bool, str)) or obj is None:
        pass
    else:
        pytest.fail(f"Non-native JSON type found: {type(obj)} ({obj!r})")
    assert not isinstance(obj, np.generic)


def test_volume_and_mix_excludes_ego_and_extrapolates_flow():
    rows = []
    rows += _make_track(0, "ego_vehicle", 0, 0, 20.0, 0.0, n_frames=101, dt=0.1)  # 0.0..10.0s
    rows += _make_track(1, "car", 10, 0, 10.0, 0.0, n_frames=101, dt=0.1)
    rows += _make_track(2, "car", 30, 0, 10.0, 0.0, n_frames=50, dt=0.1)
    rows += _make_track(3, "truck", 50, 0, 8.0, 0.0, n_frames=50, dt=0.1)
    rows += _make_track(4, "person", 15, 4, 0.0, -1.2, n_frames=50, dt=0.1)
    rows += _make_track(5, "bicycle", 20, 4, 4.0, 0.0, n_frames=50, dt=0.1)
    rows += _make_track(6, "motorcycle", 25, 0, 12.0, 0.0, n_frames=50, dt=0.1)

    res = compute_traffic_analytics(pd.DataFrame(rows))
    vm = res["volume_and_mix"]
    assert vm["total_road_users"] == 6
    assert vm["motorized_count"] == 3
    assert vm["vru_count"] == 3
    assert vm["by_class"] == {
        "car": 2,
        "bicycle": 1,
        "motorcycle": 1,
        "person": 1,
        "truck": 1,
    }
    assert vm["share_pct"]["car"] == 33.3
    assert vm["observation_duration_s"] == 10.0
    assert vm["hourly_flow_rate"] == pytest.approx(4 * 360.0, abs=0.2)     # two cars, truck, motorcycle
    assert vm["flow_reliable"] is False

    # 60s observation marks flow_reliable=True
    rows_60 = _make_track(1, "car", 0, 0, 10.0, 0.0, n_frames=601, dt=0.1)
    res_60 = compute_traffic_analytics(pd.DataFrame(rows_60))
    assert res_60["volume_and_mix"]["observation_duration_s"] == 60.0
    assert res_60["volume_and_mix"]["flow_reliable"] is True
    assert res_60["volume_and_mix"]["hourly_flow_rate"] == 60.0


def test_speeds_kmh_excludes_parked_and_ego_computes_v85_and_speeding():
    rows = []
    # Ego speeding at 120 km/h (33.33 m/s) -> must NOT affect external speed metrics
    rows += _make_track(0, "ego_vehicle", 0, 0, 33.33, 0.0, n_frames=20)
    # Two parked vehicles (< 0.3 m/s) -> counted in parked_count, excluded from percentiles
    rows += _make_track(1, "car", 5, -3, 0.0, 0.0, n_frames=20)
    rows += _make_track(2, "car", 12, -3, 0.2, 0.0, n_frames=20)
    # Two flowing vehicles: 10 m/s (36 km/h) and 20 m/s (72 km/h)
    rows += _make_track(3, "car", 0, 0, 10.0, 0.0, n_frames=20)
    rows += _make_track(4, "car", 0, 3.5, 20.0, 0.0, n_frames=20)

    res = compute_traffic_analytics(pd.DataFrame(rows), speed_limit_kmh=50.0)
    sp = res["speeds_kmh"]
    assert sp["parked_count"] == 2
    assert sp["mean"] == pytest.approx(54.0, abs=0.1)
    assert sp["median_v50"] == pytest.approx(54.0, abs=0.1)
    assert sp["p85_v85"] == pytest.approx(66.6, abs=0.1)      # 85th percentile of the two vehicles
    assert sp["max"] == pytest.approx(72.0, abs=0.1)
    assert sp["speeding_count"] == 1
    assert sp["speeding_pct"] == 50.0
    assert sp["speed_limit_kmh"] == 50.0
    assert sp["histogram"][0]["range"] == "0-20"
    assert sum(b["count"] for b in sp["histogram"]) == 2
    by_rng = {b["range"]: b["count"] for b in sp["histogram"]}
    assert by_rng["20-40"] == 1
    assert by_rng["60-80"] == 1


def test_headways_same_direction_tailgating_and_corridor_filtering():
    rows = []
    # Same lane (y=0) moving East at 10 m/s:
    # Leader #1 at x=53, Follower #2 at x=45 (gap 8m -> 0.8s < 1.0s tailgating),
    # Follower #3 at x=30 (gap 15m behind #2 -> 1.5s),
    # Follower #4 at x=0  (gap 30m behind #3 -> 3.0s).
    rows += _make_track(1, "car", 53.0, 0.0, 10.0, 0.0, n_frames=10)
    rows += _make_track(2, "car", 45.0, 0.5, 10.0, 0.0, n_frames=10)
    rows += _make_track(3, "car", 30.0, 0.0, 10.0, 0.0, n_frames=10)
    rows += _make_track(4, "car", 0.0, -0.5, 10.0, 0.0, n_frames=10)

    # Adjacent lane (y=3.5m -> |lat| >= 2.2m) & opposing vehicle (heading=pi) & slow follower (1.0 m/s)
    rows += _make_track(5, "car", 46.0, 3.5, 10.0, 0.0, n_frames=10)
    rows += _make_track(6, "car", 60.0, 0.0, -10.0, 0.0, n_frames=10)
    rows += _make_track(7, "person", -5.0, 0.0, 1.0, 0.0, n_frames=10)

    res = compute_traffic_analytics(pd.DataFrame(rows))
    hw = res["headways"]
    assert hw["following_pairs_count"] == 3
    assert hw["tailgating_events"] == 1
    assert hw["tailgating_pct"] == pytest.approx(33.3, abs=0.1)
    assert hw["median_headway_s"] == pytest.approx(1.5, abs=0.05)
    assert hw["buckets"] == {"under_1s": 10, "1_to_2s": 10, "over_2s": 10}


def test_turning_movements_virtual_tripwires_segment_intersection_and_od():
    tripwires = [
        {"name": "West", "p1": [-10.0, -6.0], "p2": [-10.0, 6.0]},
        {"name": "East", "p1": [10.0, -6.0], "p2": [10.0, 6.0]},
        {"name": "North", "p1": [-6.0, 10.0], "p2": [6.0, 10.0]},
        {"name": "South", "p1": [-6.0, -10.0], "p2": [6.0, -10.0]},
    ]
    rows = []
    # Car 1: West -> East (Through), hitting x=-10.0 EXACTLY on a step endpoint to verify no double count!
    for k, x in enumerate([-15.0, -10.0, -5.0, 5.0, 10.0, 15.0]):
        rows.append({
            "scene_id": "s1", "source": "video", "frame": k, "t": k * 0.5,
            "track_id": 1, "cls": "car", "x": x, "y": -2.0,
            "vx": 10.0, "vy": 0.0, "speed": 10.0, "accel": 0.0, "heading": 0.0, "u": 0.0, "v": 0.0,
        })
    # Truck 2: West -> North (Left turn)
    pts_left = [(-15.0, -2.0), (-5.0, -2.0), (0.0, 0.0), (2.0, 5.0), (2.0, 15.0)]
    for k, (x, y) in enumerate(pts_left):
        rows.append({
            "scene_id": "s1", "source": "video", "frame": k, "t": k * 0.5,
            "track_id": 2, "cls": "truck", "x": x, "y": y,
            "vx": 5.0 if k < 2 else 0.0, "vy": 0.0 if k < 2 else 5.0,
            "speed": 5.0, "accel": 0.0, "heading": 0.0 if k < 2 else math.pi / 2, "u": 0.0, "v": 0.0,
        })
    # Bicycle 3: South -> East (Right turn)
    pts_right = [(2.0, -15.0), (2.0, -5.0), (3.0, -1.0), (15.0, -1.0)]
    for k, (x, y) in enumerate(pts_right):
        rows.append({
            "scene_id": "s1", "source": "video", "frame": k, "t": k * 0.5,
            "track_id": 3, "cls": "bicycle", "x": x, "y": y,
            "vx": 0.0 if k < 2 else 5.0, "vy": 5.0 if k < 2 else 0.0,
            "speed": 5.0, "accel": 0.0, "heading": math.pi / 2 if k < 2 else 0.0, "u": 0.0, "v": 0.0,
        })
    # Car 4: Parallel to West gate without crossing -> 0 crossings
    rows += _make_track(4, "car", -12.0, -5.0, 0.0, 10.0, n_frames=5, scene_id="s1")

    res = compute_traffic_analytics(pd.DataFrame(rows), tripwires=tripwires)
    tm = res["turning_movements"]
    assert tm["mode"] == "virtual_tripwires"
    gc = tm["gate_counts"]
    assert gc["West"]["in"] == 2
    assert gc["West"]["out"] == 0
    assert gc["West"]["by_class"] == {"car": {"in": 1, "out": 0}, "truck": {"in": 1, "out": 0}}
    assert gc["East"]["out"] == 2
    assert gc["North"]["out"] == 1
    assert gc["South"]["in"] == 1

    od_lookup = {(r["from"], r["to"], r["movement"]): r for r in tm["od_matrix"]}
    assert od_lookup[("West", "East", "Through")]["count"] == 1
    assert od_lookup[("West", "North", "Left")]["count"] == 1
    assert od_lookup[("West", "North", "Left")]["by_class"] == {"truck": 1}
    assert od_lookup[("South", "East", "Right")]["count"] == 1
    assert od_lookup[("South", "East", "Right")]["by_class"] == {"bicycle": 1}


def test_turning_movements_auto_quadrant_and_uturn_excludes_parked():
    rows = []
    # W -> E (Through)
    rows += _make_track(1, "car", -20, -1, 10.0, 0.0, n_frames=5, dt=1.0)
    # S -> W (Left)
    for k, (x, y) in enumerate([(2, -20), (2, -5), (-5, 2), (-20, 2)]):
        rows.append({
            "scene_id": "s1", "frame": k, "t": float(k), "track_id": 2, "cls": "car",
            "x": x, "y": y, "vx": 0.0, "vy": 5.0, "speed": 5.0, "accel": 0.0, "heading": 0.0,
        })
    # N -> W (Right)
    for k, (x, y) in enumerate([(-2, 20), (-2, 5), (-8, 2), (-20, 2)]):
        rows.append({
            "scene_id": "s1", "frame": k, "t": float(k), "track_id": 3, "cls": "bus",
            "x": x, "y": y, "vx": 0.0, "vy": -5.0, "speed": 5.0, "accel": 0.0, "heading": 0.0,
        })
    # W -> W (U-Turn)
    for k, (x, y) in enumerate([(-20, -2), (-2, -2), (0, 0), (-2, 2), (-20, 2)]):
        rows.append({
            "scene_id": "s1", "frame": k, "t": float(k), "track_id": 4, "cls": "motorcycle",
            "x": x, "y": y, "vx": 5.0, "vy": 0.0, "speed": 5.0, "accel": 0.0, "heading": 0.0,
        })
    # Parked car -> must be ignored in auto_quadrant TMCs
    rows += _make_track(5, "car", -20, 10, 0.0, 0.0, n_frames=5, dt=1.0)

    res = compute_traffic_analytics(pd.DataFrame(rows))
    tm = res["turning_movements"]
    assert tm["mode"] == "auto_quadrant"
    od_lookup = {(r["from"], r["to"], r["movement"]): r for r in tm["od_matrix"]}
    assert od_lookup[("W", "E", "Through")]["count"] == 1
    assert od_lookup[("S", "W", "Left")]["count"] == 1
    assert od_lookup[("N", "W", "Right")]["count"] == 1
    assert od_lookup[("W", "W", "U-Turn")]["count"] == 1
    assert sum(r["count"] for r in tm["od_matrix"]) == 4
    assert tm["gate_counts"]["W"]["in"] == 2  # car 1 + motorcycle 4


def test_exposure_rates_normalization_and_vru_detection():
    rows = []
    for tid in range(1, 9):
        rows += _make_track(tid, "car", tid * 5.0, 0.0, 8.0, 0.0, n_frames=5)
    rows += _make_track(9, "person", 10.0, 1.0, 0.0, 1.0, n_frames=5)
    rows += _make_track(10, "bicycle", 20.0, 0.0, 4.0, 0.0, n_frames=5)
    traj = pd.DataFrame(rows)

    events = pd.DataFrame([
        {"event_id": "e1", "scene_id": "scene_1", "track_id_a": 1, "track_id_b": 2, "risk_peak": 75.0, "risk_level": "high"},
        {"event_id": "e2", "scene_id": "scene_1", "track_id_a": 3, "track_id_b": 4, "risk_peak": 40.0, "risk_level": "medium"},
        {"event_id": "e3", "scene_id": "scene_1", "track_id_a": 5, "track_id_b": 9, "risk_peak": 82.0},  # VRU via traj lookup, high via risk_peak
        {"event_id": "e4", "scene_id": "scene_1", "track_id_a": 6, "track_id_b": 10, "risk_peak": 35.0, "vru_involved": True},
    ])

    res = compute_traffic_analytics(traj, events=events)
    exp = res["exposure_rates"]
    assert exp["total_conflicts"] == 4
    assert exp["high_risk_conflicts"] == 2
    assert exp["vru_conflicts"] == 2
    assert exp["conflicts_per_1k_vehicles"] == 400.0
    assert exp["high_risk_per_1k_vehicles"] == 200.0
    assert exp["vru_conflicts_per_100_vrus"] == 100.0

    # No events -> zeros
    res_empty_ev = compute_traffic_analytics(traj, events=pd.DataFrame())
    assert res_empty_ev["exposure_rates"]["conflicts_per_1k_vehicles"] == 0.0


def test_compliance_wrong_way_and_single_car_guard():
    # Corridor y=0: 2 Eastbound cars + 1 Westbound wrong-way car in same strip
    # Adjacent opposite lane y=4: 2 Westbound cars (legitimate opposite flow)
    rows = []
    rows += _make_track(1, "car", 0.0, 0.0, 10.0, 0.0, n_frames=10)
    rows += _make_track(2, "car", 5.0, 0.3, 10.0, 0.0, n_frames=10)
    rows += _make_track(3, "car", 40.0, -0.2, -10.0, 0.0, n_frames=10)  # wrong-way!
    rows += _make_track(4, "car", 40.0, 4.0, -10.0, 0.0, n_frames=10)
    rows += _make_track(5, "car", 35.0, 4.2, -10.0, 0.0, n_frames=10)

    res = compute_traffic_analytics(pd.DataFrame(rows))
    cv = res["compliance_violations"]
    assert cv["counts"]["wrong_way"] == 1
    ww_events = [e for e in cv["events"] if e["type"] == "wrong_way"]
    assert len(ww_events) == 1
    assert ww_events[0]["track_id"] == 3

    # Anti-false-positive guard: single car vs single opposing car (< 2 same-side majority) -> 0
    rows_pair = _make_track(1, "car", 0.0, 0.0, 10.0, 0.0, n_frames=10) + _make_track(2, "car", 30.0, 0.0, -10.0, 0.0, n_frames=10)
    res_pair = compute_traffic_analytics(pd.DataFrame(rows_pair))
    assert res_pair["compliance_violations"]["counts"]["wrong_way"] == 0


def test_compliance_hard_braking_crosswalk_non_yield_and_rolling_stops():
    zone = [[10.0, -4.0], [20.0, -4.0], [20.0, 4.0], [10.0, 4.0]]
    rows = []

    # 1. Hard braking: track 1 has 3 frames <= -4.5; track 2 has only 1 frame spike <= -4.5 (ignored)
    t1 = _make_track(1, "car", -30.0, 0.0, 10.0, 0.0, n_frames=8, accel=0.0)
    for k in (2, 3, 4):
        t1[k]["accel"] = -5.4
    rows += t1

    t2 = _make_track(2, "car", -40.0, 0.0, 10.0, 0.0, n_frames=8, accel=0.0)
    t2[3]["accel"] = -6.0
    rows += t2

    # 2. Crosswalk non-yield:
    # Person #3 inside zone at (15, 0)
    rows += _make_track(3, "person", 15.0, 0.0, 0.0, 0.5, n_frames=8)
    # Person #4 far outside zone at (50, 20) -> ignored when zone_world is given
    rows += _make_track(4, "person", 50.0, 20.0, 0.0, 0.0, n_frames=8)
    # Car #5 approaching Person #3 at 10 m/s with accel=+0.2 (> -0.5) and TTC = (15-2.5)/10 = 1.25 < 3.0 -> non-yield!
    rows += _make_track(5, "car", 0.0, 0.0, 10.0, 0.0, n_frames=8, accel=0.2)
    # Car #6 approaching Person #3 while yielding (accel=-1.5 <= -0.5) -> NOT flagged
    rows += _make_track(6, "car", 0.0, 0.5, 10.0, 0.0, n_frames=8, accel=-1.5)

    # 3. Rolling stops inside zone [10, 20] x [-4, 4]:
    # Car #7 rolls through zone at 2.5 m/s -> rolling stop!
    rows += _make_track(7, "car", 12.0, 1.0, 2.5, 0.0, n_frames=8)
    # Car #8 comes to full stop (0.2 m/s) inside zone -> NOT rolling stop
    rows += _make_track(8, "car", 14.0, -1.0, 0.2, 0.0, n_frames=8)
    # Bicycle #9 moves through zone at 2.5 m/s at y=3.5 (outside Car #5 corridor) -> VRU, NOT motorized rolling stop
    rows += _make_track(9, "bicycle", 13.0, 3.5, 2.5, 0.0, n_frames=8)

    res = compute_traffic_analytics(pd.DataFrame(rows), zone_world=zone)
    cv = res["compliance_violations"]
    assert cv["counts"]["hard_braking"] == 1
    assert cv["counts"]["vru_non_yield"] == 1
    assert cv["counts"]["rolling_stops"] == 1
    by_type = {e["type"]: e for e in cv["events"]}
    assert by_type["hard_braking"]["track_id"] == 1
    assert by_type["vru_non_yield"]["track_id"] == 5
    assert by_type["vru_non_yield"]["other_track_id"] == 3
    assert by_type["rolling_stops"]["track_id"] == 7

    # Also verify vru_non_yield works without zone_world (via crossing path <= 8 m)
    no_zone_rows = (
        _make_track(10, "person", 15.0, 1.0, 0.0, 0.0, n_frames=5)
        + _make_track(11, "car", 0.0, 0.0, 10.0, 0.0, n_frames=5, accel=0.0)
    )
    res_nz = compute_traffic_analytics(pd.DataFrame(no_zone_rows), zone_world=None)
    assert res_nz["compliance_violations"]["counts"]["vru_non_yield"] == 1
    assert res_nz["compliance_violations"]["counts"]["rolling_stops"] == 0

    # Verify top-25 cap on violation events while counts retain true total
    many_hb = []
    for tid in range(1, 32):
        many_hb += _make_track(tid, "car", 0.0, float(tid * 4), 10.0, 0.0, n_frames=4, accel=-5.0)
    res_cap = compute_traffic_analytics(pd.DataFrame(many_hb))
    assert res_cap["compliance_violations"]["counts"]["hard_braking"] == 31
    assert len(res_cap["compliance_violations"]["events"]) == 25


def test_time_series_empty_ego_only_multi_scene_and_strict_json_roundtrip():
    # Empty DataFrame
    empty_res = compute_traffic_analytics(pd.DataFrame(columns=TRAJ_COLUMNS))
    _assert_strict_json_native(empty_res)
    assert json.loads(json.dumps(empty_res, allow_nan=False))["volume_and_mix"]["total_road_users"] == 0
    assert empty_res["headways"]["median_headway_s"] is None
    assert empty_res["time_series"] == []

    # Ego-only DataFrame
    ego_only = pd.DataFrame(_make_track(0, "ego_vehicle", 0, 0, 10.0, 0.0, n_frames=30))
    ego_res = compute_traffic_analytics(ego_only)
    _assert_strict_json_native(ego_res)
    assert ego_res["volume_and_mix"]["total_road_users"] == 0
    assert ego_res["speeds_kmh"]["mean"] is None
    assert len(ego_res["time_series"]) >= 1
    assert all(b["active_users"] == 0 for b in ego_res["time_series"])

    # Multi-scene batch with missing optional columns + NaN accel
    rows = (
        _make_track(1, "car", 0, 0, 10.0, 0.0, n_frames=101, dt=0.1, scene_id="s_a")
        + _make_track(1, "truck", 0, 0, 12.0, 0.0, n_frames=101, dt=0.1, scene_id="s_b")
    )
    df = pd.DataFrame(rows).drop(columns=["accel", "heading", "u", "v"])
    res = compute_traffic_analytics(df)
    _assert_strict_json_native(res)
    serialized = json.dumps(res, allow_nan=False)
    decoded = json.loads(serialized)
    assert decoded["volume_and_mix"]["total_road_users"] == 2
    assert decoded["volume_and_mix"]["observation_duration_s"] == 20.0
    assert len(decoded["time_series"]) == 10
    assert all(b["active_users"] == 2 for b in decoded["time_series"])
    assert all(b["mean_speed_kmh"] == pytest.approx(39.6, abs=0.2) for b in decoded["time_series"])

    # Single-frame trajectory (duration_s == 0.0) and queued-then-departing vehicle
    sf_rows = _make_track(1, "car", 0.0, 0.0, 12.0, 0.0, n_frames=1)
    sf_res = compute_traffic_analytics(pd.DataFrame(sf_rows))
    _assert_strict_json_native(sf_res)
    assert sf_res["volume_and_mix"]["hourly_flow_rate"] == 0.0
    assert sf_res["volume_and_mix"]["flow_reliable"] is False

    queued = _make_track(2, "car", 0.0, 0.0, 0.0, 0.0, n_frames=17) + _make_track(
        2, "car", 0.0, 0.0, 10.0, 0.0, n_frames=3, t0=1.7
    )
    q_res = compute_traffic_analytics(pd.DataFrame(queued))
    assert q_res["speeds_kmh"]["parked_count"] == 0
    assert q_res["speeds_kmh"]["mean"] == pytest.approx(36.0, abs=0.1)

    # Multi-polygon zone_world format
    multi_zone = [
        [[10.0, -4.0], [20.0, -4.0], [20.0, 4.0], [10.0, 4.0]],
        [[40.0, -4.0], [50.0, -4.0], [50.0, 4.0], [40.0, 4.0]],
    ]
    mz_rows = _make_track(3, "car", 42.0, 0.0, 2.0, 0.0, n_frames=5)
    mz_res = compute_traffic_analytics(pd.DataFrame(mz_rows), zone_world=multi_zone)
    _assert_strict_json_native(mz_res)
    assert mz_res["compliance_violations"]["counts"]["rolling_stops"] == 1


def test_unsorted_ego_track_trailing_rows_excluded():
    rows = _make_track(65, "car", 0.0, 2.0, 12.0, 0.0, n_frames=12) + _make_track(
        0, "ego_vehicle", 0.0, 0.0, 0.0, 0.0, n_frames=12
    )
    res = compute_traffic_analytics(pd.DataFrame(rows))
    _assert_strict_json_native(res)
    assert res["volume_and_mix"]["total_road_users"] == 1
    assert res["volume_and_mix"]["by_class"] == {"car": 1}
    assert res["speeds_kmh"]["parked_count"] == 0
    assert res["speeds_kmh"]["median_v50"] == pytest.approx(43.2, abs=0.2)
