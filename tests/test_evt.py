"""Unit tests for Extreme Value Theory (EVT-POT), extended SSM indicators, and server telemetry helpers."""
import numpy as np
import pandas as pd

from traffic_conflict.risk.evt import enrich_safety_indicators, evt_safety_summary
from traffic_conflict.server.api_server import (
    _build_report_dict,
)
from traffic_conflict.tracking.tracker import resolve_weights


def test_enrich_safety_indicators_computes_psd_deltav_vru():
    pairs = pd.DataFrame([
        {
            "t": 1.0, "track_id_a": 1, "track_id_b": 2,
            "cls_a": "car", "cls_b": "person",
            "distance": 5.0, "closing_speed": 15.0,
            "vx_a": 15.0, "vy_a": 0.0, "vx_b": 0.0, "vy_b": 0.0,
            "mttc": 0.4, "drac": 45.0,
        },
        {
            "t": 2.0, "track_id_a": 3, "track_id_b": 4,
            "cls_a": "car", "cls_b": "car",
            "distance": 25.0, "closing_speed": 4.0,
            "vx_a": 10.0, "vy_a": 0.0, "vx_b": 6.0, "vy_b": 0.0,
            "mttc": 6.0, "drac": 0.4,
        },
    ])
    enriched = enrich_safety_indicators(pairs)
    assert bool(enriched.loc[0, "vru_involved"]) is True
    assert bool(enriched.loc[1, "vru_involved"]) is False
    # 5m - 2.5m gap vs 15^2 / (2*3.4) = 33.1m stopping distance -> critical shortage (< 0.2)
    assert enriched.loc[0, "psd"] < 1.0
    assert enriched.loc[1, "psd"] > 2.0
    # Heavy car vs 75 kg pedestrian receives ~95% of 15 m/s = ~51 km/h impulse vs 50% for car-car
    assert enriched.loc[0, "delta_v_kmh"] > 45.0
    assert enriched.loc[1, "delta_v_kmh"] < 10.0


def test_evt_safety_summary_pot_gpd_and_short_clip():
    # >= 8 exceedances -> triggers POT-GPD fit
    pairs = pd.DataFrame([
        {"t": float(i) * 5.0, "track_id_a": 1, "track_id_b": i + 2, "distance": 6.0,
         "closing_speed": 12.0, "vx_a": 12.0, "vy_a": 0.0, "vx_b": 0.0, "vy_b": 0.0,
         "drac": 12.0, "mttc": 0.8, "cls_a": "car", "cls_b": "car"}
        for i in range(12)
    ])
    events = pd.DataFrame([
        {"track_id_a": 1, "track_id_b": i + 2, "risk_peak": 35.0 + i * 5.0}
        for i in range(12)
    ])
    summary = evt_safety_summary(pairs, events)
    # no time to collision in these rows, and twelve identical decelerations: nothing can be fitted
    assert summary["evt_method"] == "not_estimable"
    assert summary["gpd_samples"] == 0 and summary["severe_tail_rate_per_hr"] is None
    assert "same" in summary["drac_tail"]["reason"]
    assert summary["max_drac_ms2"] == 12.0
    assert summary["min_mttc_s"] == 0.8

    # Empty / minimal mock safeguard
    empty_sum = evt_safety_summary(pd.DataFrame())
    assert empty_sum["evt_method"] == "insufficient_samples"
    assert empty_sum["vru_events"] == 0


def test_report_includes_evt_timeline_and_bev_map():
    traj = pd.DataFrame([
        {"t": 0.0, "track_id": 0, "cls": "ego_vehicle", "x": 0.0, "y": 0.0},
        {"t": 1.0, "track_id": 0, "cls": "ego_vehicle", "x": 10.0, "y": 0.0},
        {"t": 0.0, "track_id": 2, "cls": "car", "x": 20.0, "y": 3.0},
        {"t": 1.0, "track_id": 2, "cls": "car", "x": 12.0, "y": 0.2},
    ])
    pairs = pd.DataFrame([
        {"t": 0.0, "track_id_a": 0, "track_id_b": 2, "risk": 20.0, "ttc": 3.5, "drac": 1.2,
         "distance": 20.2, "closing_speed": 8.0, "vx_a": 10.0, "vy_a": 0.0, "vx_b": -8.0, "vy_b": -2.8},
        {"t": 1.0, "track_id_a": 0, "track_id_b": 2, "risk": 72.0, "ttc": 0.4, "drac": 18.0,
         "distance": 2.0, "closing_speed": 18.0, "vx_a": 10.0, "vy_a": 0.0, "vx_b": -8.0, "vy_b": -2.8},
    ])
    events = pd.DataFrame([{
        "event_id": "e1", "track_id_a": 0, "track_id_b": 2, "t_peak": 1.0,
        "risk_peak": 72.0, "risk_level": "high", "min_ttc": 0.4, "mttc": 0.35, "drac": 18.0,
        "psd": 0.1, "delta_v_kmh": 32.0, "distance": 2.0, "closing_speed": 18.0,
        "x_a": 10.0, "y_a": 0.0, "x_b": 12.0, "y_b": 0.2,
        "conflict_type": "head_on", "summary": "High risk head on",
    }])
    rep = _build_report_dict("j_evt", "clip.mp4", events, pairs, traj, fps=25.0, detector="yolo26n+botsort")
    assert rep["class_breakdown"] == {"car": 1}
    assert rep["evt_metrics"]["max_drac_ms2"] == 18.0
    assert len(rep["timeline"]) == 2
    assert len(rep["bev_map"]["tracks"]) == 2
    assert len(rep["bev_map"]["pins"]) == 1
    assert rep["events"][0]["drac"] == 18.0
    assert rep["events"][0]["delta_v_kmh"] == 32.0


def test_resolve_weights_finds_yolo26():
    resolved = resolve_weights("yolo26n.pt")
    assert resolved.endswith("yolo26n.pt")


def test_deduplicate_overlapping_tracks_drops_duplicate():
    import pandas as pd

    from traffic_conflict.tracking.tracker import deduplicate_overlapping_tracks

    rows = []
    # Longer primary track (8 frames, conf 0.65) vs shorter duplicate (5 frames, conf 0.90)
    for f in range(8):
        rows.append({"scene_id": "s", "frame": f, "track_id": 1, "cls": "car", "conf": 0.65, "x1": 100.0, "y1": 100.0, "x2": 200.0, "y2": 180.0})
    for f in range(5):
        rows.append({"scene_id": "s", "frame": f, "track_id": 2, "cls": "car", "conf": 0.90, "x1": 102.0, "y1": 101.0, "x2": 202.0, "y2": 181.0})

    # Equal-length tracks resolved by higher median confidence (nested box with IoS >= 0.72 and IoU >= 0.30)
    for f in range(10, 15):
        rows.append({"scene_id": "s", "frame": f, "track_id": 10, "cls": "car", "conf": 0.85, "x1": 300.0, "y1": 100.0, "x2": 420.0, "y2": 200.0})
        rows.append({"scene_id": "s", "frame": f, "track_id": 11, "cls": "truck", "conf": 0.45, "x1": 310.0, "y1": 110.0, "x2": 395.0, "y2": 185.0})

    df = pd.DataFrame(rows)
    out = deduplicate_overlapping_tracks(df)
    kept_ids = set(out["track_id"].tolist())
    assert kept_ids == {1, 10}
    assert len(out) == 13


def test_deduplicate_overlapping_tracks_keeps_adjacent_and_single_crossover():
    import pandas as pd

    from traffic_conflict.tracking.tracker import deduplicate_overlapping_tracks

    rows = []
    for f in range(5):
        rows.append({"scene_id": "s", "frame": f, "track_id": 1, "cls": "car", "conf": 0.8, "x1": 0.0, "y1": 100.0, "x2": 100.0, "y2": 180.0})
        rows.append({"scene_id": "s", "frame": f, "track_id": 2, "cls": "car", "conf": 0.8, "x1": 150.0, "y1": 100.0, "x2": 250.0, "y2": 180.0})
    # Single-frame crossover overlap with track 1 (1 shared frame < min_shared=3)
    rows.append({"scene_id": "s", "frame": 2, "track_id": 3, "cls": "car", "conf": 0.8, "x1": 2.0, "y1": 100.0, "x2": 102.0, "y2": 180.0})

    df = pd.DataFrame(rows)
    out = deduplicate_overlapping_tracks(df)
    assert set(out["track_id"].tolist()) == {1, 2, 3}
    assert len(out) == 11


def test_evt_physical_pot_gpd_and_short_clip_guard():
    # Long 120s scene with >= 8 varied physical TTC/DRAC exceedances -> valid physical POT-GPD fit
    pairs_long = pd.DataFrame([
        {
            "t": float(i) * 10.0,
            "track_id_a": 1,
            "track_id_b": i + 2,
            "distance": 8.0 + (i % 5),
            "closing_speed": 10.0 + (i % 4),
            "ttc": 3.5 + 0.9 * np.log(1 - (i + 0.5) / 13),      # exponential tail below the threshold
            "ttc_2d": 3.5 + 0.9 * np.log(1 - (i + 0.5) / 13),
            "drac": 2.0 + 1.8 * (11 - i),
            "mttc": 0.4 + 0.2 * i,
            "vx_a": 10.0, "vy_a": 0.0, "vx_b": 0.0, "vy_b": 0.0,
            "cls_a": "car", "cls_b": "car",
        }
        for i in range(13)
    ])
    ev_long = pd.DataFrame([
        {"track_id_a": 1, "track_id_b": i + 2, "risk_peak": 40.0 + i * 3.0}
        for i in range(13)
    ])
    long_sum = evt_safety_summary(pairs_long, ev_long)
    assert long_sum["evt_method"] == "pot_gpd"
    assert long_sum["extrapolation_valid"] is True
    assert long_sum["gpd_samples"] == 13
    assert 0.0 <= long_sum["crash_prob_gpd"] <= 1.0
    assert long_sum["physical_severe_rate_per_hr"] > 0.0

    # Short 10s dashcam clip -> marked empirical_short_window, extrapolation_valid=False, rate capped
    pairs_short = pairs_long.iloc[:10].copy()
    pairs_short["t"] = np.linspace(0.0, 10.0, 10)
    short_sum = evt_safety_summary(pairs_short, ev_long.iloc[:10])
    assert short_sum["extrapolation_valid"] is False
    assert short_sum["evt_method"] == "not_estimable"
    assert short_sum["severe_tail_rate_per_hr"] is None and short_sum["crash_prob_gpd"] is None
