import numpy as np
import pandas as pd

from traffic_conflict.counterfactual.interventions import compare, delay, slow_down
from traffic_conflict.explainability.explainer import RiskExplainer
from traffic_conflict.risk.features import FEATURES
from traffic_conflict.risk.scorer import MLScorer


def _traj(speed=10.0, n=50, tid=1, y0=0.0):
    t = np.arange(n) * 0.1
    return pd.DataFrame({"scene_id": "s", "frame": np.arange(n), "t": t, "track_id": tid,
                         "x": speed * t, "y": y0, "vx": speed, "vy": 0.0, "speed": speed,
                         "accel": 0.0, "heading": 0.0})


def test_slow_down_keeps_path_and_scales_speed():
    out = slow_down(_traj(), track_id=1, t0=1.0, factor=0.5)
    late = out[out.t >= 1.0]
    assert np.allclose(late.speed, 5.0) and np.allclose(late.y, 0.0)
    assert np.isclose(out.loc[out.t.round(1) == 3.0, "x"].item(), 17.5)   # 7.5 m by t0 = 1 s, then 2 s at 5 m/s


def test_delay_lags_the_vehicle_by_the_delay_without_an_instant_stop():
    out = delay(_traj(n=120), track_id=1, t0=1.0, seconds=1.0, ramp=4.0).set_index(_traj(n=120).t.round(1))
    # once the ease-off is over, it is exactly 1 s behind where it originally was (10 m at 10 m/s)
    assert np.isclose(out.loc[8.0, "x"], 10.0 * 8.0 - 10.0, atol=0.2)
    assert np.isclose(out.loc[9.0, "speed"], 10.0, atol=0.2)            # original speed restored
    assert out.speed.min() > 4.0 and out.accel.abs().max() < 4.0         # gentle: never stops, never harsh braking


def test_explainer_names_ttc_for_ttc_driven_risk():
    rng = np.random.default_rng(0)
    f = pd.DataFrame(rng.uniform(0, 10, (400, len(FEATURES))), columns=FEATURES)
    f["label"] = (f.ttc_capped < 2).astype(int)
    scorer = MLScorer().fit(f)
    ev = f[f.label == 1].head(3).copy()
    ev["event_id"] = ["e1", "e2", "e3"]
    ev["risk_peak"], ev["risk_level"], ev["conflict_type"] = 90.0, "high", "rear_end"
    out = RiskExplainer(scorer.model).explain(ev)
    assert (out.primary_factor == "ttc_capped").all()
    assert out.summary.str.startswith("High risk 90% (rear end): short time-to-collision").all()


def test_retime_unwraps_heading_across_pi():
    from traffic_conflict.counterfactual.interventions import _retime
    tr = _traj(n=20)
    tr["heading"] = np.r_[np.full(10, np.pi - 0.05), np.full(10, -np.pi + 0.05)]
    out_traj, _, retimed, _ = _retime(tr, track_id=1, t0=0.5, tau_of_t=lambda t: t - 0.15)
    # Interpolating across +3.09 to -3.09 must stay near +-pi, NOT jump through 0
    assert np.all(np.abs(retimed["heading"]) > 2.5)


def test_compare_preserves_density_context():
    from traffic_conflict.metrics.pairs import build_pairs
    t1 = _traj(speed=12.0, n=60, tid=1, y0=0.0)
    t2 = _traj(speed=6.0, n=60, tid=2, y0=0.0)
    t2["x"] = 25.0 + 6.0 * t2["t"]
    t3 = _traj(speed=8.0, n=60, tid=3, y0=4.0)
    traj = pd.concat([t1, t2, t3], ignore_index=True)
    ev = pd.Series({"event_id": "e1", "scene_id": "s", "pair_id": "1_2",
                    "track_id_a": 1, "track_id_b": 2, "speed_a": 12.0, "speed_b": 6.0,
                    "t_start": 3.0, "t_end": 4.0})
    seen_densities = []

    def score_fn(tj):
        p = build_pairs(tj)
        seen_densities.append(float(p["density"].max()))
        p["risk"] = np.where(p["ttc_capped" if "ttc_capped" in p else "ttc"] < 2.0, 80.0, 10.0)
        return p

    res = compare(traj, ev, slow_down, score_fn, factor=0.7)
    assert seen_densities[0] > 1.0  # surrounding vehicle 3 kept in density context
    assert "reduction_pts" in res and res["risk_after"] <= res["risk_before"]
    assert res["secondary_risk_created"] is False


def test_explainer_kinematic_override_parity_and_hist_gbm():
    rng = np.random.default_rng(7)
    f = pd.DataFrame(rng.uniform(0, 10, (400, len(FEATURES))), columns=FEATURES)
    f["label"] = (f.ttc_capped < 2).astype(int)
    scorer = MLScorer(backend="hist_gbm").fit(f)
    ev = pd.DataFrame([
        {
            "event_id": "e_override",
            "ttc_capped": 6.0, "closing_speed": 10.0, "distance": 8.0, "max_decel": 0.0,
            "lateral_closing": 0.0, "rel_speed": 10.0, "heading_diff": 90.0, "speed_max": 12.0,
            "abs_lat": 0.5, "density": 1.0, "in_zone": 0,
            "ttc": 0.8, "ttc_2d": 0.8, "miss_distance": 0.4,
            "risk_model": 8.0, "risk_peak": 60.0, "risk_level": "high", "conflict_type": "crossing",
        },
        {
            "event_id": "e_normal",
            "ttc_capped": 0.9, "closing_speed": 10.0, "distance": 5.0, "max_decel": 4.0,
            "lateral_closing": 0.0, "rel_speed": 10.0, "heading_diff": 5.0, "speed_max": 12.0,
            "abs_lat": 0.1, "density": 2.0, "in_zone": 1,
            "ttc": 0.9, "ttc_2d": 0.9, "miss_distance": 0.1,
            "risk_model": 88.0, "risk_peak": 88.0, "risk_level": "high", "conflict_type": "rear_end",
        },
    ])
    out = RiskExplainer(scorer.model).explain(ev).set_index("event_id")
    assert bool(out.loc["e_override", "kinematic_override"]) is True
    assert "Kinematic safety override (TTC 0.8s < 1.5s)" in out.loc["e_override", "summary"]
    assert bool(out.loc["e_normal", "kinematic_override"]) is False


def test_compare_detects_secondary_rear_end_collision():
    from traffic_conflict.metrics.pairs import build_pairs

    # Platoon: Car 1 cruising safely at 12 m/s, 20 m behind Car 2 (also 12 m/s -> closing=0, risk=5)
    # ahead of stationary Car 3 at x=68. Slowing Car 2 defuses 2_3 but triggers a secondary rear-end on 1_2!
    t1 = _traj(speed=12.0, n=70, tid=1, y0=0.0)
    t1["x"] = -12.0 + 12.0 * t1["t"]
    t2 = _traj(speed=12.0, n=70, tid=2, y0=0.0)
    t2["x"] = 8.0 + 12.0 * t2["t"]
    t3 = _traj(speed=0.0, n=70, tid=3, y0=0.0)
    t3["x"] = 68.0
    traj = pd.concat([t1, t2, t3], ignore_index=True)

    # Event is 2_3; slowing Car 2 (primary actor) reduces 2_3 risk, while Car 1 closes into Car 2!
    ev = pd.Series({
        "event_id": "e_platoon", "scene_id": "s", "pair_id": "2_3",
        "track_id_a": 2, "track_id_b": 3, "speed_a": 12.0, "speed_b": 0.0,
        "t_start": 3.5, "t_end": 5.0,
    })

    def score_fn(tj):
        p = build_pairs(tj)
        p["risk"] = np.where(p["ttc"] < 2.2, 85.0, np.where(p["ttc"] < 3.5, 45.0, 5.0))
        return p

    res = compare(traj, ev, slow_down, score_fn, factor=0.5)
    assert res["vehicle"] == 2
    assert res["secondary_risk_created"] is True
    assert res["max_secondary_risk"] >= 30.0


def test_explainer_discloses_a_capped_score_and_tolerates_a_missing_level():
    rng = np.random.default_rng(1)
    f = pd.DataFrame(rng.uniform(0, 10, (300, len(FEATURES))), columns=FEATURES)
    f["label"] = (f.ttc_capped < 2).astype(int)
    scorer = MLScorer().fit(f)
    ev = f.head(1).copy()
    ev["event_id"], ev["conflict_type"], ev["risk_level"] = ["e1"], "crossing", np.nan
    ev["risk_model"], ev["risk_peak"] = 90.0, 25.0
    summary = RiskExplainer(scorer.model).explain(ev).summary.iloc[0]
    assert "capped by kinematic rules" in summary and summary.startswith("Low risk 25%")
