"""Config loading, event filtering, per-event PET, multi-junction zones, SUMO ground-truth labels, event-level scoring."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.metrics import alert_episodes, event_eval
from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.metrics.pet import event_pets
from traffic_conflict.risk.events import extract_events
from traffic_conflict.risk.features import add_features
from traffic_conflict.risk.ground_truth import add_ssm_label
from traffic_conflict.utils.config import cfg, get, scenes_for


def _car(tid, x0, y0, vx, vy, n=60):
    t = np.arange(n) * 0.1
    return pd.DataFrame({"scene_id": "s", "frame": np.arange(n), "t": t, "track_id": tid,
                         "x": x0 + vx * t, "y": y0 + vy * t, "vx": vx, "vy": vy,
                         "speed": np.hypot(vx, vy), "accel": 0.0, "heading": np.arctan2(vy, vx)})


def test_config_values_and_splits():
    assert get("risk", "baseline", "ttc_threshold_s") == 1.5
    assert get("risk", "no_such_key", default=7) == 7
    assert "demo_seeds" not in cfg("splits")
    train, val, test = scenes_for("train"), scenes_for("val"), scenes_for("test")
    assert "near_miss_s3" in test
    assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test))


def test_min_steps_drops_one_frame_spikes():
    f = pd.DataFrame({"scene_id": "s", "pair_id": "1_2", "t": [1.0, 1.1, 1.2, 3.0], "risk": [70, 95, 80, 99],
                      "ttc": 1.0, "heading_diff": 5, "abs_lat": 0.2, "lateral_closing": 0.0})
    assert len(extract_events(f, threshold=60)) == 2
    ev = extract_events(f, threshold=60, min_steps=3)
    assert len(ev) == 1 and ev.iloc[0].n_steps == 3


def test_event_pet_uses_the_window_around_the_event():
    a, b = _car(1, -10, 0, 10, 0), _car(2, 0, -20, 0, 10)              # B reaches the crossing 1 s after A
    traj = pd.concat([a, b])
    ev = pd.DataFrame({"scene_id": "s", "track_id_a": 1, "track_id_b": 2, "t_start": 1.0, "t_end": 2.0}, index=[0])
    assert abs(event_pets(traj, ev, zone_radius=0.6, window_s=3.0).iloc[0] - 1.0) < 0.11


def test_zone_accepts_several_junction_polygons():
    sq = lambda cx: [(cx - 5, -5), (cx + 5, -5), (cx + 5, 5), (cx - 5, 5)]
    p = pd.DataFrame({"x_a": [0, 100, 50], "x_b": [0, 100, 50], "y_a": 0.0, "y_b": 0.0, "ttc": 5.0, "lat": 0.0,
                      "speed_a": 1.0, "speed_b": 1.0})
    assert list(add_features(p, [sq(0), sq(100)]).in_zone) == [1, 1, 0]
    assert list(add_features(p, sq(0)).in_zone) == [1, 0, 0]            # a single polygon still works


def test_diverging_pair_has_no_lateral_closing():
    # B is 3 m to A's left and drifting further left: the sideways gap grows, so it is not a cut-in
    a = _car(1, 0, 0, 10, 0)
    b = _car(2, 5, 3, 10, 1.0)
    assert (build_pairs(pd.concat([a, b])).lateral_closing == 0).all()


def test_ssm_label_marks_the_two_seconds_before_the_critical_moment():
    f = pd.DataFrame({"scene_id": "s", "pair_id": "1_2", "t": np.round(np.arange(0, 6, 0.5), 1)})
    gt = pd.DataFrame({"scene_id": "s", "pair_id": "1_2", "t_crit": [4.0]})
    lab = add_ssm_label(f, gt, horizon_s=2.0).set_index("t").label_ssm
    assert list(lab[lab == 1].index) == [2.0, 2.5, 3.0, 3.5]            # strictly before t_crit, within 2 s


def test_event_eval_recall_lead_time_and_false_alarms():
    t = np.round(np.arange(0, 10, 0.1), 1)
    f = pd.DataFrame({"scene_id": "s", "pair_id": "1_2", "t": t})
    gt = pd.DataFrame({"scene_id": "s", "pair_id": ["1_2"], "t_crit": [8.0]})
    alert = (f.t >= 6.5) & (f.t <= 7.5)                                  # warns 1.5 s ahead, then stops
    r = event_eval(f, alert, gt, minutes=1.0, lookback_s=5.0)
    assert r["caught"] == 1 and abs(r["median_lead_s"] - 1.5) < 1e-6 and r["false_alarms_per_min"] == 0
    wrong = (f.t >= 1.0) & (f.t <= 2.0)                                  # alert far from any conflict
    r2 = event_eval(f, wrong, gt, minutes=1.0, lookback_s=5.0)
    assert r2["caught"] == 0 and r2["false_alarms_per_min"] == 1.0
    assert len(alert_episodes(f, alert)) == 1


def test_minimum_slowdown_finds_the_smallest_cut_that_defuses_the_event():
    from traffic_conflict.counterfactual.interventions import minimum_slowdown
    traj = _car(1, 0, 0, 10, 0)
    traj["speed"] = 10.0

    def score_fn(tj):                      # fake scorer: risk grows with vehicle 1's speed, 100 at 10 m/s
        a = tj[tj.track_id == 1]
        return pd.DataFrame({"pair_id": "1_2", "risk": 100 * a.speed / 10.0})

    ev = pd.Series({"event_id": "e", "track_id_a": 1, "track_id_b": 2, "speed_a": 10.0, "speed_b": 0.0,
                    "scene_id": "s", "pair_id": "1_2", "t_start": 2.0, "t_end": 3.0})
    traj["scene_id"] = "s"
    r = minimum_slowdown(traj, ev, score_fn, target=76)       # needs speed < 7.6 -> a 25% cut is the first 5% step
    assert r["min_slowdown_pct"] == 25 and r["risk_after"] < 76
    assert np.isnan(minimum_slowdown(traj, ev, score_fn, target=1)["min_slowdown_pct"])
