"""A what-if vehicle must move the way its reported speed says it moves."""
import numpy as np
import pandas as pd
import pytest

from traffic_conflict.counterfactual.interventions import (
    compare,
    delay,
    simulate_follower_wave,
    slow_down,
)
from traffic_conflict.metrics.pairs import build_pairs


def _traj(speed=10.0, n=80, tid=1, x0=0.0, y=0.0):
    t = np.arange(n) * 0.1
    return pd.DataFrame({"scene_id": "s", "frame": np.arange(n), "t": t, "track_id": tid, "cls": "car",
                         "x": x0 + speed * t, "y": y, "vx": speed, "vy": 0.0, "speed": speed,
                         "accel": 0.0, "heading": 0.0})


@pytest.mark.parametrize("factor,speed", [(0.8, 10.0), (0.05, 30.0)])
def test_a_slowed_vehicle_never_gets_ahead_or_moves_faster_than_it_says(factor, speed):
    before = _traj(speed=speed)
    out = slow_down(before, track_id=1, t0=5.0, factor=factor)
    assert (out.x <= before.x + 1e-9).all()
    step_speed = np.diff(out.x) / np.diff(out.t)
    assert np.allclose(step_speed, (out.speed[:-1].to_numpy() + out.speed[1:].to_numpy()) / 2, atol=0.15)
    assert out.accel.min() >= -6.0 - 1e-6


def test_the_slowdown_distance_matches_the_hand_calculation():
    # 10 m/s slowed to 5 m/s over the 1 s before t0 = 2 s: 10 m by t = 1, 7.5 m in the ramp, then 5 m/s
    out = slow_down(_traj(), track_id=1, t0=2.0, factor=0.5).set_index(_traj().t.round(1))
    assert out.loc[2.0, "x"] == pytest.approx(17.5)
    assert out.loc[4.0, "x"] == pytest.approx(27.5)


@pytest.mark.parametrize("seconds", [1.0, 3.0, 5.0])
def test_a_delayed_vehicle_never_drives_backwards_or_brakes_too_hard(seconds):
    out = delay(_traj(n=300), track_id=1, t0=1.0, seconds=seconds)
    assert np.diff(out.x).min() >= -1e-9
    assert out.speed.min() >= -1e-9 and out.accel.min() >= -6.0 - 1e-6
    assert out.x.iloc[-1] == pytest.approx(10.0 * (29.9 - seconds), abs=1e-6)


def test_the_follower_is_reported_to_brake_as_hard_as_it_does():
    traj = pd.concat([_traj(speed=4.0, tid=2, x0=30.0), _traj(speed=20.0, tid=3, x0=10.0)], ignore_index=True)
    mod, meta = simulate_follower_wave(traj, 2, 1.0)
    assert meta["affected_followers"] == [3]
    assert -mod[mod.track_id == 3].accel.min() == pytest.approx(meta["shockwave_max_decel_mps2"], abs=0.01)
    assert meta["simulation_fidelity"] == "headway_follower_reaction"


def test_doing_nothing_leaves_the_risk_of_the_event_as_it_was():
    # five other road users more than 50 m away count towards the frame's density
    far = [_traj(speed=5.0, tid=10 + k, x0=200.0 + 4 * k, y=3.0) for k in range(5)]
    traj = pd.concat([_traj(speed=12.0, tid=1), _traj(speed=6.0, tid=2, x0=25.0), *far], ignore_index=True)
    ev = pd.Series({"event_id": "e", "scene_id": "s", "pair_id": "1_2", "track_id_a": 1, "track_id_b": 2,
                    "speed_a": 12.0, "speed_b": 6.0, "t_start": 3.0, "t_end": 4.0})

    def score_fn(tj):
        p = build_pairs(tj, max_dist=500.0)
        p["risk"] = p["density"].astype(float)
        return p

    full = score_fn(traj)
    res = compare(traj, ev, lambda tj, tid, t0: tj, score_fn, model_follower_wave=False)
    assert res["risk_before"] == full[full.pair_id == "1_2"].risk.max()


def test_a_track_that_begins_when_the_slowdown_is_due_starts_already_slowed():
    out = slow_down(_traj(), track_id=1, t0=0.0, factor=0.5)
    assert np.allclose(out.speed, 5.0) and np.allclose(out.x, 5.0 * out.t)
