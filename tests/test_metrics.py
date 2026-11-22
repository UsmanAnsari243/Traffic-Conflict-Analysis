import numpy as np
import pandas as pd

from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.metrics.pet import pet
from traffic_conflict.metrics.ttc import (collision_probability_2d, drac_2d, mttc_2d,
                                          time_to_collision, ttc_2d, ttc_obb_2d)


def test_ttc_closing():
    assert time_to_collision(20.0, 10.0) == 2.0


def test_ttc_not_closing():
    assert time_to_collision(20.0, 0.0) == float("inf")


def test_ttc_2d_head_on():
    # B is 20 m ahead, both driving at each other at 5 m/s -> gap closes at 10 m/s to 2.5 m
    assert np.isclose(ttc_2d(20, 0, -10, 0), 1.75)


def test_ttc_2d_side_by_side_never_collides():
    # B is 3.5 m to the side (next lane) and slightly faster: never within 2.5 m
    assert np.isinf(ttc_2d(0, 3.5, 2, 0))


def _car(tid, x0, y0, vx, vy, n=40):
    t = np.arange(n) * 0.1
    return pd.DataFrame({"scene_id": "s", "frame": np.arange(n), "t": t, "track_id": tid,
                         "x": x0 + vx * t, "y": y0 + vy * t, "vx": vx, "vy": vy,
                         "speed": np.hypot(vx, vy), "accel": 0.0, "heading": np.arctan2(vy, vx)})


def test_pet_crossing():
    # A crosses the origin at t=1.0 s, B crosses it at t=2.0 s -> PET = 1 s
    a, b = _car(1, -10, 0, 10, 0), _car(2, 0, -20, 0, 10)
    assert abs(pet(a, b, zone_radius=0.6) - 1.0) < 0.11


def test_build_pairs_rear_end_geometry():
    traj = pd.concat([_car(1, 0, 0, 15, 0), _car(2, 10, 0, 5, 0)])   # fast car behind a slow one
    p = build_pairs(traj)
    first = p.iloc[0]
    assert np.isclose(first.closing_speed, 10) and np.isclose(first.lon, 10)
    assert np.isclose(first.ttc, (10 - 2.5) / 10) and first.heading_diff < 1
    assert np.isfinite(first.ttc_obb) and first.drac > 0 and 0 < first.collision_prob <= 1.0


def test_build_pairs_opposing_lanes_do_not_false_alarm():
    """Two cars passing each other in opposite 6 m separated lanes are NOT on a collision course."""
    a = _car(1, -20, 0.0, 15.0, 0.0, n=10)
    b = _car(2, 20, 6.0, -15.0, 0.0, n=10)
    p = build_pairs(pd.concat([a, b]))
    assert np.isinf(p["ttc"]).all()
    assert np.isinf(p["ttc_2d"]).all()
    assert np.isinf(p["ttc_obb"]).all()
    assert (p["drac"] == 0.0).all()


def test_sota_metrics_obb_mttc_drac_prob():
    # Adjacent 3.2 m lane overtake does not overlap as OBB
    assert np.isinf(ttc_obb_2d(5.0, 3.2, -5.0, 0.0, 0.0, 0.0))
    # In-lane closing triggers finite OBB-TTC, positive DRAC, and MTTC
    assert np.isclose(ttc_obb_2d(10.0, 0.0, -10.0, 0.0, 0.0, 0.0), (10.0 - 4.5) / 10.0)
    assert np.isclose(drac_2d(12.5, 10.0, 1.0, 0.0, radius=2.5), 5.0)
    assert mttc_2d(12.5, 10.0, 2.0, 1.0, 0.0, radius=2.5) < 1.0
    assert collision_probability_2d(1.0, 0.0, 1.0, 10.0) > collision_probability_2d(np.inf, 6.0, 1.0, 10.0)


def test_build_pairs_class_aware_vru_radius():
    def _agent(tid, cls, x0, y0, vx, vy, n=10):
        df = _car(tid, x0, y0, vx, vy, n=n)
        df["cls"] = cls
        return df

    # Two pedestrians passing 1.6 m apart laterally must NOT false-alarm (radius ~ 0.75 m, not 2.5 m)
    peds = pd.concat([_agent(1, "person", 0.0, 0.0, 1.4, 0.0), _agent(2, "person", 10.0, 1.6, -1.4, 0.0)])
    p_ped = build_pairs(peds)
    assert np.allclose(p_ped["collision_radius"], 0.75)
    assert np.isinf(p_ped["ttc"]).all()
    assert np.isinf(p_ped["ttc_2d"]).all()

    # Person + car gets tighter radius (1.38 m) than car + car (2.07 m)
    ped_car = pd.concat([_agent(1, "car", 0.0, 0.0, 10.0, 0.0), _agent(2, "person", 10.0, 0.0, 0.0, 0.0)])
    cars = pd.concat([_agent(1, "car", 0.0, 0.0, 10.0, 0.0), _agent(2, "car", 10.0, 0.0, 0.0, 0.0)])
    assert np.isclose(build_pairs(ped_car).iloc[0]["collision_radius"], 1.38)
    assert np.isclose(build_pairs(cars).iloc[0]["collision_radius"], 2.07)


def test_pet_filters_static_parked_cars():
    # Two parked cars sitting 1.0 m apart must return inf (never dynamically crossing)
    parked_a = _car(1, 0.0, 0.0, 0.0, 0.0, n=30)
    parked_b = _car(2, 0.0, 1.0, 0.0, 0.0, n=30)
    assert np.isinf(pet(parked_a, parked_b, zone_radius=1.5))

    # Passing car adjacent to a parked car is not a sequential path crossing -> inf
    moving = _car(3, -10.0, 0.8, 10.0, 0.0, n=30)
    assert np.isinf(pet(moving, parked_a, zone_radius=1.5))
