import numpy as np
import pandas as pd

from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.metrics.pet import pet
from traffic_conflict.metrics.ttc import time_to_collision, ttc_2d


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
