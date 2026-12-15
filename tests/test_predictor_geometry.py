"""Short-horizon predictor (N-A2-8): lane following, the current gap, and where the host vehicle is."""
import numpy as np
import pytest

from traffic_conflict.trajectory.predictor import predict_pair_interaction, predict_single_trajectory


def _car(x, y, vx, vy):
    return {"x": x, "y": y, "vx": vx, "vy": vy, "speed": float(np.hypot(vx, vy)), "heading": float(np.arctan2(vy, vx))}


def test_following_a_straight_lane_never_turns_the_vehicle_back():
    lane = [np.array([[float(x), 0.0] for x in range(0, 101, 2)])]
    out = predict_single_trajectory(_car(0.0, 1.0, 15.0, 0.0), horizon_s=3.0, mode="lane_constrained", lane_polylines=lane)
    xs = [p["x"] for p in out["points"]]
    assert np.all(np.diff(xs) > 0) and abs(out["points"][-1]["y"]) < 1.0


def test_the_smallest_predicted_gap_includes_the_gap_now():
    out = predict_pair_interaction(_car(0.0, 0.0, -5.0, 0.0), _car(2.5, 0.0, 5.0, 0.0))
    assert out["min_predicted_dist_m"] == pytest.approx(2.5) and out["t_min_dist_s"] == 0.0
