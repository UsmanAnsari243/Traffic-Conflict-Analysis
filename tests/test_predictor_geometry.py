"""Short-horizon predictor (N-A2-8): lane following, the current gap, and where the host vehicle is."""
import numpy as np
import pytest

from traffic_conflict.trajectory.predictor import (
    predict_pair_interaction,
    predict_single_trajectory,
)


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
    assert out["score_semantics"] == "gaussian_clearance_encroachment_heuristic"
    assert 0.0 <= out["encroachment_score"] <= 1.0
    assert out["predicted_conflict_prob"] == out["encroachment_score"]


@pytest.mark.parametrize(
    "bad_state",
    [
        {"vx": 5.0, "vy": 0.0},
        {"x": None, "y": 1.0, "vx": 5.0, "vy": 0.0},
        {"x": float("nan"), "y": 1.0, "vx": 5.0, "vy": 0.0},
        {"x": 1.0, "y": float("inf"), "vx": 5.0, "vy": 0.0},
    ],
)
def test_missing_or_non_finite_coordinates_are_refused(bad_state):
    single = predict_single_trajectory(bad_state)
    assert single["is_prediction"] is False
    assert single["points"] == []

    pair = predict_pair_interaction(bad_state, _car(5.0, 0.0, 0.0, 0.0))
    assert pair["is_prediction"] is False
    assert pair["min_predicted_dist_m"] is None
    assert pair["t_min_dist_s"] is None
    assert pair["predicted_locus_xy"] is None
    assert pair["combined_sigma_m"] is None
    assert pair["encroachment_score"] is None
    assert pair["predicted_conflict_prob"] is None
    assert pair["score_semantics"] == "unavailable_missing_coordinates"
