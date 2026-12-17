"""A participant's motion relative to the camera must not decide how it relates to its partner."""
import pandas as pd
import pytest

from traffic_conflict.classification.conflict_types import classify


def _pair(**over):
    row = {"a": 1, "b": 2, "risk": 80.0, "heading_diff": 90.0, "abs_lat": 3.0, "lateral_closing": 0.0, "speed_a": 8.0, "speed_b": 8.0,
               "motion_regime_a": "moving_general", "motion_regime_b": "moving_general"}
    row.update(over)
    return classify(pd.DataFrame([row])).iloc[0]


@pytest.mark.parametrize("regime", ["same_speed_lead", "slower_lead", "faster_lead"])
def test_a_crossing_pair_is_crossing_even_if_one_of_them_leads_the_camera(regime):
    assert _pair(motion_regime_a=regime) == "crossing"


def test_an_oncoming_pair_is_head_on_even_if_one_of_them_leads_the_camera():
    assert _pair(motion_regime_a="faster_lead", heading_diff=170.0) == "head_on"


def test_a_momentarily_stopped_vehicle_off_the_lane_can_still_be_crossed():
    assert _pair(motion_regime_a="stationary_world", speed_a=0.2, abs_lat=3.0) == "crossing"


def test_a_stationary_heading_never_makes_a_head_on():
    assert _pair(motion_regime_a="stationary_world", speed_a=0.2, heading_diff=170.0) != "head_on"


def test_a_stopped_vehicle_in_the_lane_is_a_rear_end():
    assert _pair(motion_regime_a="stationary_world", speed_a=0.2, abs_lat=0.5, heading_diff=100.0) == "rear_end"


def test_the_vehicle_the_host_is_following_stays_a_rear_end_when_its_heading_is_noisy():
    assert _pair(a=0, motion_regime_a="ego_camera", motion_regime_b="slower_lead", abs_lat=0.5,
                 heading_diff=60.0) == "rear_end"
