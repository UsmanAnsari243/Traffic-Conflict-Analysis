"""SUMO import: vehicle 0 is not the camera vehicle (N-E-1), and each vehicle is centred by its own length (N-E-2)."""
import pandas as pd
import pytest

from traffic_conflict.simulation.sumo_runner import (
    SUMO_VEHICLE_ZERO_ID,
    fcd_to_trajectories,
    parse_emergency_braking,
    parse_ground_truth,
    renumber_vehicle_zero,
    vtype_lengths,
)
from traffic_conflict.trajectory.motion import EGO_TRACK_ID


def _fcd(tmp_path):
    steps = "".join(
        f'<timestep time="{t / 10:.2f}">'
        f'<vehicle id="0" x="100.00" y="0.00" angle="90.00" speed="10" type="slow_truck" lane="a_0"/>'
        f'<vehicle id="1" x="50.00" y="10.00" angle="0.00" speed="5" type="bike" lane="b_0"/></timestep>'
        for t in range(3))
    path = tmp_path / "x.fcd.xml"
    path.write_text(f"<fcd-export>{steps}</fcd-export>", encoding="utf-8")
    return str(path)


def test_vehicle_zero_is_an_ordinary_road_user_in_every_output(tmp_path):
    traj = fcd_to_trajectories(_fcd(tmp_path), "s")
    zero = traj[traj.cls == "truck"].track_id.unique()
    assert len(zero) == 1 and zero[0] != EGO_TRACK_ID

    ssm = tmp_path / "x.ssm.xml"
    ssm.write_text('<SSMLog><conflict ego="0" foe="1"><minTTC time="1.0" value="0.5"/></conflict></SSMLog>', encoding="utf-8")
    gt = parse_ground_truth(str(ssm), None, "s")
    assert {int(gt.track_id_a[0]), int(gt.track_id_b[0])} == set(traj.track_id.unique())

    log = tmp_path / "x.log"
    log.write_text("Warning: Vehicle '0' performs emergency braking on lane 'a_0' time=1.20.\n", encoding="utf-8")
    assert parse_emergency_braking(str(log), "s").track_id.tolist() == [int(zero[0])]


def test_each_vehicle_is_moved_back_by_half_its_own_length(tmp_path):
    traj = fcd_to_trajectories(_fcd(tmp_path), "s", lengths={"slow_truck": 9.0, "bike": 1.8})
    truck, bike = traj[traj.cls == "truck"].iloc[0], traj[traj.track_id == 1].iloc[0]
    assert truck.x == pytest.approx(100.0 - 4.5)        # heading east: the centre is behind, at smaller x
    assert bike.y == pytest.approx(10.0 - 0.9)          # heading north


def test_lengths_come_from_the_scenario_and_fall_back_to_the_class_default(tmp_path):
    (tmp_path / "r.rou.xml").write_text(
        '<routes><vType id="long" length="9.0"/><vType id="lorry" vClass="truck"/><vType id="car"/></routes>',
        encoding="utf-8")
    cfg = tmp_path / "s.sumocfg"
    cfg.write_text('<configuration><input><route-files value="r.rou.xml"/></input></configuration>', encoding="utf-8")
    assert vtype_lengths(str(cfg)) == {"long": 9.0, "lorry": 7.1, "car": 5.0}


def test_stored_files_that_still_use_id_zero_are_read_with_the_new_id():
    gt = pd.DataFrame({"pair_id": ["0_5"], "track_id_a": [0], "track_id_b": [5]})
    out = renumber_vehicle_zero(gt)
    assert out.pair_id.tolist() == [f"5_{SUMO_VEHICLE_ZERO_ID}"] and out.track_id_a.tolist() == [5]
    traj = renumber_vehicle_zero(pd.DataFrame({"track_id": [0, 3]}))
    assert traj.track_id.tolist() == [SUMO_VEHICLE_ZERO_ID, 3]
    assert renumber_vehicle_zero(None) is None
