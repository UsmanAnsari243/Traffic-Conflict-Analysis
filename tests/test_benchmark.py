"""Unit tests for the trajectory benchmark adapter and evaluation suite."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from traffic_conflict.trajectory.benchmark_adapter import (
    adapt_ind_highd,
    generate_benchmark_suite,
)
from traffic_conflict.utils.io import validate_trajectories

ROOT = Path(__file__).resolve().parents[1]


def test_generate_benchmark_suite(tmp_path):
    suite = generate_benchmark_suite(tmp_path)
    assert "benchmark_highway_rear_end" in suite
    assert "benchmark_junction_crossing" in suite
    assert "benchmark_highway_cut_in" in suite

    for traj, gt in suite.values():
        validate_trajectories(traj)
        assert len(traj) > 0
        assert len(gt) > 0
        assert "t_crit" in gt.columns
        assert "min_ttc" in gt.columns
        assert traj["heading"].between(-np.pi - 0.05, np.pi + 0.05).all()


def test_adapt_ind_highd():
    # Synthetic inD format dataframe
    frames = list(range(50))
    raw_df = pd.DataFrame({
        "trackId": [1] * 50,
        "frame": frames,
        "xCenter": [float(f) * 0.5 for f in frames],
        "yCenter": [float(f) * 0.5 for f in frames],
        "xVelocity": [12.5] * 50,
        "yVelocity": [12.5] * 50,
        "heading": [45.0] * 50,
    })

    adapted = adapt_ind_highd(raw_df, scene_id="test_ind", source_fps=25.0, target_fps=10.0)
    assert len(adapted) > 0
    assert "t" in adapted.columns
    assert "speed" in adapted.columns
    assert np.isclose(adapted["heading"].median(), np.pi / 4, atol=0.05)
    validate_trajectories(adapted)


def test_evaluate_benchmark_catches_all_canonical_scenarios(tmp_path):
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from evaluate_benchmark import evaluate_benchmark

    bench_dir = tmp_path / "benchmark"
    # Verify deterministic fallback path (e.g. fresh CI checkout before gbm.joblib is trained)
    df_fallback = evaluate_benchmark(
        model_path=tmp_path / "missing_model.joblib",
        benchmark_dir=bench_dir,
        out_csv=tmp_path / "benchmark_fallback.csv",
    )
    assert set(df_fallback["scenario"]) == {
        "benchmark_highway_rear_end",
        "benchmark_junction_crossing",
        "benchmark_highway_cut_in",
    }
    assert df_fallback["ml_caught"].all()
    assert (df_fallback["peak_risk_ml"] >= 33.0).all()

    # Verify trained calibrated ML model + kinematic gate when gbm.joblib is present
    gbm_path = ROOT / "models/risk/gbm.joblib"
    if not gbm_path.exists():
        pytest.skip("needs models/risk/gbm.joblib; the trained-model half was not run")
    else:
        df_ml = evaluate_benchmark(
            model_path=gbm_path,
            benchmark_dir=bench_dir,
            out_csv=tmp_path / "benchmark_ml.csv",
        )
        assert len(df_ml) == 3
        assert df_ml["ml_caught"].all()
        assert (df_ml["peak_risk_ml"] >= 33.0).all()


def test_sumo_fcd_to_trajectories_maps_vtypes_and_persons(tmp_path):
    from traffic_conflict.simulation.sumo_runner import fcd_to_trajectories

    fcd = tmp_path / "vru.fcd.xml"
    fcd.write_text(
        """<fcd-export>
  <timestep time="0.00">
    <vehicle id="1" x="10.0" y="0.0" angle="90.0" type="slow_truck" speed="8.0" lane="e1_0"/>
    <vehicle id="2" x="20.0" y="0.0" angle="90.0" type="bicycle_vru" speed="4.5" lane="e1_0"/>
    <vehicle id="3" x="30.0" y="0.0" angle="90.0" type="moto_vru" speed="12.0" lane="e1_0"/>
    <vehicle id="4" x="40.0" y="0.0" angle="90.0" type="city_bus" speed="9.0" lane="e1_0"/>
    <person id="ped_1" x="15.0" y="3.0" angle="180.0" type="pedestrian" speed="1.3" edge="e1"/>
  </timestep>
  <timestep time="0.10">
    <vehicle id="1" x="10.8" y="0.0" angle="90.0" type="slow_truck" speed="8.0" lane="e1_0"/>
    <vehicle id="2" x="20.45" y="0.0" angle="90.0" type="bicycle_vru" speed="4.5" lane="e1_0"/>
    <vehicle id="3" x="31.2" y="0.0" angle="90.0" type="moto_vru" speed="12.0" lane="e1_0"/>
    <vehicle id="4" x="40.9" y="0.0" angle="90.0" type="city_bus" speed="9.0" lane="e1_0"/>
    <person id="ped_1" x="15.0" y="2.87" angle="180.0" type="pedestrian" speed="1.3" edge="e1"/>
  </timestep>
</fcd-export>""",
        encoding="utf-8",
    )
    traj = fcd_to_trajectories(str(fcd), scene_id="sumo_vru_test")
    validate_trajectories(traj)
    cls_by_tid = traj.groupby("track_id")["cls"].first().to_dict()
    assert cls_by_tid[1] == "truck"
    assert cls_by_tid[2] == "bicycle"
    assert cls_by_tid[3] == "motorcycle"
    assert cls_by_tid[4] == "bus"
    assert "person" in set(traj["cls"])


@pytest.mark.parametrize("adapter", ["adapt_ind_highd", "adapt_roco"])
def test_tracks_that_start_at_different_times_share_frames(adapter):
    from traffic_conflict.trajectory import benchmark_adapter

    def track(tid, start, x0):
        frames = np.arange(start, start + 100)          # 25 Hz source
        return pd.DataFrame({"trackId": tid, "frame": frames, "xCenter": x0 + 0.2 * frames,
                             "yCenter": 0.0, "xVelocity": 5.0, "yVelocity": 0.0})

    raw = pd.concat([track(1, 0, 0.0), track(2, 26, 3.0)])     # off the 10 Hz grid on purpose
    args = {"source_fps": 25.0} if adapter == "adapt_roco" else {}
    out = getattr(benchmark_adapter, adapter)(raw, **args)
    shared = set(out[out.track_id == 1]["frame"]) & set(out[out.track_id == 2]["frame"])
    assert len(shared) > 20
    assert (out.groupby("frame")["t"].nunique() == 1).all()
