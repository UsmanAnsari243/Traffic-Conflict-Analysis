"""Unit tests for the trajectory benchmark adapter and evaluation suite."""
import numpy as np
import pandas as pd
import pytest
from traffic_conflict.trajectory.benchmark_adapter import adapt_ind_highd, generate_benchmark_suite
from traffic_conflict.utils.io import validate_trajectories


def test_generate_benchmark_suite(tmp_path):
    suite = generate_benchmark_suite(tmp_path)
    assert "benchmark_highway_rear_end" in suite
    assert "benchmark_junction_crossing" in suite

    for name, (traj, gt) in suite.items():
        validate_trajectories(traj)
        assert len(traj) > 0
        assert len(gt) > 0
        assert "t_crit" in gt.columns
        assert "min_ttc" in gt.columns


def test_adapt_ind_highd():
    # Synthetic inD format dataframe
    frames = list(range(50))
    raw_df = pd.DataFrame({
        "trackId": [1] * 50,
        "frame": frames,
        "xCenter": [float(f) * 0.5 for f in frames],
        "yCenter": [0.0] * 50,
        "xVelocity": [12.5] * 50,
        "yVelocity": [0.0] * 50,
        "heading": [0.0] * 50,
    })

    adapted = adapt_ind_highd(raw_df, scene_id="test_ind", source_fps=25.0, target_fps=10.0)
    assert len(adapted) > 0
    assert "t" in adapted.columns
    assert "speed" in adapted.columns
    validate_trajectories(adapted)
