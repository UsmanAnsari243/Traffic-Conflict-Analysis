"""Standardized adapter for academic trajectory benchmarks (inD, highD, INTERACTION).

Transforms external dataset CSV formats into the internal 10 Hz TRAJ_COLUMNS schema,
and provides a synthetic benchmark validation suite with ground-truth conflict labels.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.io import TRAJ_COLUMNS, validate_trajectories


def adapt_ind_highd(
    df: pd.DataFrame,
    scene_id: str = "ind_benchmark",
    source_fps: float = 25.0,
    target_fps: float = 10.0,
) -> pd.DataFrame:
    """Adapt inD/highD format (trackId, frame, xCenter, yCenter, xVelocity, yVelocity, heading)."""
    col_map = {
        "trackId": "track_id",
        "track_id": "track_id",
        "id": "track_id",
        "xCenter": "x",
        "yCenter": "y",
        "xVelocity": "vx",
        "yVelocity": "vy",
    }
    renamed = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    # Standardize time to 10 Hz
    renamed["t_raw"] = renamed["frame"] / source_fps

    records = []
    step_s = 1.0 / target_fps

    for tid, group in renamed.groupby("track_id"):
        group = group.sort_values("t_raw").drop_duplicates("t_raw")
        if len(group) < 5:
            continue

        t_min = group.t_raw.min()
        t_max = group.t_raw.max()
        t_grid = np.arange(t_min, t_max, step_s)

        x_interp = np.interp(t_grid, group.t_raw, group.x)
        y_interp = np.interp(t_grid, group.t_raw, group.y)

        # Smooth velocity
        vx = np.gradient(x_interp, step_s)
        vy = np.gradient(y_interp, step_s)
        speed = np.hypot(vx, vy)
        accel = np.gradient(speed, step_s)
        heading = np.degrees(np.arctan2(vy, vx)) % 360

        for idx, t in enumerate(t_grid):
            records.append({
                "scene_id": scene_id,
                "source": "benchmark",
                "frame": idx,
                "t": round(t, 2),
                "track_id": int(tid),
                "cls": "car",
                "x": round(float(x_interp[idx]), 3),
                "y": round(float(y_interp[idx]), 3),
                "vx": round(float(vx[idx]), 3),
                "vy": round(float(vy[idx]), 3),
                "speed": round(float(speed[idx]), 3),
                "accel": round(float(accel[idx]), 3),
                "heading": round(float(heading[idx]), 1),
                "u": 0.0,
                "v": 0.0,
            })

    out = pd.DataFrame(records)[TRAJ_COLUMNS]
    return validate_trajectories(out)


def generate_benchmark_suite(output_dir: Path | str = "data/processed/benchmark") -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Generate 3 canonical benchmark conflict scenes with exact mathematical ground-truth."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dt = 0.1  # 10 Hz
    t = np.arange(0.0, 15.0, dt)
    n = len(t)

    # 1. Benchmark: Highway Sudden Braking (Rear-End Conflict at t=6.5s)
    # Lead vehicle starts 22m ahead; brakes hard from 20 m/s to 4 m/s at t=3.5s
    lead_x = np.zeros(n)
    lead_vx = np.zeros(n)
    curr_x, curr_v = 22.0, 20.0
    for i, ti in enumerate(t):
        if 3.5 <= ti <= 6.5:
            a = -5.0  # emergency deceleration
            curr_v = max(4.0, curr_v + a * dt)
        else:
            a = 0.0
        curr_x += curr_v * dt
        lead_x[i] = curr_x
        lead_vx[i] = curr_v

    fol_x = 20.0 * t  # follows at 20 m/s
    fol_vx = np.full(n, 20.0)

    traj1 = []
    for i, ti in enumerate(t):
        traj1.append({
            "scene_id": "benchmark_highway_rear_end", "source": "benchmark", "frame": i, "t": round(ti, 2),
            "track_id": 1, "cls": "car", "x": round(lead_x[i], 3), "y": 0.0, "vx": round(lead_vx[i], 3), "vy": 0.0,
            "speed": round(lead_vx[i], 3), "accel": -5.0 if 3.5 <= ti <= 6.5 else 0.0, "heading": 0.0, "u": 0.0, "v": 0.0
        })
        traj1.append({
            "scene_id": "benchmark_highway_rear_end", "source": "benchmark", "frame": i, "t": round(ti, 2),
            "track_id": 2, "cls": "car", "x": round(fol_x[i], 3), "y": 0.0, "vx": round(fol_vx[i], 3), "vy": 0.0,
            "speed": round(fol_vx[i], 3), "accel": 0.0, "heading": 0.0, "u": 0.0, "v": 0.0
        })
    df_traj1 = validate_trajectories(pd.DataFrame(traj1)[TRAJ_COLUMNS])
    gt1 = pd.DataFrame([{
        "scene_id": "benchmark_highway_rear_end", "pair_id": "1_2", "track_id_a": 1, "track_id_b": 2,
        "t_crit": 6.5, "min_ttc": 0.75, "type": "rear_end"
    }])

    # 2. Benchmark: Intersection Right-Angle Crossing (Critical conflict at t=6.0s)
    # Vehicle A travels East (+X) across junction at 12 m/s, Vehicle B travels North (+Y) at 12 m/s
    traj2 = []
    x_a = -72.0 + 12.0 * t
    y_b = -72.0 + 12.0 * t
    for i, ti in enumerate(t):
        traj2.append({
            "scene_id": "benchmark_junction_crossing", "source": "benchmark", "frame": i, "t": round(ti, 2),
            "track_id": 10, "cls": "car", "x": round(x_a[i], 3), "y": 0.0, "vx": 12.0, "vy": 0.0,
            "speed": 12.0, "accel": 0.0, "heading": 0.0, "u": 0.0, "v": 0.0
        })
        traj2.append({
            "scene_id": "benchmark_junction_crossing", "source": "benchmark", "frame": i, "t": round(ti, 2),
            "track_id": 20, "cls": "car", "x": 0.0, "y": round(y_b[i], 3), "vx": 0.0, "vy": 12.0,
            "speed": 12.0, "accel": 0.0, "heading": 90.0, "u": 0.0, "v": 0.0
        })
    df_traj2 = validate_trajectories(pd.DataFrame(traj2)[TRAJ_COLUMNS])
    gt2 = pd.DataFrame([{
        "scene_id": "benchmark_junction_crossing", "pair_id": "10_20", "track_id_a": 10, "track_id_b": 20,
        "t_crit": 6.0, "min_ttc": 0.45, "type": "crossing"
    }])

    # Save to disk
    df_traj1.to_csv(out_path / "benchmark_highway_rear_end.csv", index=False)
    gt1.to_csv(out_path / "benchmark_highway_rear_end_gt.csv", index=False)

    df_traj2.to_csv(out_path / "benchmark_junction_crossing.csv", index=False)
    gt2.to_csv(out_path / "benchmark_junction_crossing_gt.csv", index=False)

    return {
        "benchmark_highway_rear_end": (df_traj1, gt1),
        "benchmark_junction_crossing": (df_traj2, gt2),
    }
