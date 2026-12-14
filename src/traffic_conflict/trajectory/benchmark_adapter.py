"""Standardized adapter for academic trajectory benchmarks (inD, highD, INTERACTION).

Transforms external dataset CSV formats into the internal 10 Hz TRAJ_COLUMNS schema,
and provides a synthetic benchmark validation suite with scripted conflict labels.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.io import TRAJ_COLUMNS, validate_trajectories


def _scene_grid(t_min: float, t_max: float, scene_t0: float, step_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Time samples of one track on the scene-wide grid, so overlapping tracks share (frame, t)."""
    first = math.ceil((t_min - scene_t0) / step_s - 1e-6)
    last = math.floor((t_max - scene_t0) / step_s + 1e-6)
    frames = np.arange(first, last + 1)
    return scene_t0 + frames * step_s, frames


def _free_reserved_id(df: pd.DataFrame) -> pd.DataFrame:
    """Track id 0 means the host vehicle here; datasets that number from 0 are shifted up by one."""
    ids = df["track_id"].astype(int)
    return df.assign(track_id=ids + 1) if (ids == 0).any() else df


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
    has_vel = {"vx", "vy"} <= set(renamed.columns)

    scene_t0 = float(renamed["t_raw"].min()) if len(renamed) else 0.0
    renamed = _free_reserved_id(renamed)
    for tid, group in renamed.groupby("track_id"):
        group = group.sort_values("t_raw").drop_duplicates("t_raw")
        if len(group) < 5:
            continue

        t_min = group.t_raw.min()
        t_max = group.t_raw.max()
        t_grid, frames = _scene_grid(t_min, t_max, scene_t0, step_s)
        if len(t_grid) < 2:
            continue

        x_interp = np.interp(t_grid, group.t_raw, group.x)
        y_interp = np.interp(t_grid, group.t_raw, group.y)

        if has_vel:
            vx = np.interp(t_grid, group.t_raw, group.vx)
            vy = np.interp(t_grid, group.t_raw, group.vy)
        else:
            vx = np.gradient(x_interp, step_s)
            vy = np.gradient(y_interp, step_s)
        speed = np.hypot(vx, vy)
        accel = np.gradient(speed, step_s)
        # Heading in radians [-pi, pi] matching TRAJ_COLUMNS contract
        heading = np.arctan2(vy, vx)
        cls_val = str(group["class"].iloc[0]) if "class" in group.columns else (
            str(group["cls"].iloc[0]) if "cls" in group.columns else "car"
        )

        for idx, t in enumerate(t_grid):
            records.append({
                "scene_id": scene_id,
                "source": "benchmark",
                "frame": int(frames[idx]),
                "t": round(t, 2),
                "track_id": int(tid),
                "cls": cls_val,
                "x": round(float(x_interp[idx]), 3),
                "y": round(float(y_interp[idx]), 3),
                "vx": round(float(vx[idx]), 3),
                "vy": round(float(vy[idx]), 3),
                "speed": round(float(speed[idx]), 3),
                "accel": round(float(accel[idx]), 3),
                "heading": round(float(heading[idx]), 4),
                "u": 0.0,
                "v": 0.0,
            })

    out = pd.DataFrame(records)[TRAJ_COLUMNS]
    return validate_trajectories(out)


_TRAJ_CLASS_ALIASES = {
    "car": "car",
    "sedan": "car",
    "suv": "car",
    "van": "car",
    "pickup": "car",
    "taxi": "car",
    "truck": "truck",
    "semi": "truck",
    "trailer": "truck",
    "bus": "bus",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "scooter": "motorcycle",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "cyclist": "bicycle",
    "pedestrian": "person",
    "person": "person",
    "ped": "person",
}


def adapt_roco(
    df: pd.DataFrame,
    scene_id: str = "roco_roundabout",
    source_fps: float = 10.0,
    target_fps: float = 10.0,
) -> pd.DataFrame:
    """Adapt real-world roundabout conflict trajectories (ROCO / INTERACTION schema) into TRAJ_COLUMNS."""
    if df is None or df.empty:
        return pd.DataFrame(columns=TRAJ_COLUMNS)

    col_map = {
        "track_id": "track_id",
        "trackId": "track_id",
        "vehicle_id": "track_id",
        "Vehicle_ID": "track_id",
        "Track_ID": "track_id",
        "id": "track_id",
        "x": "x",
        "xCenter": "x",
        "Position_X": "x",
        "pos_x": "x",
        "Local_X": "x",
        "y": "y",
        "yCenter": "y",
        "Position_Y": "y",
        "pos_y": "y",
        "Local_Y": "y",
        "vx": "vx",
        "vx_kf": "vx",
        "Velocity_X": "vx",
        "xVelocity": "vx",
        "vy": "vy",
        "vy_kf": "vy",
        "Velocity_Y": "vy",
        "yVelocity": "vy",
        "time": "t_raw",
        "Time": "t_raw",
        "t": "t_raw",
        "timestamp_ms": "timestamp_ms",
        "frame": "frame",
        "Frame_ID": "frame",
        "frame_id": "frame",
    }
    renamed = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns}).copy()
    if not {"track_id", "x", "y"}.issubset(renamed.columns):
        return pd.DataFrame(columns=TRAJ_COLUMNS)

    if "t_raw" not in renamed.columns:
        if "timestamp_ms" in renamed.columns:
            t0_ms = float(renamed["timestamp_ms"].min())
            renamed["t_raw"] = (renamed["timestamp_ms"].astype(float) - t0_ms) / 1000.0
        elif "frame" in renamed.columns:
            renamed["t_raw"] = renamed["frame"].astype(float) / max(float(source_fps), 1e-6)
        else:
            return pd.DataFrame(columns=TRAJ_COLUMNS)
    else:
        renamed["t_raw"] = renamed["t_raw"].astype(float) - float(renamed["t_raw"].min())

    cls_col = next((c for c in ("cls", "class", "agent_type", "type", "Type") if c in renamed.columns), None)
    has_vel = {"vx", "vy"} <= set(renamed.columns)
    step_s = 1.0 / max(float(target_fps), 1.0)
    records = []
    scene_t0 = float(renamed["t_raw"].min())

    renamed = _free_reserved_id(renamed)
    for tid, group in renamed.groupby("track_id"):
        group = group.sort_values("t_raw").drop_duplicates("t_raw")
        if len(group) < 5:
            continue
        t_min, t_max = float(group["t_raw"].min()), float(group["t_raw"].max())
        t_grid, frames = _scene_grid(t_min, t_max, scene_t0, step_s)
        if len(t_grid) < 3:
            continue
        x_interp = np.interp(t_grid, group["t_raw"], group["x"].astype(float))
        y_interp = np.interp(t_grid, group["t_raw"], group["y"].astype(float))
        if has_vel:
            vx = np.interp(t_grid, group["t_raw"], group["vx"].astype(float))
            vy = np.interp(t_grid, group["t_raw"], group["vy"].astype(float))
        else:
            vx = np.gradient(x_interp, step_s)
            vy = np.gradient(y_interp, step_s)
        speed = np.hypot(vx, vy)
        accel = np.gradient(speed, step_s)
        heading = np.arctan2(vy, vx)
        raw_cls = str(group[cls_col].iloc[0]).strip().lower() if cls_col else "car"
        cls_val = _TRAJ_CLASS_ALIASES.get(raw_cls, "car")

        for idx, t_val in enumerate(t_grid):
            records.append({
                "scene_id": scene_id,
                "source": "benchmark",
                "frame": int(frames[idx]),
                "t": round(float(t_val), 2),
                "track_id": int(float(tid)),
                "cls": cls_val,
                "x": round(float(x_interp[idx]), 3),
                "y": round(float(y_interp[idx]), 3),
                "vx": round(float(vx[idx]), 3),
                "vy": round(float(vy[idx]), 3),
                "speed": round(float(speed[idx]), 3),
                "accel": round(float(accel[idx]), 3),
                "heading": round(float(heading[idx]), 4),
                "u": 0.0,
                "v": 0.0,
            })

    if not records:
        return pd.DataFrame(columns=TRAJ_COLUMNS)
    return validate_trajectories(pd.DataFrame(records)[TRAJ_COLUMNS])


adapt_interaction = adapt_roco


def generate_benchmark_suite(output_dir: Path | str = "data/processed/benchmark") -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Generate 3 deterministic synthetic kinematic verification scenes.

    The labels are hand-entered. They are not derived from the trajectories and do not all agree with
    them (bodies pass through each other after contact), so they are not ground truth.
    """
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
    # Vehicle A travels East (+X, heading=0 rad) across junction at 12 m/s,
    # Vehicle B travels North (+Y, heading=pi/2 rad) at 12 m/s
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
            "speed": 12.0, "accel": 0.0, "heading": round(math.pi / 2, 4), "u": 0.0, "v": 0.0
        })
    df_traj2 = validate_trajectories(pd.DataFrame(traj2)[TRAJ_COLUMNS])
    gt2 = pd.DataFrame([{
        "scene_id": "benchmark_junction_crossing", "pair_id": "10_20", "track_id_a": 10, "track_id_b": 20,
        "t_crit": 6.0, "min_ttc": 0.45, "type": "crossing"
    }])

    # 3. Benchmark: Highway Aggressive Cut-In / Lane Merge (Critical conflict at t=5.5s)
    # Vehicle 30 merges laterally from y=3.2 m to y=0.2 m between t=2.0s and t=5.5s at 18 m/s
    # while Vehicle 31 approaches in the target lane at 22 m/s, braking at t=5.5s to avoid collision.
    traj3 = []
    x_31, v_31 = 0.0, 22.0
    for i, ti in enumerate(t):
        x_30 = 27.0 + 18.0 * ti
        if ti < 2.0:
            y_30, vy_30 = 3.2, 0.0
        elif ti <= 5.5:
            vy_30 = -3.0 / 3.5
            y_30 = 3.2 + vy_30 * (ti - 2.0)
        else:
            y_30, vy_30 = 0.2, 0.0
        spd_30 = math.hypot(18.0, vy_30)
        hd_30 = math.atan2(vy_30, 18.0)

        if 5.5 <= ti <= 6.5:
            a_31 = -6.0
            v_31 = max(16.0, v_31 + a_31 * dt)
        else:
            a_31 = 0.0
        if i > 0:
            x_31 += v_31 * dt

        traj3.append({
            "scene_id": "benchmark_highway_cut_in", "source": "benchmark", "frame": i, "t": round(ti, 2),
            "track_id": 30, "cls": "car", "x": round(x_30, 3), "y": round(y_30, 3), "vx": 18.0,
            "vy": round(vy_30, 3), "speed": round(spd_30, 3), "accel": 0.0, "heading": round(hd_30, 4),
            "u": 0.0, "v": 0.0
        })
        traj3.append({
            "scene_id": "benchmark_highway_cut_in", "source": "benchmark", "frame": i, "t": round(ti, 2),
            "track_id": 31, "cls": "car", "x": round(x_31, 3), "y": 0.0, "vx": round(v_31, 3),
            "vy": 0.0, "speed": round(v_31, 3), "accel": a_31, "heading": 0.0, "u": 0.0, "v": 0.0
        })
    df_traj3 = validate_trajectories(pd.DataFrame(traj3)[TRAJ_COLUMNS])
    gt3 = pd.DataFrame([{
        "scene_id": "benchmark_highway_cut_in", "pair_id": "30_31", "track_id_a": 30, "track_id_b": 31,
        "t_crit": 5.5, "min_ttc": 0.65, "type": "unsafe_lane_merge"
    }])

    # Save to disk
    df_traj1.to_csv(out_path / "benchmark_highway_rear_end.csv", index=False)
    gt1.to_csv(out_path / "benchmark_highway_rear_end_gt.csv", index=False)

    df_traj2.to_csv(out_path / "benchmark_junction_crossing.csv", index=False)
    gt2.to_csv(out_path / "benchmark_junction_crossing_gt.csv", index=False)

    df_traj3.to_csv(out_path / "benchmark_highway_cut_in.csv", index=False)
    gt3.to_csv(out_path / "benchmark_highway_cut_in_gt.csv", index=False)

    return {
        "benchmark_highway_rear_end": (df_traj1, gt1),
        "benchmark_junction_crossing": (df_traj2, gt2),
        "benchmark_highway_cut_in": (df_traj3, gt3),
    }
