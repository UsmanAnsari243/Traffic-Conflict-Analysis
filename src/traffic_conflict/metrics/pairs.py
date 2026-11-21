"""Builds pairwise interaction rows (one per pair per timestep) from trajectories."""
import numpy as np
import pandas as pd

from .ttc import ttc_2d


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def build_pairs(traj: pd.DataFrame, max_dist: float = 30.0, radius: float = 2.5) -> pd.DataFrame:
    keep = ["scene_id", "frame", "t", "track_id", "x", "y", "vx", "vy", "speed", "accel", "heading"]
    has_lc = "lane_change" in traj.columns          # simulation only: SUMO knows the lanes, a video does not
    a = traj[keep + ["lane_change"] if has_lc else keep]
    # an empty table arrives with object dtype; numpy ufuncs (isinf, hypot) then fail
    a = a.astype({c: float for c in ["t", "x", "y", "vx", "vy", "speed", "accel", "heading"]})
    p = a.merge(a, on=["scene_id", "frame", "t"], suffixes=("_a", "_b"))
    p = p[p.track_id_a < p.track_id_b]
    dx, dy = p.x_b - p.x_a, p.y_b - p.y_a
    p = p.assign(dx=dx, dy=dy, distance=np.hypot(dx, dy))
    p = p[p.distance < max_dist].copy()

    dvx, dvy = p.vx_b - p.vx_a, p.vy_b - p.vy_a
    p["rel_speed"] = np.hypot(dvx, dvy)
    p["closing_speed"] = -(p.dx * dvx + p.dy * dvy) / p.distance.clip(lower=0.1)
    t2d = ttc_2d(p.dx, p.dy, dvx, dvy, radius)
    t_scalar = np.where(p.closing_speed > 0.5, p.distance / p.closing_speed.clip(lower=0.1), np.inf)
    p["ttc"] = np.where(np.isinf(t2d), t_scalar, np.minimum(t2d, t_scalar))   # the model's feature: keep as trained
    # Pure 2D geometry (not model features): the scalar fallback above treats two cars passing in adjacent
    # lanes as on a collision course; these columns let the video path tell the two apart.
    p["ttc_2d"] = t2d
    rv2 = (dvx**2 + dvy**2).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        t_star = np.where(rv2 > 1e-9, -(p.dx * dvx + p.dy * dvy).to_numpy() / rv2, 0.0)
    t_star = np.clip(t_star, 0.0, None)
    p["t_closest"] = t_star
    p["miss_distance"] = np.hypot(p.dx + dvx * t_star, p.dy + dvy * t_star)   # closest approach if nothing changes
    p["heading_diff"] = np.degrees(np.abs(wrap_angle(p.heading_b - p.heading_a)))
    # B's position and relative velocity in A's frame (lon = ahead of A, lat = to A's left)
    ca, sa = np.cos(p.heading_a), np.sin(p.heading_a)
    p["lon"] = p.dx * ca + p.dy * sa
    p["lat"] = -p.dx * sa + p.dy * ca
    lat_v = -dvx * sa + dvy * ca
    # sideways closing speed; 0 when the sideways gap is growing (a diverging pair is not cutting in)
    p["lateral_closing"] = (-np.sign(p["lat"]) * lat_v).clip(lower=0)
    p["max_decel"] = -np.minimum(np.minimum(p.accel_a, p.accel_b), 0)
    p["density"] = p.groupby(["scene_id", "frame"]).track_id_a.transform("size")
    if has_lc:
        p["lane_change"] = np.maximum(p.lane_change_a, p.lane_change_b)   # either vehicle changed lane in the last 2 s
    p["pair_id"] = p.track_id_a.astype(str) + "_" + p.track_id_b.astype(str)
    return p.reset_index(drop=True)
