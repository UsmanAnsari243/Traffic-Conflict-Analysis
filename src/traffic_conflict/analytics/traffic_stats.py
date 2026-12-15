"""Section 4B SOTA Traffic Analytics Engine.

Computes systemic traffic engineering telemetry from calibrated ground-plane trajectories
(video or SUMO), extending beyond pairwise conflict detection alone:
  1. Volume, vehicle-vs-VRU mix, and extrapolated hourly flow rate
  2. Flowing speed percentiles (V50, V85), speed-limit compliance, parked count & histogram
  3. Same-direction car-following time headways and tailgating detection
  4. Virtual tripwire crossings and auto-quadrant Origin-Destination turning movements
  5. Exposure-normalized conflict rates (per 1,000 vehicles / per 100 VRUs)
  6. Compliance & behavioral violations (wrong-way, hard braking, crosswalk non-yield, rolling stops)
  7. Equal-interval traffic time series
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ..risk.scorer import tier_thresholds
from ..utils.io import EGO_TRACK_ID

VRU_CLASSES = frozenset({"person", "bicycle", "motorcycle"})
NON_MOTORIZED_VRU_CLASSES = frozenset({"person", "bicycle"})

PARKED_SPEED_MPS = 0.3


def is_high_risk(score: Any, level: Any = None) -> bool:
    """The one rule for "high risk": the event's own level when it has one, else the configured score threshold."""
    if isinstance(level, str) and level.strip() and level.strip().lower() != "nan":
        return level.strip().lower() in {"high", "high risk", "severe", "critical"}
    try:
        return float(score) >= tier_thresholds()["high"]
    except (TypeError, ValueError):
        return False


SPEED_BINS: tuple[tuple[float, float, str], ...] = (
    (0.0, 20.0, "0-20"),
    (20.0, 40.0, "20-40"),
    (40.0, 60.0, "40-60"),
    (60.0, 80.0, "60-80"),
    (80.0, float("inf"), "80+"),
)
QUADRANTS: tuple[str, ...] = ("N", "S", "E", "W")


def _wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in radians to [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _sanitize_json(obj: Any) -> Any:
    """Recursively coerce numpy scalars to native Python types and replace NaN/Inf with None."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if obj is None or isinstance(obj, str):
        return obj
    if hasattr(obj, "item"):
        return _sanitize_json(obj.item())
    return str(obj)


def _round_finite(val: float | int | None, dp: int = 2, default: float | None = 0.0) -> float | None:
    if val is None:
        return default
    v = float(val)
    if not math.isfinite(v):
        return default
    return round(v, dp)


def _normalize_zones(zone_world: list | None) -> list[np.ndarray]:
    """Normalize a single polygon or list of polygons into a list of (K, 2) float arrays."""
    if not zone_world:
        return []
    first = zone_world[0]
    if not isinstance(first, (list, tuple, np.ndarray)) or len(first) == 0:
        return []
    polys_raw = zone_world if isinstance(first[0], (list, tuple, np.ndarray)) else [zone_world]
    out: list[np.ndarray] = []
    for p in polys_raw:
        arr = np.asarray(p, dtype=float)
        if arr.ndim == 2 and arr.shape[0] >= 3 and arr.shape[1] >= 2 and np.isfinite(arr[:, :2]).all():
            out.append(arr[:, :2])
    return out


def _points_in_zones(pts: np.ndarray, polys: list[np.ndarray], tol: float = 1e-6) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon check (including boundary within `tol`)."""
    if len(pts) == 0 or not polys:
        return np.zeros(len(pts), dtype=bool)
    inside = np.zeros(len(pts), dtype=bool)
    x = pts[:, 0]
    y = pts[:, 1]
    for poly in polys:
        px = poly[:, 0]
        py = poly[:, 1]
        px2 = np.roll(px, -1)
        py2 = np.roll(py, -1)

        cond = (py > y[:, None]) != (py2 > y[:, None])
        dy = py2 - py
        denom = np.where(np.abs(dy) > 1e-12, dy, 1e-12)
        x_int = px + (y[:, None] - py) * (px2 - px) / denom
        crossings = cond & (x[:, None] < x_int)
        poly_in = (crossings.sum(axis=1) % 2) == 1

        # Also treat boundary points within `tol` of any polygon edge as inside.
        ex = px2 - px
        ey = py2 - py
        elen2 = ex * ex + ey * ey
        dxp = x[:, None] - px
        dyp = y[:, None] - py
        proj = np.where(elen2 > 1e-12, (dxp * ex + dyp * ey) / np.where(elen2 > 1e-12, elen2, 1.0), 0.0)
        proj = np.clip(proj, 0.0, 1.0)
        dist2 = (dxp - proj * ex) ** 2 + (dyp - proj * ey) ** 2
        on_edge = (dist2 <= tol * tol).any(axis=1)

        inside |= poly_in | on_edge
    return inside


def _ttc_2d_vec(dx: np.ndarray, dy: np.ndarray, dvx: np.ndarray, dvy: np.ndarray, radius: float = 2.5) -> np.ndarray:
    """Vectorized constant-velocity 2D Time-to-Collision for circular envelopes."""
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (dx * dvx + dy * dvy)
    c = dx * dx + dy * dy - radius * radius
    disc = b * b - 4.0 * a * c
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (-b - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * a)
    ttc = np.where((disc >= 0.0) & (a > 1e-9) & (t >= 0.0), t, np.inf)
    return np.where(c <= 0.0, 0.0, ttc)


def _prepare_trajectories(traj: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Validate, fill missing kinematic columns, separate non-ego tracks, and compute duration."""
    if traj is None or traj.empty or not {"track_id", "x", "y"} <= set(traj.columns):
        empty = pd.DataFrame()
        return empty, empty, 0.0

    df = traj.copy()
    df = df.dropna(subset=["track_id", "x", "y"])
    if df.empty:
        empty = pd.DataFrame()
        return empty, empty, 0.0

    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    if "t" in df.columns:
        df["t"] = pd.to_numeric(df["t"], errors="coerce")
    elif "frame" in df.columns:
        df["t"] = pd.to_numeric(df["frame"], errors="coerce") * 0.1
    else:
        df["t"] = 0.0
    df = df[np.isfinite(df["x"]) & np.isfinite(df["y"]) & np.isfinite(df["t"])].copy()
    if df.empty:
        empty = pd.DataFrame()
        return empty, empty, 0.0

    if "scene_id" not in df.columns:
        df["scene_id"] = "scene_0"
    else:
        df["scene_id"] = df["scene_id"].fillna("scene_0").astype(str)

    # Normalize track_id to int when integer-like so track_id == 0 is filtered reliably.
    tid_num = pd.to_numeric(df["track_id"], errors="coerce")
    if tid_num.notna().all() and np.all(np.isfinite(tid_num)) and np.all(tid_num == np.floor(tid_num)):
        df["track_id"] = tid_num.astype(int)
        int_tids = True
    else:
        df["track_id"] = df["track_id"].astype(str)
        int_tids = False

    if "cls" not in df.columns:
        df["cls"] = "car"
    else:
        df["cls"] = df["cls"].fillna("car").astype(str).str.strip().str.lower()
        df.loc[df["cls"].isin({"", "nan", "none"}), "cls"] = "car"

    sort_cols = ["scene_id", "track_id", "t"] + (["frame"] if "frame" in df.columns else [])
    df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    is_ego = (df["track_id"] == EGO_TRACK_ID) if int_tids else df["track_id"].isin({"0", "0.0"})

    # Timestep join key: prefer unique integer frame per (scene_id, track_id) when valid, else quantized time.
    if (
        "frame" in df.columns
        and pd.to_numeric(df["frame"], errors="coerce").notna().all()
        and not df.duplicated(["scene_id", "track_id", "frame"]).any()
    ):
        df["_t_key"] = pd.to_numeric(df["frame"], errors="coerce").astype(int)
    else:
        df["_t_key"] = np.round(df["t"].to_numpy(dtype=float) * 1000.0).astype(np.int64)

    # Reconstruct missing/NaN vx, vy, speed, heading, accel per track.
    g_track = df.groupby(["scene_id", "track_id"], sort=False)
    dt = g_track["t"].diff()
    dx = g_track["x"].diff()
    dy = g_track["y"].diff()
    valid_dt = dt.notna() & (dt > 1e-6)
    fd_vx = np.where(valid_dt, dx / dt.where(valid_dt, 1.0), 0.0)
    fd_vy = np.where(valid_dt, dy / dt.where(valid_dt, 1.0), 0.0)

    for col in ("vx", "vy", "speed", "heading", "accel"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    # If speed and heading exist when vx/vy are missing, prefer them over backward/forward diff.
    has_sh = df["speed"].notna() & df["heading"].notna() & np.isfinite(df["speed"]) & np.isfinite(df["heading"])
    need_vx = ~np.isfinite(df["vx"].to_numpy(dtype=float))
    need_vy = ~np.isfinite(df["vy"].to_numpy(dtype=float))
    df.loc[need_vx & has_sh, "vx"] = df.loc[need_vx & has_sh, "speed"] * np.cos(df.loc[need_vx & has_sh, "heading"])
    df.loc[need_vy & has_sh, "vy"] = df.loc[need_vy & has_sh, "speed"] * np.sin(df.loc[need_vy & has_sh, "heading"])
    vx_arr = df["vx"].to_numpy(dtype=float)
    vy_arr = df["vy"].to_numpy(dtype=float)
    df["vx"] = np.where(np.isfinite(vx_arr), vx_arr, fd_vx)
    df["vy"] = np.where(np.isfinite(vy_arr), vy_arr, fd_vy)

    calc_speed = np.hypot(df["vx"].to_numpy(dtype=float), df["vy"].to_numpy(dtype=float))
    df["speed"] = np.where(np.isfinite(df["speed"]), df["speed"], calc_speed).clip(min=0.0)

    # For heading, keep provided radians wrapped to [-pi, pi); if missing, derive from velocity and ffill/bfill stops.
    raw_h = df["heading"].to_numpy(dtype=float)
    moving_vel = np.hypot(df["vx"].to_numpy(dtype=float), df["vy"].to_numpy(dtype=float)) > 0.2
    vel_h = np.where(moving_vel, np.arctan2(df["vy"], df["vx"]), np.nan)
    h_series = pd.Series(np.where(np.isfinite(raw_h), raw_h, vel_h), index=df.index)
    h_filled = h_series.groupby([df["scene_id"], df["track_id"]], sort=False).ffill().bfill().fillna(0.0)
    df["heading"] = _wrap_angle(h_filled.to_numpy(dtype=float))

    dv = df.groupby(["scene_id", "track_id"], sort=False)["speed"].diff()
    fd_accel = np.where(valid_dt, dv / dt.where(valid_dt, 1.0), 0.0)
    df["accel"] = np.where(np.isfinite(df["accel"]), df["accel"], fd_accel)

    scene_spans = df.groupby("scene_id", sort=False)["t"].agg(lambda s: float(s.max() - s.min()))
    duration_s = float(scene_spans.clip(lower=0.0).sum())

    non_ego = df[~is_ego].copy()
    if not non_ego.empty:
        non_ego["_key"] = list(zip(non_ego["scene_id"], non_ego["track_id"]))
    return df, non_ego, duration_s


def _track_mode_classes(non_ego: pd.DataFrame) -> dict[tuple[str, Any], str]:
    """Return dominant class per (scene_id, track_id)."""
    if non_ego.empty:
        return {}
    counts = non_ego.groupby(["_key", "cls"], sort=False).size().reset_index(name="n")
    counts = counts.sort_values(["_key", "n", "cls"], ascending=[True, False, True], kind="mergesort")
    top = counts.drop_duplicates("_key", keep="first")
    return dict(zip(top["_key"], top["cls"]))


def _parked_track_keys(non_ego: pd.DataFrame) -> set[tuple[str, Any]]:
    """Tracks staying below 0.3 m/s at p85 without any moving burst >= 1.0 m/s."""
    if non_ego.empty:
        return set()
    grp = non_ego.groupby("_key", sort=False)["speed"]
    p85 = grp.quantile(0.85)
    vmax = grp.max()
    return {k for k in p85.index if float(p85[k]) < PARKED_SPEED_MPS and float(vmax[k]) < 1.0}


def _compute_volume_and_mix(
    track_cls: dict[tuple[str, Any], str],
    duration_s: float,
    moving_vehicles: int,
) -> dict[str, Any]:
    total = len(track_cls)
    by_class: dict[str, int] = {}
    vru_count = 0
    for cls_name in track_cls.values():
        by_class[cls_name] = by_class.get(cls_name, 0) + 1
        if cls_name in VRU_CLASSES:
            vru_count += 1
    motorized_count = total - vru_count
    by_class = dict(sorted(by_class.items(), key=lambda kv: (-kv[1], kv[0])))
    share_pct = (
        {k: round(100.0 * v / total, 1) for k, v in by_class.items()}
        if total > 0
        else {}
    )
    hourly_flow = round(moving_vehicles * (3600.0 / duration_s), 1) if duration_s >= 1.0 else 0.0
    return {
        "total_road_users": int(total),
        "motorized_count": int(motorized_count),
        "vru_count": int(vru_count),
        "by_class": by_class,
        "share_pct": share_pct,
        "hourly_flow_rate": float(hourly_flow),
        "observation_duration_s": round(float(duration_s), 2),
        "flow_reliable": bool(duration_s >= 60.0),
    }


def _compute_speeds(
    non_ego: pd.DataFrame,
    parked_keys: set[tuple[str, Any]],
    speed_limit_kmh: float,
) -> dict[str, Any]:
    limit = float(speed_limit_kmh)
    empty_hist = [{"range": label, "count": 0} for _, _, label in SPEED_BINS]
    if non_ego.empty:
        return {
            "mean": None,
            "median_v50": None,
            "p85_v85": None,
            "max": None,
            "speeding_count": 0,
            "speeding_pct": 0.0,
            "speed_limit_kmh": limit,
            "parked_count": 0,
            "histogram": empty_hist,
        }

    flowing = non_ego[(~non_ego["_key"].isin(parked_keys)) & (non_ego["speed"] >= PARKED_SPEED_MPS)]
    parked_count = len(parked_keys)
    if flowing.empty:
        return {
            "mean": None,
            "median_v50": None,
            "p85_v85": None,
            "max": None,
            "speeding_count": 0,
            "speeding_pct": 0.0,
            "speed_limit_kmh": limit,
            "parked_count": int(parked_count),
            "histogram": empty_hist,
        }

    # one speed per road user (its median), so a vehicle followed for longer does not count for more
    spd_kmh = flowing.groupby("_key", sort=False)["speed"].median().to_numpy(dtype=float) * 3.6
    track_p85_kmh = flowing.groupby("_key", sort=False)["speed"].quantile(0.85) * 3.6
    n_flowing_tracks = len(track_p85_kmh)
    speeding_count = int((track_p85_kmh > limit).sum())
    speeding_pct = round(100.0 * speeding_count / n_flowing_tracks, 1) if n_flowing_tracks > 0 else 0.0

    histogram = []
    for lo, hi, label in SPEED_BINS:
        if math.isinf(hi):
            cnt = int((spd_kmh >= lo).sum())
        else:
            cnt = int(((spd_kmh >= lo) & (spd_kmh < hi)).sum())
        histogram.append({"range": label, "count": cnt})

    return {
        "mean": round(float(np.mean(spd_kmh)), 2),
        "median_v50": round(float(np.percentile(spd_kmh, 50)), 2),
        "p85_v85": round(float(np.percentile(spd_kmh, 85)), 2),
        "max": round(float(np.max(spd_kmh)), 2),
        "speeding_count": speeding_count,
        "speeding_pct": float(speeding_pct),
        "speed_limit_kmh": limit,
        "parked_count": int(parked_count),
        "histogram": histogram,
    }


def _compute_headways(non_ego: pd.DataFrame) -> dict[str, Any]:
    empty = {
        "median_headway_s": None,
        "tailgating_events": 0,
        "tailgating_pct": 0.0,
        "following_pairs_count": 0,
        "buckets": {"under_1s": 0, "1_to_2s": 0, "over_2s": 0},
    }
    if non_ego.empty or non_ego["_key"].nunique() < 2:
        return empty

    cols = ["scene_id", "_t_key", "track_id", "x", "y", "speed", "heading"]
    base = non_ego[cols]
    followers = base[base["speed"] > 1.5]
    if followers.empty:
        return empty

    pairs = followers.merge(base, on=["scene_id", "_t_key"], suffixes=("_f", "_l"))
    pairs = pairs[pairs["track_id_f"] != pairs["track_id_l"]]
    if pairs.empty:
        return empty

    dx = pairs["x_l"].to_numpy(dtype=float) - pairs["x_f"].to_numpy(dtype=float)
    dy = pairs["y_l"].to_numpy(dtype=float) - pairs["y_f"].to_numpy(dtype=float)
    hf = pairs["heading_f"].to_numpy(dtype=float)
    hl = pairs["heading_l"].to_numpy(dtype=float)
    ca = np.cos(hf)
    sa = np.sin(hf)
    lon = dx * ca + dy * sa
    lat = -dx * sa + dy * ca
    hdiff_deg = np.degrees(np.abs(_wrap_angle(hl - hf)))

    mask = (lon > 0.0) & (np.abs(lat) < 2.2) & (hdiff_deg < 30.0)
    if not np.any(mask):
        return empty

    valid = pairs.loc[mask, ["scene_id", "_t_key", "track_id_f", "track_id_l", "speed_f"]].copy()
    valid["lon"] = lon[mask]
    # Keep only the immediate leader ahead of each follower at each timestep.
    valid = valid.sort_values("lon", kind="mergesort").drop_duplicates(
        ["scene_id", "_t_key", "track_id_f"], keep="first"
    )
    hw = valid["lon"].to_numpy(dtype=float) / valid["speed_f"].to_numpy(dtype=float)
    valid["headway_s"] = hw

    pair_min_hw = valid.groupby(["scene_id", "track_id_f", "track_id_l"], sort=False)["headway_s"].min()
    n_pairs = len(pair_min_hw)
    tailgating_events = int((pair_min_hw < 1.0).sum())
    tailgating_pct = round(100.0 * tailgating_events / n_pairs, 1) if n_pairs > 0 else 0.0

    return {
        "median_headway_s": round(float(np.median(hw)), 2),
        "tailgating_events": tailgating_events,
        "tailgating_pct": float(tailgating_pct),
        "following_pairs_count": int(n_pairs),
        "buckets": {
            "under_1s": int((hw < 1.0).sum()),
            "1_to_2s": int(((hw >= 1.0) & (hw <= 2.0)).sum()),
            "over_2s": int((hw > 2.0).sum()),
        },
    }


def _classify_turn(v_in: np.ndarray, v_out: np.ndarray) -> str:
    """Classify turn angle from entry vector v_in to exit vector v_out in right-handed (x=E, y=N)."""
    if np.hypot(v_in[0], v_in[1]) < 1e-6 or np.hypot(v_out[0], v_out[1]) < 1e-6:
        return "Through"
    theta_in = math.atan2(float(v_in[1]), float(v_in[0]))
    theta_out = math.atan2(float(v_out[1]), float(v_out[0]))
    delta_deg = math.degrees(float(_wrap_angle(theta_out - theta_in)))
    if abs(delta_deg) <= 45.0:
        return "Through"
    if abs(delta_deg) >= 135.0:
        return "U-Turn"
    return "Left" if delta_deg > 0.0 else "Right"


def _add_od_record(
    od_acc: dict[tuple[str, str, str], dict[str, int]],
    src: str,
    dst: str,
    movement: str,
    cls_name: str,
) -> None:
    key = (src, dst, movement)
    cls_map = od_acc.setdefault(key, {})
    cls_map[cls_name] = cls_map.get(cls_name, 0) + 1


def _finalize_od_matrix(od_acc: dict[tuple[str, str, str], dict[str, int]]) -> list[dict[str, Any]]:
    rows = []
    for (src, dst, movement), by_class in od_acc.items():
        rows.append({
            "from": src,
            "to": dst,
            "movement": movement,
            "count": int(sum(by_class.values())),
            "by_class": dict(sorted(by_class.items(), key=lambda kv: (-kv[1], kv[0]))),
        })
    rows.sort(key=lambda r: (-r["count"], r["from"], r["to"], r["movement"]))
    return rows


def _tripwire_turning_movements(
    non_ego: pd.DataFrame,
    parked_keys: set[tuple[str, Any]],
    track_cls: dict[tuple[str, Any], str],
    tripwires: list[dict],
) -> dict[str, Any]:
    gates: list[dict[str, Any]] = []
    for idx, tw in enumerate(tripwires):
        if not isinstance(tw, dict):
            continue
        p1 = tw.get("p1")
        p2 = tw.get("p2")
        if p1 is None or p2 is None or len(p1) < 2 or len(p2) < 2:
            continue
        a = np.asarray(p1[:2], dtype=float)
        b = np.asarray(p2[:2], dtype=float)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        e = b - a
        if float(np.hypot(e[0], e[1])) < 1e-9:
            continue
        name = str(tw.get("name") or f"Gate {idx + 1}")
        gates.append({"name": name, "p1": a, "p2": b, "vec": e, "mid": 0.5 * (a + b)})

    if not gates:
        return _auto_quadrant_turning_movements(non_ego, parked_keys, track_cls)

    gate_counts: dict[str, dict[str, Any]] = {
        g["name"]: {"in": 0, "out": 0, "by_class": {}} for g in gates
    }
    od_acc: dict[tuple[str, str, str], dict[str, int]] = {}
    if non_ego.empty:
        return {"mode": "virtual_tripwires", "gate_counts": gate_counts, "od_matrix": []}

    center = np.mean([g["mid"] for g in gates], axis=0) if len(gates) >= 2 else None
    g_p1 = np.array([g["p1"] for g in gates], dtype=float)  # (G, 2)
    g_vec = np.array([g["vec"] for g in gates], dtype=float)  # (G, 2)

    for key, grp in non_ego.groupby("_key", sort=False):
        if len(grp) < 2:
            continue
        pts = grp[["x", "y"]].to_numpy(dtype=float)
        ts = grp["t"].to_numpy(dtype=float)
        cls_name = track_cls.get(key, "car")

        p_a = pts[:-1]  # (S, 2)
        p_b = pts[1:]   # (S, 2)
        d = p_b - p_a   # (S, 2)
        r = g_p1[None, :, :] - p_a[:, None, :]  # (S, G, 2)

        denom = d[:, 0:1] * g_vec[None, :, 1] - d[:, 1:2] * g_vec[None, :, 0]  # (S, G)
        r_cross_e = r[:, :, 0] * g_vec[None, :, 1] - r[:, :, 1] * g_vec[None, :, 0]
        r_cross_d = r[:, :, 0] * d[:, 1:2] - r[:, :, 1] * d[:, 0:1]

        nonzero = np.abs(denom) > 1e-12
        safe_denom = np.where(nonzero, denom, 1.0)
        t_param = r_cross_e / safe_denom
        u_param = r_cross_d / safe_denom
        hits = nonzero & (t_param > 0.0) & (t_param <= 1.0) & (u_param >= -1e-9) & (u_param <= 1.0 + 1e-9)

        step_idx, gate_idx = np.nonzero(hits)
        if len(step_idx) == 0:
            continue

        crossings: list[tuple[float, str, str, np.ndarray]] = []
        for s_i, g_i in zip(step_idx, gate_idx):
            g = gates[int(g_i)]
            step_vec = d[int(s_i)]
            t_cross = float(ts[int(s_i)] + t_param[int(s_i), int(g_i)] * (ts[int(s_i) + 1] - ts[int(s_i)]))

            if center is not None:
                to_center = center - g["mid"]
                if float(np.hypot(to_center[0], to_center[1])) >= 0.5:
                    dot_c = float(step_vec[0] * to_center[0] + step_vec[1] * to_center[1])
                    if abs(dot_c) > 1e-9:
                        direction = "in" if dot_c > 0.0 else "out"
                    else:
                        cross_g = float(g["vec"][0] * step_vec[1] - g["vec"][1] * step_vec[0])
                        direction = "in" if cross_g >= 0.0 else "out"
                else:
                    cross_g = float(g["vec"][0] * step_vec[1] - g["vec"][1] * step_vec[0])
                    direction = "in" if cross_g >= 0.0 else "out"
            else:
                cross_g = float(g["vec"][0] * step_vec[1] - g["vec"][1] * step_vec[0])
                direction = "in" if cross_g >= 0.0 else "out"

            gc = gate_counts[g["name"]]
            gc[direction] += 1
            cls_dir = gc["by_class"].setdefault(cls_name, {"in": 0, "out": 0})
            cls_dir[direction] += 1
            crossings.append((t_cross, g["name"], direction, step_vec))

        crossings.sort(key=lambda c: c[0])
        in_cross = next((c for c in crossings if c[2] == "in"), None)
        if in_cross is not None:
            out_cross = next((c for c in crossings if c[2] == "out" and c[0] >= in_cross[0]), None)
            if out_cross is not None:
                mv = _classify_turn(in_cross[3], out_cross[3])
                _add_od_record(od_acc, in_cross[1], out_cross[1], mv, cls_name)
        elif len(crossings) >= 2 and crossings[0][1] != crossings[-1][1]:
            mv = _classify_turn(crossings[0][3], crossings[-1][3])
            _add_od_record(od_acc, crossings[0][1], crossings[-1][1], mv, cls_name)

    return {
        "mode": "virtual_tripwires",
        "gate_counts": gate_counts,
        "od_matrix": _finalize_od_matrix(od_acc),
    }


def _point_to_quadrant(rx: float, ry: float, fallback_vec: np.ndarray | None = None) -> str:
    if abs(rx) < 1e-6 and abs(ry) < 1e-6 and fallback_vec is not None:
        rx, ry = float(fallback_vec[0]), float(fallback_vec[1])
    if abs(rx) >= abs(ry):
        return "E" if rx >= 0.0 else "W"
    return "N" if ry > 0.0 else "S"


def _track_end_vectors(pts: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = max(1, min(len(pts) - 1, len(pts) // 4))
    v_in = pts[k] - pts[0]
    v_out = pts[-1] - pts[-1 - k]
    if float(np.hypot(v_in[0], v_in[1])) < 1e-4:
        v_in = np.array([float(vx[0]), float(vy[0])], dtype=float)
    if float(np.hypot(v_out[0], v_out[1])) < 1e-4:
        v_out = np.array([float(vx[-1]), float(vy[-1])], dtype=float)
    return v_in, v_out


def _auto_quadrant_turning_movements(
    non_ego: pd.DataFrame,
    parked_keys: set[tuple[str, Any]],
    track_cls: dict[tuple[str, Any], str],
) -> dict[str, Any]:
    gate_counts: dict[str, dict[str, Any]] = {
        q: {"in": 0, "out": 0, "by_class": {}} for q in QUADRANTS
    }
    if non_ego.empty:
        return {"mode": "auto_quadrant", "gate_counts": gate_counts, "od_matrix": []}

    active = non_ego[~non_ego["_key"].isin(parked_keys)]
    if active.empty:
        return {"mode": "auto_quadrant", "gate_counts": gate_counts, "od_matrix": []}

    cx = 0.5 * (float(active["x"].min()) + float(active["x"].max()))
    cy = 0.5 * (float(active["y"].min()) + float(active["y"].max()))

    od_acc: dict[tuple[str, str, str], dict[str, int]] = {}
    for key, grp in active.groupby("_key", sort=False):
        if len(grp) < 2:
            continue
        pts = grp[["x", "y"]].to_numpy(dtype=float)
        vx = grp["vx"].to_numpy(dtype=float)
        vy = grp["vy"].to_numpy(dtype=float)
        v_in, v_out = _track_end_vectors(pts, vx, vy)

        src = _point_to_quadrant(float(pts[0, 0] - cx), float(pts[0, 1] - cy), fallback_vec=-v_in)
        dst = _point_to_quadrant(float(pts[-1, 0] - cx), float(pts[-1, 1] - cy), fallback_vec=v_out)
        mv = _classify_turn(v_in, v_out)
        cls_name = track_cls.get(key, "car")

        gate_counts[src]["in"] += 1
        c_in = gate_counts[src]["by_class"].setdefault(cls_name, {"in": 0, "out": 0})
        c_in["in"] += 1

        gate_counts[dst]["out"] += 1
        c_out = gate_counts[dst]["by_class"].setdefault(cls_name, {"in": 0, "out": 0})
        c_out["out"] += 1

        _add_od_record(od_acc, src, dst, mv, cls_name)

    return {
        "mode": "auto_quadrant",
        "gate_counts": gate_counts,
        "od_matrix": _finalize_od_matrix(od_acc),
    }


def _compute_turning_movements(
    non_ego: pd.DataFrame,
    parked_keys: set[tuple[str, Any]],
    track_cls: dict[tuple[str, Any], str],
    tripwires: list[dict] | None,
) -> dict[str, Any]:
    if tripwires:
        return _tripwire_turning_movements(non_ego, parked_keys, track_cls, tripwires)
    return _auto_quadrant_turning_movements(non_ego, parked_keys, track_cls)


def _compute_exposure_rates(
    events: pd.DataFrame | None,
    track_cls: dict[tuple[str, Any], str],
    motorized_count: int,
    vru_count: int,
) -> dict[str, Any]:
    if events is None or events.empty:
        return {
            "total_conflicts": 0,
            "high_risk_conflicts": 0,
            "vru_conflicts": 0,
            "conflicts_per_1k_vehicles": 0.0,
            "high_risk_per_1k_vehicles": 0.0,
            "vru_conflicts_per_100_vrus": 0.0,
        }

    n_events = len(events)
    risk_col = next((c for c in ("risk_peak", "risk_score", "risk") if c in events.columns), None)
    risk_fallback = (
        pd.to_numeric(events[risk_col], errors="coerce").fillna(0.0) >= tier_thresholds()["high"]
        if risk_col is not None
        else pd.Series(False, index=events.index)
    )
    if "risk_level" in events.columns:
        has_lvl = events["risk_level"].notna()
        lvl = events["risk_level"].astype(str).str.strip().str.lower()
        lvl_high = lvl.isin({"high", "high risk", "severe", "critical"})
        high_mask = np.where(has_lvl, lvl_high, risk_fallback)
    else:
        high_mask = risk_fallback
    n_high = int(np.asarray(high_mask, dtype=bool).sum())

    # Identify VRU involvement from explicit flag, class columns, or track lookup in trajectories.
    vru_mask = pd.Series(False, index=events.index)
    if "vru_involved" in events.columns:
        vru_mask |= events["vru_involved"].fillna(False).astype(bool)
    for col in ("cls_a", "cls_b", "track_a_cls", "track_b_cls"):
        if col in events.columns:
            vru_mask |= events[col].astype(str).str.strip().str.lower().isin(VRU_CLASSES)

    tid_to_cls: dict[Any, str] = {}
    scene_tid_to_cls: dict[tuple[str, Any], str] = {}
    for (sc, tid), cls_name in track_cls.items():
        scene_tid_to_cls[(sc, tid)] = cls_name
        tid_to_cls[tid] = cls_name

    col_a = next((c for c in ("track_id_a", "track_a") if c in events.columns), None)
    col_b = next((c for c in ("track_id_b", "track_b") if c in events.columns), None)
    if col_a and col_b:
        has_scene = "scene_id" in events.columns
        for idx, row in events.iterrows():
            if vru_mask.loc[idx]:
                continue
            sc = str(row["scene_id"]) if has_scene and pd.notna(row["scene_id"]) else None
            for tid_raw in (row[col_a], row[col_b]):
                if pd.isna(tid_raw):
                    continue
                try:
                    tid = int(tid_raw) if float(tid_raw) == int(float(tid_raw)) else tid_raw
                except (TypeError, ValueError):
                    tid = str(tid_raw)
                cls_found = scene_tid_to_cls.get((sc, tid)) if sc is not None else None
                if cls_found is None:
                    cls_found = tid_to_cls.get(tid)
                if cls_found in VRU_CLASSES:
                    vru_mask.loc[idx] = True
                    break

    n_vru_events = int(vru_mask.sum())
    denom = max(motorized_count + vru_count, 1)
    return {
        "total_conflicts": int(n_events),
        "high_risk_conflicts": n_high,
        "vru_conflicts": n_vru_events,
        "conflicts_per_1k_vehicles": round(n_events * 1000.0 / denom, 1),
        "high_risk_per_1k_vehicles": round(n_high * 1000.0 / denom, 1),
        "vru_conflicts_per_100_vrus": round(n_vru_events * 100.0 / vru_count, 1) if vru_count > 0 else 0.0,
    }


def _detect_wrong_way(
    non_ego: pd.DataFrame,
    track_cls: dict[tuple[str, Any], str],
) -> list[dict[str, Any]]:
    """Detect non-pedestrian tracks (>= 5 samples >= 2.0 m/s) opposing dominant corridor flow."""
    if non_ego.empty:
        return []

    moving = non_ego[non_ego["speed"] >= 2.0]
    if moving.empty:
        return []

    # Summarize coherent moving tracks per scene.
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for key, grp in moving.groupby("_key", sort=False):
        cls_name = track_cls.get(key, "car")
        if cls_name == "person" or len(grp) < 5:
            continue
        hx = np.cos(grp["heading"].to_numpy(dtype=float))
        hy = np.sin(grp["heading"].to_numpy(dtype=float))
        mx, my = float(np.mean(hx)), float(np.mean(hy))
        r_len = math.hypot(mx, my)
        if r_len < 0.7:
            continue
        theta = math.atan2(my, mx)
        by_scene.setdefault(key[0], []).append({
            "key": key,
            "track_id": key[1],
            "cls": cls_name,
            "theta": theta,
            "u": np.array([math.cos(theta), math.sin(theta)], dtype=float),
            "n": np.array([-math.sin(theta), math.cos(theta)], dtype=float),
            "cx": float(grp["x"].mean()),
            "cy": float(grp["y"].mean()),
            "t": float(grp["t"].iloc[0]),
            "x": float(grp["x"].iloc[0]),
            "y": float(grp["y"].iloc[0]),
        })

    violations: list[dict[str, Any]] = []
    for scene_tracks in by_scene.values():
        if len(scene_tracks) < 3:
            continue
        for i, tr in enumerate(scene_tracks):
            n_same = 0
            n_opp = 0
            for j, other in enumerate(scene_tracks):
                diff_deg = abs(math.degrees(float(_wrap_angle(other["theta"] - tr["theta"]))))
                if diff_deg > 35.0 and diff_deg < 145.0:
                    continue
                dx = other["cx"] - tr["cx"]
                dy = other["cy"] - tr["cy"]
                lat = abs(dx * float(tr["n"][0]) + dy * float(tr["n"][1]))
                lon = abs(dx * float(tr["u"][0]) + dy * float(tr["u"][1]))
                if lat <= 2.2 and lon <= 120.0:
                    if diff_deg <= 35.0:
                        n_same += 1
                    elif diff_deg >= 145.0:
                        n_opp += 1
            if n_opp >= 2 and n_opp > n_same:
                violations.append({
                    "type": "wrong_way",
                    "severity": "high",
                    "t": round(tr["t"], 2),
                    "track_id": tr["track_id"],
                    "cls": tr["cls"],
                    "x": round(tr["x"], 2),
                    "y": round(tr["y"], 2),
                    "detail": f"{tr['cls']} #{tr['track_id']} traveling opposite to {n_opp} corridor tracks",
                })
    return violations


def _detect_hard_braking(
    non_ego: pd.DataFrame,
    parked_keys: set[tuple[str, Any]],
    track_cls: dict[tuple[str, Any], str],
) -> list[dict[str, Any]]:
    """Detect tracks with >= 2 consecutive frames of deceleration <= -4.5 m/s^2."""
    if non_ego.empty:
        return []

    violations: list[dict[str, Any]] = []
    for key, grp in non_ego.groupby("_key", sort=False):
        if key in parked_keys or len(grp) < 2:
            continue
        accel = grp["accel"].to_numpy(dtype=float)
        hard = accel <= -4.5
        if int(hard.sum()) < 2:
            continue
        # Require at least one contiguous burst of >= 2 frames to filter single-frame glitches.
        has_burst = bool(np.any(hard[:-1] & hard[1:]))
        if not has_burst:
            continue
        idx_min = int(np.argmin(accel))
        min_a = float(accel[idx_min])
        violations.append({
            "type": "hard_braking",
            "severity": "high" if min_a <= -6.0 else "medium",
            "t": round(float(grp["t"].iloc[idx_min]), 2),
            "track_id": key[1],
            "cls": track_cls.get(key, "car"),
            "x": round(float(grp["x"].iloc[idx_min]), 2),
            "y": round(float(grp["y"].iloc[idx_min]), 2),
            "detail": f"Hard braking burst (peak {min_a:.1f} m/s^2)",
        })
    return violations


def _detect_crosswalk_non_yield(
    non_ego: pd.DataFrame,
    zone_polys: list[np.ndarray],
    crosswalk_polys: list[np.ndarray],
) -> list[dict[str, Any]]:
    """Detect approaching motorized vehicles failing to decelerate for VRUs at TTC < 3.0 s.

    It is a crosswalk violation only where a crosswalk is configured; otherwise it is reported as a non-yield.
    """
    if non_ego.empty:
        return []

    vrus = non_ego[non_ego["cls"].isin(NON_MOTORIZED_VRU_CLASSES)]
    vehs = non_ego[
        (~non_ego["cls"].isin(NON_MOTORIZED_VRU_CLASSES))
        & (non_ego["speed"] >= 4.0)
        & (non_ego["accel"] > -0.5)
    ]
    if vrus.empty or vehs.empty:
        return []

    area = crosswalk_polys or zone_polys
    if area:
        vru_pts = vrus[["x", "y"]].to_numpy(dtype=float)
        vrus = vrus[_points_in_zones(vru_pts, area)]
        if vrus.empty:
            return []

    cols_veh = ["scene_id", "_t_key", "t", "track_id", "cls", "x", "y", "vx", "vy", "heading", "speed", "accel"]
    cols_vru = ["scene_id", "_t_key", "track_id", "cls", "x", "y", "vx", "vy"]
    pairs = vehs[cols_veh].merge(vrus[cols_vru], on=["scene_id", "_t_key"], suffixes=("_veh", "_vru"))
    pairs = pairs[pairs["track_id_veh"] != pairs["track_id_vru"]]
    if pairs.empty:
        return []

    dx = pairs["x_vru"].to_numpy(dtype=float) - pairs["x_veh"].to_numpy(dtype=float)
    dy = pairs["y_vru"].to_numpy(dtype=float) - pairs["y_veh"].to_numpy(dtype=float)
    hv = pairs["heading"].to_numpy(dtype=float)
    ca = np.cos(hv)
    sa = np.sin(hv)
    lon = dx * ca + dy * sa
    lat = -dx * sa + dy * ca

    dvx = pairs["vx_vru"].to_numpy(dtype=float) - pairs["vx_veh"].to_numpy(dtype=float)
    dvy = pairs["vy_vru"].to_numpy(dtype=float) - pairs["vy_veh"].to_numpy(dtype=float)
    ttc = _ttc_2d_vec(dx, dy, dvx, dvy, radius=2.5)

    hit = (lon > 0.0) & (np.abs(lat) <= 8.0) & (ttc < 3.0)
    if not np.any(hit):
        return []

    flagged = pairs.loc[hit].copy()
    flagged["ttc"] = ttc[hit]
    flagged = flagged.sort_values("ttc", kind="mergesort").drop_duplicates(
        ["scene_id", "track_id_veh", "track_id_vru"], keep="first"
    )

    violations: list[dict[str, Any]] = []
    for r in flagged.itertuples():
        violations.append({
            "type": "crosswalk_non_yield" if crosswalk_polys else "vru_non_yield",
            "severity": "high",
            "t": round(float(r.t), 2),
            "track_id": r.track_id_veh,
            "other_track_id": r.track_id_vru,
            "cls": str(r.cls_veh),
            "x": round(float(r.x_veh), 2),
            "y": round(float(r.y_veh), 2),
            "detail": (
                f"{r.cls_veh} #{r.track_id_veh} failed to yield to {r.cls_vru} #{r.track_id_vru} "
                f"(TTC {float(r.ttc):.2f} s, accel {float(r.accel):+.1f} m/s^2)"
            ),
        })
    return violations


def _detect_rolling_stops(
    non_ego: pd.DataFrame,
    track_cls: dict[tuple[str, Any], str],
    zone_polys: list[np.ndarray],
) -> list[dict[str, Any]]:
    """Detect motorized vehicles passing through zone_world at 0.7 < min_speed < 4.5 m/s."""
    if non_ego.empty or not zone_polys:
        return []

    motorized = non_ego[~non_ego["cls"].isin(VRU_CLASSES)]
    if motorized.empty:
        return []

    pts = motorized[["x", "y"]].to_numpy(dtype=float)
    in_zone = motorized[_points_in_zones(pts, zone_polys)]
    if in_zone.empty:
        return []

    violations: list[dict[str, Any]] = []
    for key, grp in in_zone.groupby("_key", sort=False):
        speeds = grp["speed"].to_numpy(dtype=float)
        idx_min = int(np.argmin(speeds))
        min_spd = float(speeds[idx_min])
        if 0.7 < min_spd < 4.5:
            cls_name = track_cls.get(key, "car")
            violations.append({
                "type": "rolling_stops",
                "severity": "low",
                "t": round(float(grp["t"].iloc[idx_min]), 2),
                "track_id": key[1],
                "cls": cls_name,
                "x": round(float(grp["x"].iloc[idx_min]), 2),
                "y": round(float(grp["y"].iloc[idx_min]), 2),
                "detail": f"Slow pass through zone, min speed {min_spd * 3.6:.1f} km/h (no stop control is configured)",
            })
    return violations


def _compute_compliance_violations(
    non_ego: pd.DataFrame,
    parked_keys: set[tuple[str, Any]],
    track_cls: dict[tuple[str, Any], str],
    zone_polys: list[np.ndarray],
    crosswalk_polys: list[np.ndarray],
) -> dict[str, Any]:
    ww = _detect_wrong_way(non_ego, track_cls)
    hb = _detect_hard_braking(non_ego, parked_keys, track_cls)
    cny = _detect_crosswalk_non_yield(non_ego, zone_polys, crosswalk_polys)
    rs = _detect_rolling_stops(non_ego, track_cls, zone_polys)

    all_events = ww + hb + cny + rs
    sev_rank = {"high": 0, "medium": 1, "low": 2}
    all_events.sort(key=lambda e: (sev_rank.get(e.get("severity", "medium"), 2), e["t"], str(e["track_id"])))

    counts = {
        "wrong_way": len(ww),
        "hard_braking": len(hb),
        "crosswalk_non_yield": len(cny) if crosswalk_polys else None,      # None: no crosswalk to judge against
        "vru_non_yield": 0 if crosswalk_polys else len(cny),
        "rolling_stops": len(rs),
    }
    return {
        "total_violations": int(len(all_events)),
        "counts": counts,
        "events": all_events[:25],
    }


def _compute_time_series(
    all_valid: pd.DataFrame,
    non_ego: pd.DataFrame,
    parked_keys: set[tuple[str, Any]],
) -> list[dict[str, Any]]:
    if all_valid.empty:
        return []

    t_min = float(all_valid["t"].min())
    t_max = float(all_valid["t"].max())
    span = max(0.0, t_max - t_min)
    bin_s = float(max(1.0, round(span / 20.0))) if span > 0.0 else 5.0
    n_bins = max(1, int(math.ceil(span / bin_s))) if span > 0.0 else 1

    if non_ego.empty:
        return [
            {
                "t": round(t_min + i * bin_s, 2),
                "active_users": 0,
                "mean_speed_kmh": 0.0,
                "flow_vph": 0.0,
            }
            for i in range(n_bins)
        ]

    work = non_ego[["_key", "t", "speed"]].copy()
    bin_idx = np.floor((work["t"].to_numpy(dtype=float) - t_min) / bin_s + 1e-9).astype(int)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    work["_bin"] = bin_idx
    # flow counts each moving vehicle once, in the bin where it first appears
    moving = non_ego[(~non_ego["_key"].isin(parked_keys)) & (~non_ego["cls"].isin(NON_MOTORIZED_VRU_CLASSES))]
    first_seen = moving.groupby("_key", sort=False)["t"].min().to_numpy(dtype=float)
    arrival_bins = np.clip(np.floor((first_seen - t_min) / bin_s + 1e-9).astype(int), 0, n_bins - 1)
    arrivals = np.bincount(arrival_bins, minlength=n_bins)
    work["_flowing"] = (~work["_key"].isin(parked_keys)) & (work["speed"] >= PARKED_SPEED_MPS)

    users_per_bin = work.groupby("_bin", sort=False)["_key"].nunique().to_dict()
    flowing_df = work[work["_flowing"]]
    speed_per_bin = (flowing_df.groupby("_bin", sort=False)["speed"].mean() * 3.6).to_dict() if not flowing_df.empty else {}

    out: list[dict[str, Any]] = []
    for i in range(n_bins):
        active = int(users_per_bin.get(i, 0))
        mean_v = round(float(speed_per_bin[i]), 2) if i in speed_per_bin else 0.0
        out.append({
            "t": round(t_min + i * bin_s, 2),
            "active_users": active,
            "mean_speed_kmh": mean_v,
            "flow_vph": round(int(arrivals[i]) * (3600.0 / bin_s), 1),
        })
    return out


def compute_traffic_analytics(
    traj: pd.DataFrame,
    events: pd.DataFrame | None = None,
    tripwires: list[dict] | None = None,
    zone_world: list | None = None,
    crosswalks: list | None = None,
    duration_s: float | None = None,
    speed_limit_kmh: float = 50.0,
) -> dict[str, Any]:
    """Compute systemic traffic engineering telemetry from ground-plane trajectories.

    Parameters
    ----------
    traj:
        Trajectory DataFrame following ``TRAJ_COLUMNS`` (ego ``track_id == 0`` excluded
        from external user counts, speeds, headways, TMCs, and violations).
    events:
        Optional conflict events DataFrame used for exposure-normalized safety rates.
    tripwires:
        Optional list of virtual counting gates ``[{"name": str, "p1": [x, y], "p2": [x, y]}, ...]``.
        When empty or ``None``, 4-quadrant approach/departure corridors (N/S/E/W) are derived.
    zone_world:
        Optional junction/crosswalk polygon ``[[x, y], ...]`` or list of polygons in metres.
    speed_limit_kmh:
        Posted speed limit (km/h) for speeding compliance evaluation.

    Returns
    -------
    dict[str, Any]
        Strictly JSON-serializable dictionary covering volume & mix, speeds, headways,
        turning movements, exposure rates, compliance violations, and time series.
    """
    all_valid, non_ego, tracked_s = _prepare_trajectories(traj)
    duration_s = float(duration_s) if duration_s else tracked_s      # the footage is the exposure, when it is known
    track_cls = _track_mode_classes(non_ego)
    parked_keys = _parked_track_keys(non_ego)
    zone_polys = _normalize_zones(zone_world)

    moving_vehicles = sum(1 for key, cls_name in track_cls.items() if cls_name not in NON_MOTORIZED_VRU_CLASSES and key not in parked_keys)
    volume_and_mix = _compute_volume_and_mix(track_cls, duration_s, moving_vehicles)
    speeds_kmh = _compute_speeds(non_ego, parked_keys, speed_limit_kmh)
    headways = _compute_headways(non_ego)
    turning_movements = _compute_turning_movements(non_ego, parked_keys, track_cls, tripwires)
    exposure_rates = _compute_exposure_rates(
        events,
        track_cls,
        volume_and_mix["motorized_count"],
        volume_and_mix["vru_count"],
    )
    compliance_violations = _compute_compliance_violations(
        non_ego, parked_keys, track_cls, zone_polys, _normalize_zones(crosswalks))
    time_series = _compute_time_series(all_valid, non_ego, parked_keys)

    return _sanitize_json({
        "volume_and_mix": volume_and_mix,
        "speeds_kmh": speeds_kmh,
        "headways": headways,
        "turning_movements": turning_movements,
        "exposure_rates": exposure_rates,
        "compliance_violations": compliance_violations,
        "time_series": time_series,
    })
