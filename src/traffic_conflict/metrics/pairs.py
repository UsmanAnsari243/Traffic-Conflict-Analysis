"""Builds pairwise interaction rows (one per pair per timestep) from trajectories with uncertainty propagation
and opposing-carriageway / horizon-compression geometric validity gates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..tracking.tracker import CLASS_DIMENSIONS_M
from .ttc import (
    collision_probability_2d,
    drac_2d,
    mttc_2d,
    ttc_2d,
    ttc_obb_2d,
    ttc_uncertainty_2d,
)

# Pair states whose distance or motion could not be measured. Parked and opposing-carriageway pairs were
# measured and found not to be conflicts, so they are not listed.
UNMEASURABLE_PAIR_STATES = ("out_of_range", "geometrically_inconsistent", "horizon_compressed")

OPTIONAL_TRAJ_COLS = (
    "display_id",
    "range_m",
    "pos_sigma_m",
    "x_sigma_m",
    "y_sigma_m",
    "vel_sigma_mps",
    "pos_confidence",
    "vel_confidence",
    "measurement_validity",
    "near_horizon",
    "parked",
    "motion_regime",
    "x1",
    "y1",
    "x2",
    "y2",
)


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _candidate_pair_arrays(a: pd.DataFrame, max_dist: float):
    """Collect (ia, ib, dx, dy, distance) within each (scene_id, frame, t) without N^2 DataFrame explosion."""
    n = len(a)
    if n < 2:
        empty_i = np.empty(0, dtype=np.intp)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, empty_f, empty_f, empty_f

    sc = a["scene_id"].to_numpy()
    fr = a["frame"].to_numpy()
    tv = a["t"].to_numpy()
    tid = a["track_id"].to_numpy()
    xv = a["x"].to_numpy(dtype=np.float64, copy=False)
    yv = a["y"].to_numpy(dtype=np.float64, copy=False)

    t_diff = (tv[1:] != tv[:-1]) & ~(np.isnan(tv[1:]) & np.isnan(tv[:-1]))
    changed = (sc[1:] != sc[:-1]) | (fr[1:] != fr[:-1]) | t_diff
    boundaries = np.flatnonzero(changed) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))

    ia_parts: list[np.ndarray] = []
    ib_parts: list[np.ndarray] = []
    dx_parts: list[np.ndarray] = []
    dy_parts: list[np.ndarray] = []
    dist_parts: list[np.ndarray] = []
    triu_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for s, e in zip(starts.tolist(), ends.tolist()):
        k = e - s
        if k < 2:
            continue
        xs, ys, ts = xv[s:e], yv[s:e], tid[s:e]
        if k <= 256:
            iu, ju = triu_cache.get(k, (None, None))
            if iu is None:
                iu, ju = np.triu_indices(k, 1)
                triu_cache[k] = (iu, ju)
            dx = xs[ju] - xs[iu]
            dy = ys[ju] - ys[iu]
            sub = np.flatnonzero((ts[iu] < ts[ju]) & (np.abs(dx) < max_dist) & (np.abs(dy) < max_dist))
            if not len(sub):
                continue
            d_sub = np.hypot(dx[sub], dy[sub])
            hit = np.flatnonzero(d_sub < max_dist)
            if len(hit):
                sel = sub[hit]
                ia_parts.append(s + iu[sel])
                ib_parts.append(s + ju[sel])
                dx_parts.append(dx[sel])
                dy_parts.append(dy[sel])
                dist_parts.append(d_sub[hit])
        else:
            for i in range(k - 1):
                dx = xs[i + 1 :] - xs[i]
                dy = ys[i + 1 :] - ys[i]
                sub = np.flatnonzero((ts[i] < ts[i + 1 :]) & (np.abs(dx) < max_dist) & (np.abs(dy) < max_dist))
                if not len(sub):
                    continue
                d_sub = np.hypot(dx[sub], dy[sub])
                hit = np.flatnonzero(d_sub < max_dist)
                if len(hit):
                    sel = sub[hit]
                    ia_parts.append(np.full(len(sel), s + i, dtype=np.intp))
                    ib_parts.append(s + i + 1 + sel)
                    dx_parts.append(dx[sel])
                    dy_parts.append(dy[sel])
                    dist_parts.append(d_sub[hit])

    if not ia_parts:
        empty_i = np.empty(0, dtype=np.intp)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, empty_f, empty_f, empty_f
    return (
        np.concatenate(ia_parts),
        np.concatenate(ib_parts),
        np.concatenate(dx_parts),
        np.concatenate(dy_parts),
        np.concatenate(dist_parts),
    )


def _bbox_iou_2d(p: pd.DataFrame) -> np.ndarray:
    """Compute 2D image bounding-box IoU when pixel coordinates x1/y1/x2/y2 are present."""
    req = {"x1_a", "y1_a", "x2_a", "y2_a", "x1_b", "y1_b", "x2_b", "y2_b"}
    if not (req <= set(p.columns)) or len(p) == 0:
        return np.zeros(len(p), dtype=float)
    x1a, y1a, x2a, y2a = (p[c].to_numpy(dtype=float) for c in ("x1_a", "y1_a", "x2_a", "y2_a"))
    x1b, y1b, x2b, y2b = (p[c].to_numpy(dtype=float) for c in ("x1_b", "y1_b", "x2_b", "y2_b"))
    ix1, iy1 = np.maximum(x1a, x1b), np.maximum(y1a, y1b)
    ix2, iy2 = np.minimum(x2a, x2b), np.minimum(y2a, y2b)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, x2a - x1a) * np.maximum(0.0, y2a - y1a)
    area_b = np.maximum(0.0, x2b - x1b) * np.maximum(0.0, y2b - y1b)
    union = np.maximum(area_a + area_b - inter, 1e-6)
    return np.where((area_a > 0) & (area_b > 0), inter / union, 0.0)


def build_pairs(traj: pd.DataFrame, max_dist: float = 30.0, radius: float = 2.5) -> pd.DataFrame:
    keep = ["scene_id", "frame", "t", "track_id", "x", "y", "vx", "vy", "speed", "accel", "heading"]
    has_lc = "lane_change" in traj.columns          # simulation only: SUMO knows the lanes, a video does not
    has_cls = "cls" in traj.columns
    opt_present = [c for c in OPTIONAL_TRAJ_COLS if c in traj.columns]
    extra = (["lane_change"] if has_lc else []) + (["cls"] if has_cls else []) + opt_present
    a = traj[keep + extra]
    # an empty table arrives with object dtype; numpy ufuncs (isinf, hypot) then fail
    a = a.astype({c: float for c in ["t", "x", "y", "vx", "vy", "speed", "accel", "heading"]})
    if len(a) >= 2:
        a = a.sort_values(["scene_id", "frame", "t", "track_id"], kind="mergesort").reset_index(drop=True)
    ia, ib, dx_all, dy_all, dist_all = _candidate_pair_arrays(a, max_dist)

    other_cols = [c for c in a.columns if c not in ("scene_id", "frame", "t")]
    data = {
        "scene_id": a["scene_id"].to_numpy()[ia],
        "frame": a["frame"].to_numpy()[ia],
        "t": a["t"].to_numpy()[ia],
    }
    for col in other_cols:
        arr = a[col].to_numpy()
        data[f"{col}_a"] = arr[ia]
        data[f"{col}_b"] = arr[ib]
    data["dx"] = dx_all
    data["dy"] = dy_all
    data["distance"] = dist_all
    p = pd.DataFrame(data)
    del a

    dvx, dvy = p.vx_b - p.vx_a, p.vy_b - p.vy_a
    p["rel_speed"] = np.hypot(dvx, dvy)
    p["closing_speed"] = -(p.dx * dvx + p.dy * dvy) / p.distance.clip(lower=0.1)

    # Class-specific footprint dimensions and pair-specific collision radius
    if has_cls:
        cls_vals = set(p["cls_a"].tolist()) | set(p["cls_b"].tolist())
        dim_map = {c: CLASS_DIMENSIONS_M.get(str(c).lower(), (4.5, 1.8)) for c in cls_vals}
        dims_a = p["cls_a"].map(dim_map)
        dims_b = p["cls_b"].map(dim_map)
        len_a = np.fromiter((d[0] for d in dims_a), dtype=float, count=len(dims_a))
        wid_a = np.fromiter((d[1] for d in dims_a), dtype=float, count=len(dims_a))
        len_b = np.fromiter((d[0] for d in dims_b), dtype=float, count=len(dims_b))
        wid_b = np.fromiter((d[1] for d in dims_b), dtype=float, count=len(dims_b))
        pair_radius = np.minimum(float(radius), np.maximum(0.75, 0.5 * (wid_a + wid_b) * 1.15))
    else:
        len_a = len_b = 4.5
        wid_a = wid_b = 1.8
        pair_radius = np.full(len(p), float(radius), dtype=float)
    p["collision_radius"] = pair_radius

    # Relative geometry, seen from each road user in turn so that the track ids do not matter:
    # lon/lat are taken from whichever sees the smaller sideways offset, sideways closing speed is the larger.
    p["heading_diff"] = np.degrees(np.abs(wrap_angle(p.heading_b - p.heading_a)))
    views = []
    for heading, sign in ((p.heading_a, 1.0), (p.heading_b, -1.0)):
        ca, sa = np.cos(heading), np.sin(heading)
        lon = sign * (p.dx * ca + p.dy * sa)
        lat = sign * (-p.dx * sa + p.dy * ca)
        lat_v = sign * (-dvx * sa + dvy * ca)
        # 0 when the sideways gap is growing (a diverging pair is not cutting in)
        views.append((lon, lat, (-np.sign(lat) * lat_v).clip(lower=0)))
    from_a = views[0][1].abs() <= views[1][1].abs()
    p["lon"] = np.where(from_a, views[0][0], views[1][0])
    p["lat"] = np.where(from_a, views[0][1], views[1][1])
    p["lateral_closing"] = np.maximum(views[0][2], views[1][2])

    # Pairwise uncertainty propagation from perspective homography or synthetic exact baseline
    if "pos_sigma_m_a" in p.columns and "pos_sigma_m_b" in p.columns:
        sig_pa = np.nan_to_num(p["pos_sigma_m_a"].to_numpy(dtype=float), nan=0.25)
        sig_pb = np.nan_to_num(p["pos_sigma_m_b"].to_numpy(dtype=float), nan=0.25)
        dist_sigma = np.hypot(sig_pa, sig_pb)
    else:
        dist_sigma = np.full(len(p), 0.25, dtype=float)

    if "vel_sigma_mps_a" in p.columns and "vel_sigma_mps_b" in p.columns:
        sig_va = np.nan_to_num(p["vel_sigma_mps_a"].to_numpy(dtype=float), nan=0.20)
        sig_vb = np.nan_to_num(p["vel_sigma_mps_b"].to_numpy(dtype=float), nan=0.20)
        vel_sigma = np.hypot(sig_va, sig_vb)
    else:
        vel_sigma = np.full(len(p), 0.20, dtype=float)

    p["distance_sigma_m"] = np.round(dist_sigma, 3)
    p["vel_rel_sigma_mps"] = np.round(vel_sigma, 3)

    near_hor = np.zeros(len(p), dtype=bool)
    if "near_horizon_a" in p.columns and "near_horizon_b" in p.columns:
        near_hor = p["near_horizon_a"].astype(bool).to_numpy() | p["near_horizon_b"].astype(bool).to_numpy()

    parked_a = p["parked_a"].astype(bool).to_numpy() if "parked_a" in p.columns else (p["speed_a"].to_numpy() < 0.3)
    parked_b = p["parked_b"].astype(bool).to_numpy() if "parked_b" in p.columns else (p["speed_b"].to_numpy() < 0.3)
    has_parked_col = ("parked_a" in p.columns) and ("parked_b" in p.columns)

    is_ego_pair = (p["track_id_a"].to_numpy() == 0) | (p["track_id_b"].to_numpy() == 0)
    dist_from_ego = np.hypot(0.5 * (p["x_a"].to_numpy() + p["x_b"].to_numpy()),
                             0.5 * (p["y_a"].to_numpy() + p["y_b"].to_numpy()))
    if "range_m_a" in p.columns and "range_m_b" in p.columns:    # video: distance from the camera in that frame
        rng = 0.5 * (p["range_m_a"].to_numpy(dtype=float) + p["range_m_b"].to_numpy(dtype=float))
        dist_from_ego = np.where(np.isfinite(rng), rng, dist_from_ego)
    box_iou = _bbox_iou_2d(p)
    box_cols = [f"{c}_{side}" for c in ("x1", "y1", "x2", "y2") for side in ("a", "b")]
    # per row: the synthetic host vehicle has no box, which is not the same as two boxes apart
    has_boxes = (np.isfinite(p[box_cols].to_numpy(dtype=float)).all(axis=1)
                 if set(box_cols) <= set(p.columns) else np.zeros(len(p), dtype=bool))

    hd_arr = p["heading_diff"].to_numpy(dtype=float)
    abs_lat_arr = np.abs(p["lat"].to_numpy(dtype=float))
    lat_close_arr = p["lateral_closing"].to_numpy(dtype=float)
    dist_arr = p["distance"].to_numpy(dtype=float)

    # Detect separated opposing/parallel carriageways or horizon-compressed non-overlapping far-field pairs.
    # Calibrated exact-world close passes (lat < 4.2m with low uncertainty, e.g. 2.8m single-road pass) remain valid,
    # whereas opposing traffic across wide medians (|lat| >= 4.2m) or under high perspective uncertainty
    # (near_horizon / dist_sigma >= 1.5m / non-overlapping 2D boxes with no lateral convergence) is separated.
    opposing_separated = (
        (hd_arr >= 130.0)
        & (
            ((abs_lat_arr >= 4.2) & (lat_close_arr < 0.8))
            | ((near_hor | (dist_sigma >= 1.5)) & (abs_lat_arr >= 2.2) & (lat_close_arr < 0.8))
            | ((~is_ego_pair) & has_boxes & (box_iou < 0.02) & (lat_close_arr < 1.0) & ((abs_lat_arr >= 2.2) | (dist_sigma >= 1.2) | near_hor))
        )
    )
    far_horizon_compressed = (
        (~is_ego_pair)
        & (near_hor | (dist_sigma > 2.5) | (dist_from_ego > 25.0))
        & (
            (has_boxes & (box_iou < 0.01) & (dist_arr < 1.5 * dist_sigma + pair_radius))
            | ((dist_sigma > 2.8) & (dist_arr < 1.35 * dist_sigma + pair_radius) & (lat_close_arr < 0.8))
        )
    )
    carriageway_sep = opposing_separated | far_horizon_compressed
    both_parked = has_parked_col & parked_a & parked_b
    non_colliding_gate = carriageway_sep | both_parked
    p["carriageway_separated"] = carriageway_sep

    t2d = ttc_2d(p.dx, p.dy, dvx, dvy, pair_radius)
    t2d = np.where(non_colliding_gate, np.inf, t2d)
    p["ttc_2d"] = t2d

    rv2 = (dvx**2 + dvy**2).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        t_star = np.where(rv2 > 1e-9, -(p.dx * dvx + p.dy * dvy).to_numpy() / rv2, 0.0)
    t_star = np.clip(t_star, 0.0, None)
    p["t_closest"] = t_star
    p["miss_distance"] = np.hypot(p.dx + dvx * t_star, p.dy + dvy * t_star)   # closest approach if nothing changes

    # Only fall back to radial clearance TTC when predicted closest approach lies inside a tight
    # near-miss corridor (<= 1.25 * pair_radius). Opposing/adjacent-lane passes keep ttc = inf.
    t_corridor = np.where(
        (~non_colliding_gate) & (p["miss_distance"] < pair_radius * 1.25) & (p["closing_speed"] > 1.0),
        np.maximum(p["distance"] - pair_radius, 0.0) / p["closing_speed"].clip(lower=0.1),
        np.inf,
    )
    p["ttc"] = np.where(np.isfinite(t2d), t2d, t_corridor)

    # Class-specific oriented-box TTC, acceleration-aware MTTC, DRAC, and continuous collision probability
    p["ttc_obb"] = ttc_obb_2d(
        p.dx, p.dy, dvx, dvy, p.heading_a, p.heading_b,
        len_a, wid_a, len_b, wid_b,
        dist_sigma_m=dist_sigma,
        carriageway_separated=non_colliding_gate,
    )
    ax_a = p.accel_a * np.cos(p.heading_a)
    ay_a = p.accel_a * np.sin(p.heading_a)
    ax_b = p.accel_b * np.cos(p.heading_b)
    ay_b = p.accel_b * np.sin(p.heading_b)
    rel_accel_los = -((p.dx * (ax_b - ax_a) + p.dy * (ay_b - ay_a)) / p.distance.clip(lower=0.1))
    p["mttc"] = mttc_2d(
        p.distance, p.closing_speed, rel_accel_los, t2d, p.miss_distance, pair_radius,
        dist_sigma_m=dist_sigma,
        carriageway_separated=non_colliding_gate,
    )
    p["drac"] = np.where(
        non_colliding_gate,
        0.0,
        drac_2d(p.distance, p.closing_speed, t2d, p.miss_distance, pair_radius),
    )
    p["collision_prob"] = np.where(
        non_colliding_gate,
        0.0,
        collision_probability_2d(t2d, p.miss_distance, p.t_closest, p.closing_speed, pair_radius),
    )

    # First-order TTC uncertainty and pairwise confidence
    ttc_min_finite = np.minimum(np.minimum(p["ttc"].to_numpy(), p["ttc_obb"].to_numpy()), p["mttc"].to_numpy())
    ttc_sig, ttc_conf = ttc_uncertainty_2d(
        p["distance"].to_numpy(),
        p["closing_speed"].to_numpy(),
        dist_sigma_m=dist_sigma,
        vel_sigma_mps=vel_sigma,
        ttc_val=ttc_min_finite,
    )
    if "pos_confidence_a" in p.columns and "pos_confidence_b" in p.columns:
        pca = np.nan_to_num(p["pos_confidence_a"].to_numpy(dtype=float), nan=0.9)
        pcb = np.nan_to_num(p["pos_confidence_b"].to_numpy(dtype=float), nan=0.9)
        pair_conf = np.clip(np.sqrt(np.clip(pca * pcb, 0.0, 1.0)) * (0.5 + 0.5 * ttc_conf), 0.0, 1.0)
    else:
        pair_conf = ttc_conf

    p["ttc_sigma_s"] = np.round(ttc_sig, 3)
    p["pair_confidence"] = np.round(pair_conf, 3)

    # Categorical pair validity status
    parked_non_coll = (
        (parked_a & parked_b)
        | (
            has_parked_col
            & (parked_a | parked_b)
            & (np.isinf(p["ttc_2d"].to_numpy()))
            & ((abs_lat_arr > 1.4) | (p["closing_speed"].to_numpy() < 1.5))
        )
    )
    has_mv = ("measurement_validity_a" in p.columns) and ("measurement_validity_b" in p.columns)
    track_geom_inc = (
        (p["measurement_validity_a"].astype(str).to_numpy() == "geometrically_inconsistent")
        | (p["measurement_validity_b"].astype(str).to_numpy() == "geometrically_inconsistent")
    ) if has_mv else np.zeros(len(p), dtype=bool)
    track_out_of_range = (
        (p["measurement_validity_a"].astype(str).to_numpy() == "out_of_range")
        | (p["measurement_validity_b"].astype(str).to_numpy() == "out_of_range")
    ) if has_mv else np.zeros(len(p), dtype=bool)
    non_touching = ~has_boxes | (box_iou < 0.02)
    unreliable_ego_target = (
        is_ego_pair
        & track_geom_inc
        & non_touching
        & ((pair_conf < 0.58) | (dist_sigma >= 1.5))
    )
    geom_inconsistent = (
        (has_boxes & (box_iou == 0.0) & (dist_arr < pair_radius * 0.9) & (dist_sigma > 1.5))
        | (track_geom_inc & (~is_ego_pair) & non_touching)
        | unreliable_ego_target
    )
    low_conf = (pair_conf < 0.38) | (near_hor & (dist_sigma > 3.2))

    p["pair_validity"] = np.select(
        [
            opposing_separated,
            far_horizon_compressed,
            track_out_of_range,
            geom_inconsistent,
            parked_non_coll,
            low_conf,
        ],
        [
            "opposing_carriageway_separated",
            "horizon_compressed",
            "out_of_range",
            "geometrically_inconsistent",
            "parked_non_collision",
            "low_confidence",
        ],
        default="valid",
    )

    p["max_decel"] = -np.minimum(np.minimum(p.accel_a, p.accel_b), 0)
    p["density"] = p.groupby(["scene_id", "frame"]).track_id_a.transform("size")
    if has_lc:
        p["lane_change"] = np.maximum(p.lane_change_a, p.lane_change_b)   # either vehicle changed lane in the last 2 s
    p["pair_id"] = p.track_id_a.astype(str) + "_" + p.track_id_b.astype(str)
    return p.reset_index(drop=True)
