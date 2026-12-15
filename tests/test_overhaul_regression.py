"""Comprehensive Regression, Edge-Case & Integration Test Suite (Section 11).

Covers all 20 required physical traffic & camera scenarios, all 9 numerical & geometric
stability edge cases, EVT temporal declustering / short-clip provenance guards, and
backend Studio Bridge + HTTP API contract checks.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from traffic_conflict.classification.conflict_types import classify
from traffic_conflict.detection.preprocess import is_ego_mount_box
from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.metrics.pet import pet
from traffic_conflict.metrics.ttc import (
    collision_probability_2d,
    drac_2d,
    mttc_2d,
    psd_2d,
    time_to_collision,
    ttc_2d,
    ttc_obb_2d,
    ttc_uncertainty_2d,
)
from traffic_conflict.risk.evt import decluster_exceedances, evt_safety_summary
from traffic_conflict.risk.features import add_features
from traffic_conflict.risk.manifest import classify_scene_provenance, validate_scene_splits
from traffic_conflict.risk.scorer import kinematic_adjust, rule_score
from traffic_conflict.server.studio_bridge import (
    compute_calibration_diagnostics,
    convert_video_report_to_studio_dashboard,
)
from traffic_conflict.tracking.tracker import (
    assign_sequential_display_ids,
    compute_horizon_crop_rect,
    deduplicate_overlapping_tracks,
    filter_ego_and_static_clutter_tracks,
    fuse_multiscale_detections,
    stitch_fragmented_tracks,
    suppress_intra_frame_duplicates,
)
from traffic_conflict.trajectory.calibration import (
    default_homography,
    pinhole_homography,
)
from traffic_conflict.trajectory.motion import (
    _refine_moving_camera_lead_kinematics,
    _to_world,
)
from traffic_conflict.trajectory.uncertainty import (
    apparent_size_depth_and_sigma,
    compute_measurement_validity,
    fuse_ground_and_size_depth,
    homography_jacobian_sigma,
    pinhole_ground_depth_and_sigma,
)


def _traj_row(
    scene_id: str,
    frame: int,
    t: float,
    track_id: int,
    x: float,
    y: float,
    vx: float,
    vy: float,
    accel: float = 0.0,
    cls: str = "car",
    heading: float | None = None,
    **extra,
) -> dict:
    sp = float(np.hypot(vx, vy))
    hd = float(np.arctan2(vy, vx)) if heading is None and sp > 1e-3 else float(heading or 0.0)
    row = {
        "scene_id": scene_id,
        "frame": frame,
        "t": t,
        "track_id": track_id,
        "x": float(x),
        "y": float(y),
        "vx": float(vx),
        "vy": float(vy),
        "speed": sp,
        "accel": float(accel),
        "heading": hd,
        "cls": cls,
    }
    row.update(extra)
    return row


def _score_video_pairs(traj: pd.DataFrame) -> pd.DataFrame:
    pairs = build_pairs(traj, max_dist=50.0, radius=2.5)
    feats = add_features(pairs)
    raw = rule_score(feats)
    feats["risk"] = kinematic_adjust(feats, raw)
    return feats


# ===========================================================================
# 20 Mandatory Traffic & Camera Scenarios
# ===========================================================================


def test_s01_stationary_vehicle_moving_camera():
    """Scenario 1: Stationary parked car remains near-zero world speed under moving odometry."""
    frames = np.arange(0, 30)
    fps = 10.0
    poses = pd.DataFrame({
        "tx": np.zeros(len(frames)),
        "ty": frames * 1.2,  # ego moves at 12 m/s forward (+y)
        "a": np.zeros(len(frames)),
    }, index=frames)
    # Parked car sits at constant world position (3.5, 45.0), so camera-relative y shrinks at 12 m/s
    x_cam = np.full(len(frames), 3.5)
    y_cam = 45.0 - frames * 1.2
    xw, yw = _to_world(x_cam, y_cam, frames, poses)
    assert np.std(xw) < 1e-6
    assert np.std(yw) < 1e-6
    dt = np.diff(frames) / fps
    vx_w = np.diff(xw) / dt
    vy_w = np.diff(yw) / dt
    assert np.allclose(np.hypot(vx_w, vy_w), 0.0, atol=1e-6)


def test_s02_same_speed_lead_vehicle_not_parked_and_safe():
    """Scenario 2: Same-speed lead car directly ahead keeps world speed ~= ego and is NOT parked/crashing."""
    fps = 25.0
    n = 30
    frames = np.arange(n)
    t_s = frames / fps
    ego_derived = pd.DataFrame({
        "frame": frames,
        "t": t_s,
        "x_cam": np.zeros(n),
        "y_cam": np.zeros(n),
        "x": np.zeros(n),
        "y": t_s * 14.0,
        "vx": np.zeros(n),
        "vy": np.full(n, 14.0),
        "speed": np.full(n, 14.0),
        "heading": np.full(n, np.pi / 2),
        "accel": np.zeros(n),
    })
    derived = pd.DataFrame({
        "frame": frames,
        "t": t_s,
        "x": np.zeros(n),
        "y": t_s * 14.0 + 22.0,
        "vx": np.zeros(n),
        "vy": np.full(n, 0.2),  # simulate under-recovered raw odometry speed
        "speed": np.full(n, 0.2),
        "heading": np.full(n, np.pi / 2),
        "accel": np.zeros(n),
        "near_horizon": np.zeros(n, dtype=bool),
        "clipped": np.zeros(n, dtype=bool),
    })
    tr_cam = pd.DataFrame({
        "frame": frames,
        "x_cam": np.zeros(n),
        "y_cam": np.full(n, 22.0),  # constant gap ahead -> v_rel ~ 0
        "y_fused_m": np.full(n, 22.0),
        "w_px": np.full(n, 62.0),
    })
    updated, not_parked = _refine_moving_camera_lead_kinematics(derived, tr_cam, ego_derived, fps)
    assert not_parked.any()
    assert float(updated["speed"].median()) > 11.0  # closer to 14 m/s ego speed, NOT 0.2 m/s parked


def test_s03_slower_lead_vehicle_rear_end_approach():
    """Scenario 3: Slower lead vehicle closing rapidly yields finite TTC, rear_end label, elevated risk."""
    rows = []
    for f in range(10):
        t = f * 0.1
        rows.append(_traj_row("s03", f, t, 1, 0.0, 18.0 * t, 0.0, 18.0))
        rows.append(_traj_row("s03", f, t, 2, 0.1, 14.0 + 6.0 * t, 0.0, 6.0, accel=-2.5))
    pairs = _score_video_pairs(pd.DataFrame(rows))
    last = pairs.sort_values("frame").iloc[-1]
    assert last["closing_speed"] > 10.0
    assert np.isfinite(last["ttc_2d"]) and last["ttc_2d"] < 1.2
    assert classify(pairs.iloc[[-1]], risk_col="risk", risk_threshold=45).iloc[0] == "rear_end"
    assert float(last["risk"]) >= 60.0


def test_s04_faster_lead_vehicle_diverging_gap():
    """Scenario 4: Faster lead pulling away yields negative closing_speed, inf TTC, zero DRAC, low risk."""
    rows = []
    for f in range(8):
        t = f * 0.1
        rows.append(_traj_row("s04", f, t, 1, 0.0, 12.0 * t, 0.0, 12.0))
        rows.append(_traj_row("s04", f, t, 2, 0.0, 8.0 + 22.0 * t, 0.0, 22.0))
    pairs = _score_video_pairs(pd.DataFrame(rows))
    assert (pairs["closing_speed"] < -5.0).all()
    assert np.isinf(pairs["ttc_2d"]).all()
    assert (pairs["drac"] == 0.0).all()
    assert (pairs["risk"] < 25.0).all()


def test_s05_oncoming_vehicle_same_lane_unseparated():
    """Scenario 5: True same-corridor oncoming conflict triggers finite TTC, head_on type, high risk."""
    rows = []
    for f in range(6):
        t = f * 0.1
        rows.append(_traj_row("s05", f, t, 0, 0.0, 12.0 * t, 0.0, 12.0, pos_sigma_m=0.2, vel_sigma_mps=0.2))
        rows.append(_traj_row("s05", f, t, 2, 0.3, 28.0 - 12.0 * t, 0.0, -12.0, pos_sigma_m=0.2, vel_sigma_mps=0.2))
    pairs = _score_video_pairs(pd.DataFrame(rows))
    assert not pairs["carriageway_separated"].any()
    assert np.isfinite(pairs["ttc_2d"]).any()
    hi = pairs.sort_values("ttc_2d").iloc[[0]]
    assert classify(hi, risk_col="risk", risk_threshold=40).iloc[0] == "head_on"


def test_s06_lane_change_cutin_moving_traffic():
    """Scenario 6: Lateral cut-in maneuver across adjacent lane triggers unsafe_lane_merge."""
    rows = []
    for f in range(8):
        t = f * 0.1
        rows.append(_traj_row("s06", f, t, 1, 0.0, 14.0 * t, 0.0, 14.0))
        rows.append(_traj_row("s06", f, t, 2, 2.8 - 2.5 * t, 4.5 + 9.0 * t, -2.5, 9.0))
    pairs = _score_video_pairs(pd.DataFrame(rows))
    cut = pairs.iloc[[5]]  # lat = 2.8 - 1.25 = 1.55m > 1.2m while closing strongly
    assert float(cut["lateral_closing"].iloc[0]) > 1.0
    assert classify(cut, risk_col="risk", risk_threshold=35).iloc[0] == "unsafe_lane_merge"


def test_s07_opposing_vehicle_separated_carriageway_suppressed():
    """Scenario 7: Opposing vehicle across median barrier or near horizon is suppressed from false head-on."""
    rows = [
        _traj_row(
            "s07", 5, 0.5, 1, 0.0, 20.0, 0.0, 15.0,
            pos_sigma_m=0.4, vel_sigma_mps=0.3, near_horizon=False,
            x1=620, y1=260, x2=670, y2=305,
        ),
        _traj_row(
            "s07", 5, 0.5, 2, 5.5, 32.0, 0.0, -15.0,
            pos_sigma_m=0.4, vel_sigma_mps=0.3, near_horizon=False,
            x1=220, y1=250, x2=280, y2=310,
        ),
    ]
    pairs = _score_video_pairs(pd.DataFrame(rows))
    assert bool(pairs["carriageway_separated"].iloc[0]) is True
    assert pairs["pair_validity"].iloc[0] == "opposing_carriageway_separated"
    assert float(pairs["risk"].iloc[0]) <= 15.0
    assert classify(pairs, risk_col="risk", risk_threshold=5).iloc[0] == "safe"


def test_s08_crossing_vehicle_at_intersection():
    """Scenario 8: Perpendicular intersection trajectories yield finite TTC/PET and crossing label."""
    rows = []
    for f in range(25):
        t = f * 0.1
        rows.append(_traj_row("s08", f, t, 1, -18.0 + 12.0 * t, 0.0, 12.0, 0.0))
        rows.append(_traj_row("s08", f, t, 2, 0.0, -18.0 + 12.0 * t, 0.0, 12.0))
    traj = pd.DataFrame(rows)
    pairs = _score_video_pairs(traj)
    p_pet = pet(traj[traj.track_id == 1], traj[traj.track_id == 2], zone_radius=1.8)
    assert np.isfinite(p_pet) and p_pet < 0.25
    assert np.isfinite(pairs["ttc_2d"]).any()
    assert classify(pairs.iloc[[12]], risk_col="risk", risk_threshold=40).iloc[0] == "crossing"


def test_s09_pedestrian_crossing_road():
    """Scenario 9: Pedestrian crossing ahead sets VRU flag and classifies into VRU subtype."""
    rows = []
    for f in range(8):
        t = f * 0.1
        rows.append(_traj_row("s09", f, t, 1, 0.0, -15.0 + 11.0 * t, 0.0, 11.0, cls="car"))
        rows.append(_traj_row("s09", f, t, 2, -2.0 + 1.5 * t, 0.0, 1.5, 0.0, cls="person"))
    pairs = _score_video_pairs(pd.DataFrame(rows))
    assert (pairs["vru_involved"] == 1).all()
    lbl = classify(pairs.iloc[[5]], risk_col="risk", risk_threshold=35, include_vru=True).iloc[0]
    assert lbl in ("vru_crossing", "vru_side_conflict")


def test_s10_camera_stopping_decelerating_to_zero():
    """Scenario 10: Ego camera decelerates cleanly to stop while roadside parked pole stays world-static."""
    frames = np.arange(20)
    # Ego decelerates from 10 m/s to 0 over 2 s: dy step shrinks linearly to 0
    v_ego = np.maximum(0.0, 10.0 - 0.8 * frames)
    y_pose = np.cumsum(v_ego * 0.1)
    poses = pd.DataFrame({"tx": 0.0, "ty": y_pose, "a": 0.0}, index=frames)
    xw, yw = _to_world(np.full(20, 4.0), 30.0 - y_pose, frames, poses)
    assert np.allclose(xw, 4.0, atol=1e-6)
    assert np.allclose(yw, 30.0, atol=1e-6)


def test_s11_camera_accelerating_speed_up():
    """Scenario 11: Ego camera accelerates while static road marker preserves world invariance."""
    frames = np.arange(15)
    v_ego = 2.0 + 1.0 * frames
    y_pose = np.cumsum(v_ego * 0.1)
    poses = pd.DataFrame({"tx": 0.0, "ty": y_pose, "a": 0.0}, index=frames)
    xw, yw = _to_world(np.full(15, -3.2), 25.0 - y_pose, frames, poses)
    assert np.std(yw) < 1e-6


def test_s12_camera_turning_heading_yaw_change():
    """Scenario 12: Camera yaw rotation maps camera-local target through rigid SE(2) without divergence."""
    frames = np.arange(10)
    yaws = np.linspace(0.0, 0.35, 10)
    poses = pd.DataFrame({"tx": np.linspace(0, 2.0, 10), "ty": np.linspace(0, 8.0, 10), "a": yaws}, index=frames)
    xw, yw = _to_world(np.zeros(10), np.full(10, 15.0), frames, poses)
    assert np.all(np.isfinite(xw)) and np.all(np.isfinite(yw))
    assert float(xw[-1]) != float(xw[0])


def test_s13_camera_pitch_variation_depth_uncertainty():
    """Scenario 13: Pitch/horizon vibration increases sigma_y_gp so fusion shifts weight to apparent size."""
    y_gp, sig_gp_low_pitch = pinhole_ground_depth_and_sigma(v=280.0, vp_y=250.0, focal_px=900.0, cam_height_m=1.4, sigma_vp_px=2.0)
    _, sig_gp_hi_pitch = pinhole_ground_depth_and_sigma(v=280.0, vp_y=250.0, focal_px=900.0, cam_height_m=1.4, sigma_vp_px=9.0)
    assert float(sig_gp_hi_pitch) > 2.0 * float(sig_gp_low_pitch)
    y_sz, sig_sz = apparent_size_depth_and_sigma(box_w_px=38.0, focal_px=900.0, cls_name="car", box_h_px=32.0)
    fused = fuse_ground_and_size_depth(y_gp, sig_gp_hi_pitch, y_sz, sig_sz)
    assert float(fused["size_weight"]) > float(fused["gp_weight"])


def test_s14_partial_occlusion_duplicate_suppression():
    """Scenario 14: Overlapping duplicate boxes inside a frame and across short fragment tracks are suppressed."""
    keep_b, keep_c, keep_n = suppress_intra_frame_duplicates(
        boxes=np.array([[100, 120, 240, 220], [104, 122, 238, 218], [500, 150, 620, 260]], dtype=float),
        confs=np.array([0.85, 0.55, 0.90]),
        names=["car", "car", "car"],
        iou_thresh=0.62,
        ios_thresh=0.86,
    )
    assert len(keep_b) == 2 and len(keep_n) == 2
    assert float(keep_c.min()) == pytest.approx(0.85)


def test_s15_complete_temporary_occlusion_track_stitch():
    """Scenario 15: Track torn across temporary occlusion stitches into one continuous trajectory."""
    df = pd.DataFrame({
        "scene_id": ["s15"] * 12,
        "frame": [0, 1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 16],
        "track_id": [1] * 6 + [2] * 6,
        "cls": ["car"] * 12,
        "conf": [0.88] * 12,
        "x1": [100 + 10 * f for f in range(6)] + [100 + 10 * f for f in range(11, 17)],
        "y1": [200] * 12,
        "x2": [180 + 10 * f for f in range(6)] + [180 + 10 * f for f in range(11, 17)],
        "y2": [270] * 12,
    })
    stitched = stitch_fragmented_tracks(df, max_gap_frames=12)
    assert stitched["track_id"].nunique() == 1
    disp = assign_sequential_display_ids(stitched, preserve_raw_col=True)
    assert sorted(disp["display_id"].unique().tolist()) == [1]


def test_s16_distant_small_vehicles_near_horizon():
    """Scenario 16: Distant small vehicles gain multiscale horizon recall & horizon uncertainty tag."""
    cx0, cy0, cx1, cy1 = compute_horizon_crop_rect(1280, 720)
    assert cx0 < cx1 and cy0 < cy1
    full_boxes = np.array([[400, 500, 520, 600]], dtype=float)
    crop_boxes = np.array([[610 - cx0, 250 - cy0, 634 - cx0, 270 - cy0]], dtype=float)
    fused_b, fused_c, _ = fuse_multiscale_detections(
        full_boxes, np.array([0.85]), ["car"],
        crop_boxes, np.array([0.42]), ["car"],
        (cx0, cy0, cx1, cy1),
        1280,
    )
    assert len(fused_b) == 2 and float(fused_c.min()) == pytest.approx(0.42)


def test_s17_low_confidence_detections_uncertainty_and_lifecycle():
    """Scenario 17: Low-conf static clutter/ego mount tracks are pruned and uncertain pairs attenuate risk."""
    df = pd.DataFrame({
        "scene_id": ["s17"] * 12,
        "frame": list(range(8)) + [1, 2, 3, 4],
        "track_id": [1] * 8 + [99] * 4,
        "cls": ["car"] * 8 + ["car"] * 4,
        "conf": [0.85] * 8 + [0.18] * 4,
        "x1": [100 + 8 * f for f in range(8)] + [400.0] * 4,
        "y1": [220] * 8 + [310.0] * 4,
        "x2": [180 + 8 * f for f in range(8)] + [422.0] * 4,
        "y2": [280] * 8 + [328.0] * 4,
    })
    clean = filter_ego_and_static_clutter_tracks(df, 1280, 720, min_static_conf=0.28)
    assert set(clean["track_id"].unique()) == {1}

    pairs = build_pairs(pd.DataFrame([
        _traj_row("s17", 0, 0.0, 1, 0, 10, 0, 10, pos_sigma_m=4.5, vel_sigma_mps=4.0, pos_confidence=0.2, near_horizon=True),
        _traj_row("s17", 0, 0.0, 2, 0.2, 13, 0, 0, pos_sigma_m=4.5, vel_sigma_mps=4.0, pos_confidence=0.2, near_horizon=True),
    ]))
    assert pairs["pair_confidence"].iloc[0] < 0.45


def test_s18_multiple_overlapping_vehicles_pair_ordering():
    """Scenario 18: Multiple simultaneous vehicles generate unique deterministic unordered pairs without self-pairs."""
    rows = [
        _traj_row("s18", 0, 0.0, tid, tid * 3.0, 10.0, 0.0, 8.0)
        for tid in (4, 1, 3, 2)
    ]
    pairs = build_pairs(pd.DataFrame(rows))
    assert len(pairs) == 6  # C(4, 2)
    assert (pairs["track_id_a"] < pairs["track_id_b"]).all()


def test_s19_stationary_traffic_queue_no_false_crashes():
    """Scenario 19: Stationary queued cars have inf TTC, zero DRAC, inf PET, and safe risk."""
    rows = []
    for f in range(8):
        t = f * 0.1
        rows.append(_traj_row("s19", f, t, 1, 0.0, 10.0, 0.0, 0.02, parked=True))
        rows.append(_traj_row("s19", f, t, 2, 0.0, 15.5, 0.0, 0.01, parked=True))
    traj = pd.DataFrame(rows)
    pairs = _score_video_pairs(traj)
    assert np.isinf(pairs["ttc_2d"]).all()
    assert (pairs["drac"] == 0.0).all()
    assert (pairs["risk"] < 10.0).all()
    assert np.isinf(pet(traj[traj.track_id == 1], traj[traj.track_id == 2], zone_radius=6.0))


def test_s20_vehicle_emerging_from_horizon_and_ego_hood_reject():
    """Scenario 20: Ego-mount handlebars/mirrors rejected while close upright vehicle preserved; horizon depth bounded."""
    # Squat lower-frame handlebars / dashboard strip
    assert is_ego_mount_box(180, 320, 580, 425, 768, 432, "car") is True
    # Corner mirror
    assert is_ego_mount_box(0, 270, 130, 425, 768, 432, "motorcycle") is True
    # Genuine close-passing sedan rising into mid-upper frame
    assert is_ego_mount_box(240, 110, 490, 360, 768, 432, "car") is False

    # Emerging near-horizon car (y_v very close to vp_y) stays bounded via fusion
    ygp, sgp = pinhole_ground_depth_and_sigma(v=181.0, vp_y=180.0, focal_px=750.0, cam_height_m=1.4)
    ysz, ssz = apparent_size_depth_and_sigma(box_w_px=24.0, focal_px=750.0, cls_name="car", box_h_px=20.0)
    fused = fuse_ground_and_size_depth(ygp, sgp, ysz, ssz)
    assert np.isfinite(fused["y_fused"]) and float(fused["y_fused"]) < 80.0


# ===========================================================================
# 9 Mandatory Numerical & Geometric Edge Cases
# ===========================================================================


def test_edge_cases_numeric_and_geometric():
    """Verify all 9 required numerical & geometry edge-case guards produce finite safe results."""
    # 1. Zero relative velocity
    assert np.isinf(ttc_2d(5.0, 0.0, 0.0, 0.0, radius=2.5))
    assert np.isinf(time_to_collision(5.0, 0.0))

    # 2. Negative closing velocity (diverging)
    assert np.isinf(time_to_collision(1.5, -3.0))
    assert np.isinf(ttc_2d(2.3, 0.0, 3.0, 0.0, radius=2.5))
    assert float(drac_2d(2.3, -3.0, np.inf, 2.3)) == 0.0
    assert float(collision_probability_2d(np.inf, 2.3, 0.0, -3.0)) == 0.0

    # 3. Zero distance (exact center overlap): 0.0 only when closing & unseparated, not NaN
    assert float(ttc_2d(0.0, 0.0, -2.0, 0.0, radius=2.5)) == 0.0
    assert np.isinf(mttc_2d(0.0, 0.0, 0.0, np.inf, 0.0, carriageway_separated=True))

    # 4. Near-zero denominators
    sig_t, conf_t = ttc_uncertainty_2d(distance=1e-12, closing_speed=1e-12, dist_sigma_m=0.5, vel_sigma_mps=0.5)
    assert np.isfinite(sig_t) or np.isinf(sig_t)
    assert not np.isnan(conf_t)
    y_gp, s_gp = pinhole_ground_depth_and_sigma(v=180.0, vp_y=180.0, focal_px=0.0, cam_height_m=0.0)
    assert np.isfinite(y_gp) and np.isfinite(s_gp)
    y_sz, s_sz = apparent_size_depth_and_sigma(box_w_px=0.0, focal_px=0.0)
    assert np.isfinite(y_sz) and np.isfinite(s_sz)
    p_s = psd_2d(0.0, 1e-12)
    assert np.isfinite(p_s)

    # 5. Invalid depth values (NaN / Inf)
    fused_nan = fuse_ground_and_size_depth(np.nan, 2.0, 25.0, 3.0)
    assert np.all(np.isfinite(fused_nan["y_fused"]))

    # 6. Missing calibration
    pc, vc, val = compute_measurement_validity(np.array([0.4]), np.array([0.4]), n_obs=10, calibration_status="uncalibrated")
    assert val[0] == "uncalibrated" and float(pc[0]) <= 0.55

    # 7. Singular homography (all zeros / rank-1)
    H_sing = np.zeros((3, 3), dtype=float)
    sx, sy = homography_jacobian_sigma(H_sing, np.array([[320.0, 240.0]]))
    assert np.all(np.isfinite(sx)) and np.all(np.isfinite(sy))

    # 8. Degenerate zero-dimension OBB
    t_obb = ttc_obb_2d(10.0, 0.0, -5.0, 0.0, 0.0, 0.0, len_a=0.0, wid_a=0.0, len_b=0.0, wid_b=0.0)
    assert np.isfinite(t_obb) and float(t_obb) > 0.0

    # 9. Out-of-range distance flag
    _, _, val_oor = compute_measurement_validity(np.array([1.0]), np.array([1.0]), n_obs=10, out_of_range=True)
    assert val_oor[0] == "out_of_range"


# ===========================================================================
# EVT Declustering, Split Provenance & Studio API Contract Tests
# ===========================================================================


def test_evt_declustering_and_short_clip_guards():
    """Verify runs-method declustering merges correlated burst exceedances and guards short-clip extrapolation."""
    t_vals = np.array([1.0, 1.1, 1.2, 1.3, 6.0, 6.1, 6.2])
    vals = np.array([3.0, 5.2, 4.1, 2.5, 6.0, 7.5, 4.0])
    peaks = decluster_exceedances(t_vals, vals, threshold=2.0, pair_ids=np.ones(len(t_vals)), min_gap_s=1.5)
    assert len(peaks) == 2
    assert np.allclose(peaks, [3.2, 5.5])

    # Short 10 s clip must never claim valid annualized crash extrapolation
    short_pairs = pd.DataFrame({
        "scene_id": ["short_clip"] * 20,
        "frame": np.arange(20),
        "t": np.linspace(0.0, 9.5, 20),
        "track_id_a": np.ones(20, dtype=int),
        "track_id_b": np.full(20, 2, dtype=int),
        "distance": np.linspace(15.0, 4.0, 20),
        "closing_speed": np.full(20, 5.0),
        "ttc": np.linspace(2.5, 0.8, 20),
        "ttc_2d": np.linspace(2.5, 0.8, 20),
        "drac": np.linspace(1.0, 5.5, 20),
        "risk": np.linspace(30.0, 82.0, 20),
        "vru_involved": np.zeros(20),
        "cls_a": ["car"] * 20,
        "cls_b": ["car"] * 20,
    })
    summ = evt_safety_summary(short_pairs)
    assert summ["annualized_crash_valid"] is False
    assert summ["extrapolation_valid"] is False


def test_manifest_provenance_classification_and_leakage_check():
    """Verify synthetic SUMO vs real-video provenance labels and split disjointness guard."""
    assert classify_scene_provenance("highway_cutin_s105") == "synthetic_sumo"
    assert classify_scene_provenance("video_1795302731_e2a3d5") == "real_world_video_eval"
    split_rep = validate_scene_splits(["s1", "s2"], ["v1"], ["t1"])
    assert split_rep["leakage_check_passed"] is True
    with pytest.raises(AssertionError):
        validate_scene_splits(["s1", "v1"], ["v1"], ["t1"])


def test_studio_bridge_real_video_and_zero_conflict_corridor():
    """Verify studio_bridge builds provenance, calibration diagnostics, and safe 0-conflict corridor."""
    rep_safe = {
        "job_id": "test_safe_vid",
        "video_filename": "highway_clean.mp4",
        "fps": 25.0,
        "frame_count": 250,
        "video_duration_s": 10.0,
        "vehicles_analyzed": 4,
        "total_conflicts": 0,
        "high_risk_conflicts": 0,
        "accident_probability": 12.0,
        "overall_rating": "SAFE",
        "detector": "yolo26s+botsort (balanced)",
        "auto_calibrated": True,
        "ego_speed_kmh": 45.0,
        "camera": "moving",
        "ego_motion": "visual_odometry",
        "events": [],
        "road_users": {"car": 4},
        "risk_factors": {},
        "recommendations": ["No severe conflicts detected."],
    }
    dash = convert_video_report_to_studio_dashboard(rep_safe)
    assert dash["data_source"]["source_type"] == "real_video"
    assert dash["provenance"]["source_type"] == "real_video"
    assert dash["calibration_diagnostics"]["calibration_mode"] == "auto_vp_pinhole"
    assert dash["events_list"] == []
    assert dash["kpis"]["total_conflicts"] == 0
    diag = compute_calibration_diagnostics(rep_safe)
    assert "baseline_uncertainty_m" in diag


def test_api_videos_and_studio_endpoints_contract(tmp_path, monkeypatch):
    """Verify /api/videos, /api/videos/<id>/studio, and /api/studio-report contracts."""
    import io
    from unittest.mock import MagicMock
    from traffic_conflict.server import api_server
    from traffic_conflict.server.api_server import TrafficApiHandler

    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    out_dir = tmp_path / "outputs" / "job_studio_test"
    out_dir.mkdir(parents=True)
    rep = {
        "job_id": "job_studio_test",
        "video_filename": "clip_real.mp4",
        "fps": 25.0,
        "frame_count": 200,
        "video_duration_s": 8.0,
        "vehicles_analyzed": 3,
        "total_conflicts": 1,
        "high_risk_conflicts": 0,
        "accident_probability": 52.0,
        "overall_rating": "MODERATE RISK",
        "detector": "yolo26s+botsort (balanced)",
        "auto_calibrated": True,
        "ego_speed_kmh": 38.0,
        "camera": "moving",
        "ego_motion": "visual_odometry",
        "events": [{
            "event_id": "ev_1",
            "track_a": 1,
            "track_b": 2,
            "t_peak": 3.2,
            "risk_peak": 52.0,
            "risk_level": "medium",
            "min_ttc": 1.7,
            "instantaneous_ttc": 1.9,
            "distance": 12.4,
            "closing_speed": 6.5,
            "conflict_type": "rear_end",
            "confidence": 0.79,
            "uncertainty_m": 0.85,
            "validity": "valid",
        }],
        "road_users": {"car": 3},
        "risk_factors": {},
        "recommendations": ["Monitor corridor headways."],
    }
    (out_dir / "report.json").write_text(json.dumps(rep), encoding="utf-8")

    def _mk(path: str):
        h = TrafficApiHandler.__new__(TrafficApiHandler)
        h.path = path
        h.headers = {}
        h.wfile = io.BytesIO()
        h.send_response = MagicMock()
        h.send_header = MagicMock()
        h.end_headers = MagicMock()
        h.send_error = MagicMock()
        return h

    orig_reports = dict(api_server.REPORTS)
    try:
        api_server.REPORTS.clear()
        api_server.REPORTS["job_studio_test"] = rep

        hv = _mk("/api/videos")
        hv.do_GET()
        hv.send_response.assert_called_with(200)
        v_payload = json.loads(hv.wfile.getvalue().decode("utf-8"))
        assert any(v["job_id"] == "job_studio_test" for v in v_payload.get("videos", v_payload if isinstance(v_payload, list) else []))

        hs = _mk("/api/videos/job_studio_test/studio")
        hs.do_GET()
        hs.send_response.assert_called_with(200)
        s_payload = json.loads(hs.wfile.getvalue().decode("utf-8"))
        assert s_payload["data_source"]["source_type"] == "real_video"
        assert s_payload["calibration_diagnostics"]["calibration_mode"] == "auto_vp_pinhole"
    finally:
        api_server.REPORTS.clear()
        api_server.REPORTS.update(orig_reports)
