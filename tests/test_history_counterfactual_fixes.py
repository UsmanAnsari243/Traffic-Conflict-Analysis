"""Regression tests for historical analytics, follower-wave counterfactuals, homography RANSAC & validity gating."""
import numpy as np
import pandas as pd

from traffic_conflict.analytics.history import build_historical_summary, record_audit_history
from traffic_conflict.counterfactual.interventions import compare, evaluate_signal_intervention, simulate_follower_wave, slow_down
from traffic_conflict.metrics.pairs import build_pairs
from traffic_conflict.pipeline.run_pipeline import score_trajectories
from traffic_conflict.trajectory.calibration import fit_homography, pixels_to_metres
from traffic_conflict.utils.config import get


def test_fit_homography_ransac_rejects_noisy_outlier():
    # True simple scale H maps (u,v) -> (u*0.05, v*0.05) plus one corrupted 6th outlier click
    world_pts = np.array([[0, 0], [10, 0], [10, 20], [0, 20], [5, 10], [8, 12]], dtype=float)
    pixel_pts = world_pts * 20.0
    pixel_pts[5] = [900.0, 20.0]  # severe manual click outlier

    H = fit_homography(pixel_pts, world_pts, ransac_reproj_m=0.5)
    inlier_est = pixels_to_metres(H, pixel_pts[:5])
    err = float(np.linalg.norm(inlier_est - world_pts[:5], axis=1).mean())
    assert err < 0.25


def test_ego_pair_geometrically_inconsistent_target_is_gated():
    # Track 0 (ego) vs distant non-touching Track 4 marked geometrically_inconsistent with high sigma
    traj = pd.DataFrame([
        {
            "scene_id": "s", "frame": 0, "t": 0.0, "track_id": 0, "cls": "ego_vehicle",
            "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 12.0, "speed": 12.0, "accel": 0.0, "heading": np.pi / 2,
            "pos_sigma_m": 0.2, "vel_sigma_mps": 0.2, "pos_confidence": 0.9, "measurement_validity": "valid", "parked": False,
        },
        {
            "scene_id": "s", "frame": 0, "t": 0.0, "track_id": 4, "cls": "motorcycle",
            "x": 1.2, "y": 14.0, "vx": 0.0, "vy": 2.0, "speed": 2.0, "accel": 0.0, "heading": np.pi / 2,
            "pos_sigma_m": 2.1, "vel_sigma_mps": 0.8, "pos_confidence": 0.45, "measurement_validity": "geometrically_inconsistent", "parked": False,
            "x1": 600, "y1": 300, "x2": 630, "y2": 360,
        },
    ])
    pairs = build_pairs(traj)
    assert pairs.iloc[0]["pair_validity"] == "geometrically_inconsistent"


def test_historical_analytics_and_follower_wave_counterfactual(tmp_path):
    db = tmp_path / "hist.sqlite"
    record_audit_history({
        "job_id": "v1", "video_filename": "cam_a.mp4", "camera_id": "cam_a",
        "overall_rating": "HIGH RISK", "total_conflicts": 2, "vehicles_analyzed": 10,
        "video_duration_s": 30.0,
        "events": [{"conflict_type": "rear_end", "risk_score": 70.0, "vru_involved": False}],
        "traffic_analytics": {"volume_and_mix": {"total_users": 10, "vru_count": 2}, "speeds_kmh": {"mean_kmh": 40.0}, "exposure_rates": {"total_conflicts": 2, "high_risk_conflicts": 2, "vru_conflicts": 0}},
    }, db_path=db)
    hist = build_historical_summary(camera_id="cam_a", db_path=db)
    assert hist["totals"]["sessions"] == 1
    assert hist["totals"]["total_conflicts"] == 2
    assert hist["statistical_caution"] is not None

    # Counterfactual follower wave reaction
    rows = []
    for k in range(35):
        t = round(k * 0.1, 2)
        rows.append({"scene_id": "cf", "frame": k, "t": t, "track_id": 1, "cls": "car", "x": 30.0 + 1.0 * k, "y": 0.0, "vx": 10.0, "vy": 0.0, "speed": 10.0, "accel": 0.0, "heading": 0.0})
        rows.append({"scene_id": "cf", "frame": k, "t": t, "track_id": 2, "cls": "car", "x": 15.0 + 1.5 * k, "y": 0.0, "vx": 15.0, "vy": 0.0, "speed": 15.0, "accel": 0.0, "heading": 0.0})
        # Tight follower behind #2 inside corridor (-10m back)
        rows.append({"scene_id": "cf", "frame": k, "t": t, "track_id": 3, "cls": "car", "x": 5.0 + 1.5 * k, "y": 0.2, "vx": 15.0, "vy": 0.0, "speed": 15.0, "accel": 0.0, "heading": 0.0})
    df = pd.DataFrame(rows)
    mod, meta = simulate_follower_wave(slow_down(df, 2, 1.0, 0.7), 2, 1.0)
    assert meta["simulation_fidelity"] == "headway_follower_reaction"
    assert 3 in meta["affected_followers"]


def test_no_yolo11_defaults_or_benchmark_fake_naming():
    assert "yolo26" in str(get("detection", "model", default=""))
    for prof_name, prof_cfg in (get("detection", "profiles", default={}) or {}).items():
        assert "yolo11" not in str(prof_cfg.get("weights_fallback", "")), f"Legacy yolo11 fallback left in {prof_name}"
