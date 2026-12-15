"""Regression tests for SOTA calibration, cockpit masking, RTS smoothing, OBB gating, datasets & UI controls."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def test_pinhole_homography_horizon_and_roll_derotation():
    from traffic_conflict.trajectory.calibration import (
        derotate_points,
        homography_horizon_y,
        pinhole_homography,
        pixels_to_metres,
    )

    w, h = 800, 450
    vp_x, vp_y = 400.0, 130.0
    H = pinhole_homography(w, h, vp_x, vp_y, focal_px=640.0, cam_height_m=1.50)
    vh = homography_horizon_y(H, w)
    assert vh is not None and abs(vh - vp_y) < 1e-3

    # Pinhole perspective: point closer to bottom is nearer in metres than mid-frame point
    pts = pixels_to_metres(H, [[400.0, 380.0], [400.0, 210.0]])
    assert 0.0 < pts[0, 1] < pts[1, 1]

    # Roll compensation restores level projection after camera leans +15 deg
    roll = np.radians(15.0)
    cx, cy = 0.5 * w, 0.5 * h
    c, s = np.cos(roll), np.sin(roll)
    p_lvl = np.array([[480.0, 310.0]], dtype=float)
    d = p_lvl - np.array([[cx, cy]])
    p_tilted = np.column_stack([cx + c * d[:, 0] - s * d[:, 1], cy + s * d[:, 0] + c * d[:, 1]])
    p_restored = derotate_points(p_tilted, cx, cy, roll)
    assert np.allclose(p_restored, p_lvl, atol=1e-4)


def test_calibrate_camera_from_tracks_ignores_cockpit_and_recovers_h_cam():
    from traffic_conflict.trajectory.calibration import calibrate_camera_from_tracks

    w, h = 800, 450
    vp_x, vp_y = 400.0, 120.0
    true_h_cam = 1.65
    h_car = 1.48

    rows = []
    # Perspective cars with exact pinhole height identity h_px = (H_car / true_h_cam) * (v2 - vp_y)
    for f, v2 in enumerate(np.linspace(200.0, 320.0, 10)):
        bh = (h_car / true_h_cam) * (v2 - vp_y)
        bw = bh * 1.15
        rows.append({
            "track_id": 1, "frame": f, "cls": "car",
            "x1": 400.0 - 0.5 * bw, "y1": v2 - bh, "x2": 400.0 + 0.5 * bw, "y2": v2,
        })
    # Stationary flat speedometer clutter inside bottom dash
    for f in range(15):
        rows.append({
            "track_id": 99, "frame": f, "cls": "car",
            "x1": 310.0, "y1": 340.0, "x2": 480.0, "y2": 405.0,
        })

    _, h_cam_est, vh_est = calibrate_camera_from_tracks(pd.DataFrame(rows), vp_x, vp_y, w, h)
    assert abs(h_cam_est - true_h_cam) < 0.15
    assert abs(vh_est - vp_y) < 15.0


def test_rts_kalman_smoother_suppresses_isolated_horizon_spike():
    from traffic_conflict.trajectory.motion import _smooth_derive

    fps = 30.0
    n = 60
    t = np.arange(n) / fps
    x = 2.0 + 14.0 * t
    y = np.full(n, 20.0)
    # Inject a massive single-frame homography teleport spike near end of track
    y[54] = 48.0
    tr = pd.DataFrame({
        "scene_id": "spike", "frame": np.arange(n), "track_id": 5, "cls": "car",
        "x": x, "y": y, "obs_sigma": np.where(np.arange(n) == 54, 3.0, 0.35),
    })
    d = _smooth_derive(tr, fps)
    assert float(d["speed"].max()) < 22.0
    assert abs(float(d["speed"].median()) - 14.0) < 0.8
    assert float(d["accel"].min()) > -8.0


def test_cockpit_accessory_purged_while_real_moving_and_parked_kept():
    from unittest.mock import patch

    from traffic_conflict.trajectory.calibration import default_homography
    from traffic_conflict.trajectory.motion import EGO_TRACK_ID, tracks_to_trajectories

    w, h, fps = 640, 360, 30.0
    Hm = default_homography(w, h)
    n = 60
    # Fake odometry moving forward at 12 m/s (-1.2m every 3 frames)
    samples = [(i * 3, (i + 1) * 3, (0.0, np.array([0.0, -1.2]))) for i in range(19)]
    # Cockpit speedometer pinned in lower right (tiny screen motion, strong static IMI)
    rows = [
        {"scene_id": "c", "frame": f, "track_id": 88, "cls": "car", "conf": 0.7,
         "x1": 400.0, "y1": 240.0, "x2": 520.0, "y2": 300.0}
        for f in range(n)
    ]
    # Real approaching car sweeping downward cleanly
    for f in range(n):
        v2 = 160.0 + f * 2.5
        rows.append({
            "scene_id": "c", "frame": f, "track_id": 12, "cls": "car", "conf": 0.9,
            "x1": 280.0, "y1": v2 - 35.0, "x2": 340.0, "y2": v2,
        })
    fake_scan = {
        "step": 3,
        "samples": samples,
        "imi": {88: [(i * 3, (i + 1) * 3, 0.0, 0.0) for i in range(19)],
                12: [(i * 3, (i + 1) * 3, 2.5, 4.0) for i in range(19)]},
        "rolls": {},
        "n_frames": n,
        "t_eff": None,
        "vfr": False,
        "repeated_frames": False,
        "fps_eff": fps,
    }
    info = {}
    with patch("pathlib.Path.exists", return_value=True), \
         patch("traffic_conflict.trajectory.motion.scan_video_motion", return_value=fake_scan):
        traj = tracks_to_trajectories(
            pd.DataFrame(rows), Hm, fps, video_path="dummy.mp4", frame_dims=(w, h), info=info
        )
    tids = set(traj["track_id"].unique())
    assert EGO_TRACK_ID in tids
    assert 12 in tids
    assert 88 not in tids


def test_kinematic_adjust_suppresses_weak_obb_only_parallel_lane_false_positive():
    from traffic_conflict.risk.scorer import kinematic_adjust

    df = pd.DataFrame([
        # Safe parallel highway car with loose OBB ellipse artifact only -> stays < 25%
        {"distance": 6.0, "closing_speed": 0.96, "ttc_2d": np.inf, "ttc_obb": 1.43,
         "mttc": np.inf, "miss_distance": 5.4, "drac": 0.0, "psd": 20.9,
         "speed_a": 22.0, "speed_b": 21.0, "vru_involved": 0.0, "t_closest": 2.0, "collision_radius": 2.5},
        # True urgent cut-in near-miss -> floored to HIGH >= 60%
        {"distance": 4.2, "closing_speed": 6.5, "ttc_2d": 0.95, "ttc_obb": 0.85,
         "mttc": 1.10, "miss_distance": 1.1, "drac": 4.8, "psd": 0.7,
         "speed_a": 15.0, "speed_b": 8.5, "vru_involved": 0.0, "t_closest": 0.8, "collision_radius": 2.5},
    ])
    adj = kinematic_adjust(df, np.array([6.5, 42.0]))
    assert adj[0] < 25.0
    assert adj[1] >= 60.0


def test_coco_traffic_all_preset_and_roco_adapter(tmp_path):
    import cv2
    import train_detector as td
    import yaml

    from traffic_conflict.trajectory.benchmark_adapter import adapt_roco

    cfg_data = td.load_detector_dataset_cfg()
    assert "coco_traffic" in cfg_data["datasets"]

    for ds_name, lbl_txt in (
        ("kitti", "0 0.5 0.5 0.2 0.2\n"),
        ("visdrone", "9 0.4 0.4 0.1 0.15\n"),
        # COCO: 3=motorcycle->3, 5=bus->4, 16=dog(dropped!)
        ("coco_traffic", "3 0.5 0.5 0.1 0.2\n5 0.6 0.6 0.3 0.25\n16 0.2 0.2 0.1 0.1\n"),
    ):
        for sp in ("train", "val"):
            img_d = tmp_path / ds_name / "images" / sp
            lbl_d = tmp_path / ds_name / "labels" / sp
            img_d.mkdir(parents=True)
            lbl_d.mkdir(parents=True)
            cv2.imwrite(str(img_d / "s1.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))
            (lbl_d / "s1.txt").write_text(lbl_txt, encoding="utf-8")

    def fake_resolver(src_yaml: str):
        s = src_yaml.lower()
        key = "coco_traffic" if "coco" in s else ("kitti" if "kitti" in s else "visdrone")
        return {"path": str(tmp_path / key), "train": "images/train", "val": "images/val"}

    out_yaml = td.prepare_traffic_dataset("all", cfg_data, out_root=tmp_path / "merged_all", dataset_resolver=fake_resolver)
    assert yaml.safe_load(out_yaml.read_text())["names"][3] == "motorcycle"
    coco_lines = (tmp_path / "merged_all" / "labels" / "train" / "coco_traffic_s1.txt").read_text().splitlines()
    assert [int(ln.split()[0]) for ln in coco_lines] == [3, 4]

    # ROCO roundabout trajectory adaptation
    roco_raw = pd.DataFrame([
        {"vehicle_id": 10, "Time": i * 0.1, "Position_X": 1.0 + i * 0.8, "Position_Y": 2.0 + i * 0.1, "Type": "motorbike"}
        for i in range(12)
    ])
    roco_traj = adapt_roco(roco_raw, scene_id="roco_t1")
    assert len(roco_traj) == 12
    assert roco_traj["cls"].iloc[0] == "motorcycle"
    assert abs(float(roco_traj["speed"].median()) - np.hypot(8.0, 1.0)) < 0.5


def test_frontend_custom_controls_and_clean_card_styling():
    ui_js = (ROOT / "frontend" / "assets" / "js" / "views" / "ui.js").read_text(encoding="utf-8")
    upload_js = (ROOT / "frontend" / "assets" / "js" / "views" / "upload.js").read_text(encoding="utf-8")
    app_js = (ROOT / "frontend" / "assets" / "js" / "app.js").read_text(encoding="utf-8")

    for sym in ("upgradeSelect", "upgradeCheckbox", "upgradeAllControls", "cleanDisplayName"):
        assert sym in ui_js
    assert "upgradeAllControls" in app_js
    assert "upgradeAllControls" in upload_js
    assert "border-top:3px solid var(--" not in upload_js


def test_weak_obb_and_slow_adjacent_close_pass_gated():
    from traffic_conflict.risk.scorer import kinematic_adjust

    df = pd.DataFrame([
        # Oncoming adjacent car passing at miss=2.7 m (loose OBB bloat only) -> stays below HIGH
        {"distance": 3.8, "closing_speed": 18.0, "ttc_2d": np.inf, "ttc_obb": 1.1,
         "mttc": np.inf, "miss_distance": 2.7, "drac": 0.5, "psd": 2.2,
         "speed_a": 11.0, "speed_b": 12.0, "vru_involved": 0.0, "t_closest": 0.5, "collision_radius": 2.4},
        # Normal curbside pass at urban speed (miss=3.7 m, closing=10.8 m/s) -> stays below MEDIUM (<30%)
        {"distance": 10.5, "closing_speed": 10.8, "ttc_2d": np.inf, "ttc_obb": np.inf,
         "mttc": np.inf, "miss_distance": 3.7, "drac": 0.0, "psd": 0.5,
         "speed_a": 13.0, "speed_b": 1.8, "vru_involved": 0.0, "t_closest": 0.85, "collision_radius": 2.4},
        # Extreme 150 km/h close pass (miss=3.6 m, closing=42.0 m/s) -> flagged >= 30%
        {"distance": 18.0, "closing_speed": 42.0, "ttc_2d": np.inf, "ttc_obb": np.inf,
         "mttc": np.inf, "miss_distance": 3.6, "drac": 0.0, "psd": 1.0,
         "speed_a": 6.0, "speed_b": 45.0, "vru_involved": 0.0, "t_closest": 0.42, "collision_radius": 2.4},
    ])
    adj = kinematic_adjust(df, np.array([18.0, 12.0, 4.6]))
    assert adj[0] < 60.0
    assert adj[1] < 30.0
    assert adj[2] >= 30.0


def test_debounce_static_preserves_high_imi_oncoming_tail():
    from traffic_conflict.trajectory.motion import _debounce_static

    fps = 50.0
    static = np.array([True] * 60 + [False] * 25)
    imi = np.r_[np.full(60, 0.25), np.linspace(3.5, 14.0, 25)]
    out = _debounce_static(static, fps, imi=imi, imi_thr=0.80)
    assert not out[60:].any()

