"""Tests for ego-camera directional zone classification, validity gating, parked suppression, and dashcam clips."""
from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from traffic_conflict.pipeline.directional_zones import (
    classify_directional_zones,
    classify_zone_calibrated,
    classify_zone_pixel,
    rotate_to_ego_frame,
)
from traffic_conflict.pipeline.guidance import (
    compute_directional_guidance,
    safe_stopping_distance_m,
)
from traffic_conflict.pipeline.stream import LiveConflictDetector
from traffic_conflict.trajectory.calibration import default_homography

ROOT = Path(__file__).resolve().parents[1]


def test_ego_heading_rotation_and_zone_geometry():
    # Ego facing +y (pi/2) at origin
    x_lat, y_fwd = rotate_to_ego_frame(-3.0, 12.0, 0.5 * math.pi)
    assert x_lat == pytest.approx(-3.0, abs=1e-6)
    assert y_fwd == pytest.approx(12.0, abs=1e-6)

    # Ego turned East (+x, heading=0.0): target at (+12, +5) is left-front; (+12, -5) is right-front; (-5, 0) is rear
    z_left = classify_zone_calibrated(12.0, 5.0, ego_heading_rad=0.0)
    z_right = classify_zone_calibrated(12.0, -5.0, ego_heading_rad=0.0)
    z_front = classify_zone_calibrated(20.0, 0.5, ego_heading_rad=0.0)
    z_rear = classify_zone_calibrated(-5.0, 0.0, ego_heading_rad=0.0)
    z_periph = classify_zone_calibrated(1.0, 8.0, ego_heading_rad=0.0)

    assert z_left["zone"] == "left-front" and z_left["x_lat_m"] < -1.8
    assert z_right["zone"] == "right-front" and z_right["x_lat_m"] > 1.8
    assert z_front["zone"] == "front" and abs(z_front["x_lat_m"]) <= 1.8
    assert z_rear["zone"] == "rear" and z_rear["is_forward"] is False
    assert z_periph["zone"] == "peripheral"

    # Diagonal heading (45 deg): target along (10, 10) is directly front
    z_diag = classify_zone_calibrated(10.0, 10.0, ego_heading_rad=0.25 * math.pi)
    assert z_diag["zone"] == "front"
    assert z_diag["x_lat_m"] == pytest.approx(0.0, abs=1e-3)
    assert z_diag["y_fwd_m"] == pytest.approx(math.hypot(10.0, 10.0), abs=1e-3)


def test_zone_classification_for_cars_pedestrians_and_cyclists():
    ego = {"x": 0.0, "y": 0.0, "vx": 0.0, "vy": 12.0, "heading": 0.5 * math.pi, "ego_motion": "measured"}
    tracks = [
        {"id": 1, "cls": "car", "x": 0.4, "y": 18.0, "vx": 0.0, "vy": 4.0, "speed": 4.0, "distance_m": 18.0, "conf": 0.9},
        {"id": 2, "cls": "person", "x": -4.5, "y": 10.0, "vx": 1.2, "vy": 0.0, "speed": 1.2, "distance_m": 10.97, "conf": 0.85},
        {"id": 3, "cls": "bicycle", "x": 5.0, "y": 12.0, "vx": -0.8, "vy": 2.0, "speed": 2.15, "distance_m": 13.0, "conf": 0.88},
        {"id": 4, "cls": "truck", "x": 0.0, "y": -6.0, "vx": 0.0, "vy": 10.0, "speed": 10.0, "distance_m": 6.0, "conf": 0.9},
    ]
    zoned = classify_directional_zones(tracks, ego_state=ego, calibrated=True)
    by_id = {z["id"]: z for z in zoned}
    assert by_id[1]["zone"] == "front" and by_id[1]["vru"] is False
    assert by_id[2]["zone"] == "left-front" and by_id[2]["vru"] is True and by_id[2]["converging_to_ego_lane"] is True
    assert by_id[3]["zone"] == "right-front" and by_id[3]["vru"] is True and by_id[3]["converging_to_ego_lane"] is True
    assert by_id[4]["zone"] == "rear" and by_id[4]["is_forward"] is False


def test_uncalibrated_pixel_fallback_and_validity_gate():
    assert classify_zone_pixel(0.20)["zone"] == "left-front"
    assert classify_zone_pixel(0.50)["zone"] == "front"
    assert classify_zone_pixel(0.80)["zone"] == "right-front"

    tracks = [
        {
            "id": 10,
            "cls": "person",
            "box": [580, 220, 700, 460],
            "x": 0.0,
            "y": 12.0,
            "distance_m": 12.0,
            "measurement_validity": "valid",
            "conf": 0.9,
        }
    ]
    # Uncalibrated mode: must NOT fabricate metric distance or numeric speed
    out_uncal = compute_directional_guidance(
        tracks,
        ego_state={"ego_speed_kmh": 40.0, "ego_motion": "measured"},
        frame_width=1280,
        frame_height=720,
        calibrated=False,
        timestamp_s=1.0,
    )
    a0 = out_uncal["directional_alerts"][0]
    assert a0["mode"] == "pixel_proximity"
    assert a0["distance_m"] is None
    assert a0["recommended_speed_kmh"] is None
    assert a0["ttc_ego_s"] is None

    # Calibrated but unmeasured ego motion or invalid measurement_validity -> also gated
    out_invalid = compute_directional_guidance(
        [{**tracks[0], "measurement_validity": "geometrically_inconsistent"}],
        ego_state={"ego_speed_kmh": 40.0, "ego_motion": "measured"},
        calibrated=True,
    )
    assert out_invalid["directional_alerts"][0]["distance_m"] is None
    assert out_invalid["directional_alerts"][0]["recommended_speed_kmh"] is None

    out_unmeas = compute_directional_guidance(
        tracks,
        ego_state={"ego_speed_kmh": None, "ego_motion": "unmeasured"},
        calibrated=True,
    )
    assert out_unmeas["directional_alerts"][0]["recommended_speed_kmh"] is None


def test_parked_static_suppression_and_speed_guidance_levels():
    ego = {"x": 0.0, "y": 0.0, "vx": 0.0, "vy": 14.0, "heading": 0.5 * math.pi, "ego_speed_kmh": 50.4, "ego_motion": "measured"}
    d_safe_car = safe_stopping_distance_m(14.0, 0.0, vru=False)
    d_safe_vru = safe_stopping_distance_m(14.0, 0.0, vru=True)
    assert d_safe_vru > d_safe_car

    # 1. Parked car outside ego lane (x=3.5m > 1.8m, speed=0.1m/s, not converging) -> suppressed
    parked = {
        "id": 1, "cls": "car", "x": 3.5, "y": 14.0, "vx": 0.0, "vy": 0.1, "speed": 0.1,
        "distance_m": 14.43, "measurement_validity": "valid", "conf": 0.9,
    }
    res_parked = compute_directional_guidance([parked], ego_state=ego, calibrated=True)
    assert res_parked["directional_alerts"][0]["parked_static"] is True
    assert res_parked["directional_alerts"][0]["severity"] == "clear"

    # 2. Critical VRU in ego lane at 10 m with closing speed 14 m/s (TTC ~ 0.71s < 2.0s) -> critical brake_now 0 km/h
    vru_crit = {
        "id": 2, "cls": "person", "x": 0.2, "y": 10.0, "vx": 0.0, "vy": 0.0, "speed": 0.0,
        "distance_m": 10.0, "measurement_validity": "valid", "conf": 0.92,
    }
    res_crit = compute_directional_guidance([vru_crit], ego_state=ego, calibrated=True)
    assert res_crit["highest_severity"] == "critical"
    assert res_crit["action"] == "brake_now"
    assert res_crit["recommended_speed_kmh"] == 0.0
    assert "Brake now" in res_crit["instruction"]

    # 3. Urgent lead car at 22 m going 5 m/s (closing ~9 m/s, TTC ~2.44s < 2.8s) -> urgent slow_down
    car_urg = {
        "id": 3, "cls": "car", "x": 0.0, "y": 22.0, "vx": 0.0, "vy": 5.0, "speed": 5.0,
        "distance_m": 22.0, "measurement_validity": "valid", "conf": 0.9,
    }
    res_urg = compute_directional_guidance([car_urg], ego_state=ego, calibrated=True)
    assert res_urg["highest_severity"] == "urgent"
    assert res_urg["action"] == "slow_down"
    assert res_urg["recommended_speed_kmh"] is not None and 0.0 < res_urg["recommended_speed_kmh"] < 50.4

    # 4. Opening gap (faster vehicle pulling away ahead) -> clear
    car_open = {
        "id": 4, "cls": "car", "x": 0.0, "y": 25.0, "vx": 0.0, "vy": 20.0, "speed": 20.0,
        "distance_m": 25.0, "measurement_validity": "valid", "conf": 0.9,
    }
    res_open = compute_directional_guidance([car_open], ego_state=ego, calibrated=True)
    assert res_open["highest_severity"] == "clear"
    assert res_open["action"] == "none"


def test_simulated_forward_dashcam_clip_with_live_conflict_detector():
    w, h, fps = 640, 360, 20.0
    H = default_homography(w, h)
    g2p = np.linalg.inv(H)
    rng = np.random.default_rng(19)
    tex = cv2.GaussianBlur(rng.integers(0, 255, (1400, 800), dtype=np.uint8), (0, 0), 1.3)
    tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
    tex2world = np.array([[1 / 16.0, 0.0, -25.0], [0.0, 1 / 16.0, -5.0], [0.0, 0.0, 1.0]])

    with patch("traffic_conflict.pipeline.stream.YOLO") as mock_yolo_cls:
        inst = MagicMock()
        mock_yolo_cls.return_value = inst
        inst.names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"}

        det = LiveConflictDetector(
            weights="mock.pt",
            homography=H.copy(),
            model_path=None,
            fps_default=fps,
            mode="fast",
            auto_scale=False,
        )

        # Ego moves at 10 m/s along +y; track 1=front car, track 2=left cyclist, track 3=right pedestrian
        for f in range(8):
            t = f / fps
            ey = 10.0 * t
            w2c = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -ey], [0.0, 0.0, 1.0]])
            frame = cv2.warpPerspective(tex, g2p @ w2c @ tex2world, (w, h))

            # World coords in default_homography (center road x ~ 12.5m)
            objs = [
                (1, 2, 0.90, 12.5, 22.0 + 2.0 * t),   # front car slowing/closer
                (2, 1, 0.88, 6.0, 18.0 + 4.0 * t),    # left-front cyclist
                (3, 0, 0.87, 19.0, 17.0),             # right-front pedestrian
            ]
            boxes_xyxy = []
            for _tid, _cls, _cf, wx, wy in objs:
                cy_cam = max(wy - ey, 4.0)
                foot = cv2.perspectiveTransform(np.array([[[wx, cy_cam]]], dtype=np.float32), g2p)[0][0]
                x1, y2 = float(foot[0] - 18.0), float(np.clip(foot[1], 0.42 * h, h - 4))
                x2, y1 = float(foot[0] + 18.0), float(max(10.0, y2 - 36.0))
                boxes_xyxy.append([x1, y1, x2, y2])

            boxes = MagicMock()
            boxes.id.int().tolist.return_value = [o[0] for o in objs]
            boxes.cls.int().tolist.return_value = [o[1] for o in objs]
            boxes.conf.tolist.return_value = [o[2] for o in objs]
            boxes.xyxy.tolist.return_value = boxes_xyxy
            res = MagicMock()
            res.boxes = boxes
            inst.track.return_value = [res]

            det.process_frame(frame, timestamp=t)

        assert det.latest_guidance["calibrated"] is True
        zones_by_id = {a["track_id"]: a["zone"] for a in det.latest_directional_alerts}
        assert zones_by_id[1] == "front"
        assert zones_by_id[2] == "left-front"
        assert zones_by_id[3] == "right-front"
        assert set(det.latest_guidance["zones"].keys()) == {"left-front", "front", "right-front"}


def test_recorded_dashcam_clip_produces_directional_guidance():
    clip_path = ROOT / "data" / "raw" / "videos" / "scooter_nearmiss.mp4"
    if not clip_path.is_file():
        pytest.skip("Recorded demo dashcam clip not present")

    cap = cv2.VideoCapture(str(clip_path))
    assert cap.isOpened()
    frames = []
    for _ in range(6):
        ok, im = cap.read()
        if not ok or im is None:
            break
        frames.append(im)
    cap.release()
    assert len(frames) >= 4
    h, w = frames[0].shape[:2]

    with patch("traffic_conflict.pipeline.stream.YOLO") as mock_yolo_cls:
        inst = MagicMock()
        mock_yolo_cls.return_value = inst
        inst.names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"}

        det = LiveConflictDetector(
            weights="mock.pt",
            homography=default_homography(w, h),
            model_path=None,
            fps_default=30.0,
            mode="fast",
            auto_scale=False,
        )
        for idx, frame in enumerate(frames):
            boxes = MagicMock()
            boxes.id.int().tolist.return_value = [1, 2]
            # Left motorcycle/scooter and front car looming closer across frames
            boxes.xyxy.tolist.return_value = [
                [0.12 * w, 0.50 * h, 0.28 * w, 0.78 * h],
                [0.44 * w, 0.48 * h, 0.58 * w, min(0.92 * h, (0.66 + idx * 0.03) * h)],
            ]
            boxes.cls.int().tolist.return_value = [3, 2]
            boxes.conf.tolist.return_value = [0.88, 0.92]
            res = MagicMock()
            res.boxes = boxes
            inst.track.return_value = [res]

            det.process_frame(frame, timestamp=idx / 30.0)

        assert det.latest_guidance
        zones = {a["track_id"]: a["zone"] for a in det.latest_directional_alerts}
        assert zones[1] in ("left-front", "peripheral")
        assert zones[2] == "front"
