"""CAL-2: only the camera moving counts as drift, not traffic or a frame that cannot be judged."""

import cv2
import numpy as np

from traffic_conflict.trajectory.calibration import (
    DriftMonitor,
    detect_calibration_drift,
)

H_PX, W = 360, 480


def _scene(seed=1):
    rng = np.random.default_rng(seed)
    img = np.full((H_PX, W, 3), 90, np.uint8)
    for _ in range(140):
        x, y = int(rng.uniform(0, W - 20)), int(rng.uniform(0, H_PX - 20))
        cv2.rectangle(img, (x, y), (x + int(rng.uniform(6, 18)), y + int(rng.uniform(6, 18))),
                      tuple(int(c) for c in rng.uniform(0, 255, 3)), -1)
    return img


def _shift(img, dx):
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, 0]]), (W, H_PX), borderMode=cv2.BORDER_REPLICATE)


def _plain_with_vehicle(x):
    img = np.full((H_PX, W, 3), 90, np.uint8)
    img[40:180, x:x + 140] = cv2.resize(_scene(5), (140, 140))
    return img


def test_a_shifted_camera_is_still_detected():
    assert detect_calibration_drift(_scene(), _shift(_scene(), 25))["drift_detected"]


def test_one_large_vehicle_on_a_plain_background_is_not_drift():
    assert not detect_calibration_drift(_plain_with_vehicle(60), _plain_with_vehicle(100))["drift_detected"]


def test_a_blank_frame_is_not_judged():
    result = detect_calibration_drift(_scene(), np.zeros((H_PX, W, 3), np.uint8))
    assert not result["drift_detected"] and result["evaluated"] is False


def test_the_flag_needs_two_checks_and_clears_again():
    base, moved = _scene(), _shift(_scene(), 25)
    monitor = DriftMonitor(base)
    assert monitor.check(moved) is False
    assert monitor.check(moved) is True
    assert monitor.check(np.zeros_like(base)) is True       # nothing to judge: keep what is known
    assert monitor.check(base) is False


def test_foreground_box_masking_and_moving_camera_gating():
    base = _scene(2)
    cur = base.copy()
    # A moving truck fills a large portion of the upper band, while the static background does not move
    truck_patch = cv2.resize(_scene(9), (260, 160))
    base[20:180, 40:300] = truck_patch
    cur[20:180, 140:400] = truck_patch

    res = detect_calibration_drift(
        base,
        cur,
        foreground_boxes=[(40, 20, 400, 180)],
    )
    assert res["drift_detected"] is False

    # Moving dashcam mode clears and suppresses drift flags even when the scene translates
    monitor = DriftMonitor(base)
    shifted = _shift(base, 30)
    assert monitor.check(shifted, camera_mode="static") is False
    assert monitor.check(shifted, camera_mode="static") is True
    assert monitor.check(shifted, camera_mode="moving") is False
    assert monitor.flag is False
