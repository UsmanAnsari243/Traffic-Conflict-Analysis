"""CAL-1: the focus of expansion comes from the background, not from the vehicles moving across it."""

import cv2
import numpy as np
import pandas as pd

from traffic_conflict.trajectory.calibration import _vp_from_foe

W, H_PX = 640, 360
FOE = (380.0, 110.0)


def _texture(seed, w, h, n):
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 100, np.uint8)
    for _ in range(n):
        x, y = int(rng.uniform(0, w - 12)), int(rng.uniform(0, h - 12))
        cv2.rectangle(img, (x, y), (x + int(rng.uniform(4, 11)), y + int(rng.uniform(4, 11))),
                      int(rng.uniform(0, 255)), -1)
    return img


def test_a_vehicle_crossing_the_view_does_not_move_the_focus_of_expansion():
    background = _texture(1, W, H_PX, 120)
    grow = cv2.getRotationMatrix2D(FOE, 0.0, 1.05)                    # driving towards FOE
    later = cv2.warpAffine(background, grow, (W, H_PX), borderMode=cv2.BORDER_REPLICATE)
    truck = _texture(2, W, H_PX, 700)                                 # a large truck turning in front,
    turning = cv2.getRotationMatrix2D((180.0, 80.0), 0.0, 1.05)       # whose motion points somewhere else
    moved = cv2.warpAffine(truck, turning, (W, H_PX), borderMode=cv2.BORDER_REPLICATE)
    first, second = background.copy(), later.copy()
    first[90:350, 30:330] = truck[90:350, 30:330]
    second[90:350, 30:330] = moved[90:350, 30:330]
    sampled = {"sw": W, "sh": H_PX, "scale": 1.0, "pairs_gray": [(first, second)], "pair_starts": [0]}
    boxes = pd.DataFrame([{"frame": 0, "track_id": 1, "x1": 30.0, "y1": 90.0, "x2": 330.0, "y2": 350.0}])

    vp = _vp_from_foe("unused", W, H_PX, sampled=sampled, tracks=boxes)
    assert vp is not None
    assert np.hypot(vp[0] - FOE[0], vp[1] - FOE[1]) < 20.0, vp


def test_focal_length_precedence_metadata_and_assumed_default(tmp_path, monkeypatch):
    import pytest

    from traffic_conflict.trajectory import calibration as cal

    # 1. assumed_default fallback when no tracks and no metadata
    f_def, src_def = cal.estimate_focal_length_px(None, 640.0, 250.0, 1280, 720)
    assert src_def == "assumed_default"
    assert f_def == pytest.approx(0.78 * 1280)

    # 2. Explicit focal_px overrides fov_deg and calib_meta
    f1, _, _, m1 = cal.calibrate_camera_from_tracks(
        None,
        640.0,
        250.0,
        1280,
        720,
        focal_px=950.0,
        fov_deg=90.0,
        calib_meta={"focal_px": 700.0, "img_w": 1280},
        return_meta=True,
    )
    assert f1 == pytest.approx(950.0)
    assert m1["focal_source"] == "calibration_file"

    # 3. Explicit fov_deg overrides calib_meta
    f2, _, _, m2 = cal.calibrate_camera_from_tracks(
        None,
        320.0,
        180.0,
        640,
        360,
        fov_deg=90.0,
        calib_meta={"focal_px": 1000.0, "img_w": 1280},
        return_meta=True,
    )
    assert f2 == pytest.approx(320.0)
    assert m2["focal_source"] == "calibration_file"

    # 4. Calibration JSON parsing + invalid value handling + auto_estimate_homography info forwarding
    meta_path = tmp_path / "calib.json"
    meta_path.write_text('{"img_w": 1920, "focal_px": 1500, "fov_deg": "bad"}', encoding="utf-8")
    loaded = cal.load_calibration_metadata(meta_path)
    assert loaded["focal_px"] == pytest.approx(1500.0)
    assert loaded["fov_deg"] is None

    monkeypatch.setattr(cal, "_vp_from_tracks", lambda *_: (640.0, 240.0, 12))
    info = {}
    H = cal.auto_estimate_homography(img_w=960, img_h=540, calib_meta=loaded, info=info)
    assert info == {"focal_source": "calibration_file", "focal_px": 750.0}
    assert np.allclose(H, cal.pinhole_homography(960, 540, 640.0, 240.0, focal_px=750.0))
