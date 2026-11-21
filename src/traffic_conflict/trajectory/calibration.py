"""Pixel-to-world (homography) calibration so speeds are in m/s, not px/frame."""
import json

import cv2
import numpy as np


def fit_homography(pixel_pts, world_pts) -> np.ndarray:
    """pixel_pts: >=4 (u, v) points in the image; world_pts: the same points in metres (x, y)."""
    H, _ = cv2.findHomography(np.float32(pixel_pts), np.float32(world_pts), method=0)
    return H


def pixels_to_metres(H: np.ndarray, uv, min_v: float | None = None) -> np.ndarray:
    pts = np.float32(uv).copy()
    if min_v is not None and len(pts):
        pts[:, 1] = np.maximum(pts[:, 1], min_v)
    pts = pts.reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def reprojection_error_m(H, pixel_pts, world_pts) -> float:
    """Mean error in metres when mapping the calibration points. Aim for < 0.5 m."""
    est = pixels_to_metres(H, pixel_pts)
    return float(np.linalg.norm(est - np.float32(world_pts), axis=1).mean())


def save_calibration(path, pixel_pts, world_pts):
    with open(path, "w") as f:
        json.dump({"pixel_pts": pixel_pts, "world_pts": world_pts}, f, indent=2)


def load_homography(path) -> np.ndarray:
    with open(path) as f:
        c = json.load(f)
    return fit_homography(c["pixel_pts"], c["world_pts"])


def default_homography(img_w: int = 1280, img_h: int = 720) -> np.ndarray:
    """Create a default perspective homography mapping a standard perspective view to 40x25m."""
    pixel_pts = [
        [img_w * 0.25, img_h * 0.40],
        [img_w * 0.75, img_h * 0.40],
        [img_w * 0.95, img_h * 0.95],
        [img_w * 0.05, img_h * 0.95],
    ]
    world_pts = [
        [0.0, 40.0],
        [25.0, 40.0],
        [25.0, 0.0],
        [0.0, 0.0],
    ]
    return fit_homography(pixel_pts, world_pts)

