"""Pixel-to-world (homography) calibration so speeds are in m/s, not px/frame."""
import json

import cv2
import numpy as np


def fit_homography(pixel_pts, world_pts) -> np.ndarray:
    """pixel_pts: >=4 (u, v) points in the image; world_pts: the same points in metres (x, y)."""
    H, _ = cv2.findHomography(np.float32(pixel_pts), np.float32(world_pts), method=0)
    return H


def pixels_to_metres(H: np.ndarray, uv) -> np.ndarray:
    pts = np.float32(uv).reshape(-1, 1, 2)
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
