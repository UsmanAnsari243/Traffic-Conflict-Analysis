import cv2
import numpy as np
import pandas as pd

from traffic_conflict.trajectory.calibration import fit_homography, reprojection_error_m
from traffic_conflict.trajectory.motion import tracks_to_trajectories
from traffic_conflict.utils.io import validate_trajectories

WORLD = [[0, 0], [40, 0], [40, 30], [0, 30]]
PIX = [[200, 700], [1080, 700], [800, 150], [480, 150]]


def test_homography_recovers_points():
    H = fit_homography(PIX, WORLD)
    assert reprojection_error_m(H, PIX, WORLD) < 1e-3


def test_tracks_to_trajectories_gives_metres_per_second():
    # one car driving at 12 m/s along y = 15 m, seen by a perspective camera at 30 fps with 1 px jitter
    fps, n = 30, 90
    t = np.arange(n) / fps
    world = np.c_[5 + 12 * t, np.full(n, 15.0)].astype(np.float32)
    H_w2p = cv2.getPerspectiveTransform(np.float32(WORLD), np.float32(PIX))
    uv = cv2.perspectiveTransform(world.reshape(-1, 1, 2), H_w2p).reshape(-1, 2)
    uv += np.random.default_rng(0).normal(0, 1.0, uv.shape)
    tracks = pd.DataFrame({"scene_id": "cam", "frame": np.arange(n), "track_id": 7, "cls": "car",
                           "conf": 0.9, "x1": uv[:, 0] - 20, "x2": uv[:, 0] + 20,
                           "y1": uv[:, 1] - 30, "y2": uv[:, 1]})
    tracks = tracks.drop(index=[40, 41, 42])          # a short detection gap
    traj = validate_trajectories(tracks_to_trajectories(tracks, fit_homography(PIX, WORLD), fps))
    mid = traj[(traj.t > 0.5) & (traj.t < 2.5)]       # ignore the smoothing edges
    assert abs(mid.speed.median() - 12) < 0.5
    assert abs(np.degrees(mid.heading.median())) < 5  # driving along +x
