"""Turns per-frame tracks into trajectories with speed, heading and acceleration."""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from ..utils.io import TRAJ_COLUMNS
from .calibration import pixels_to_metres


def _smooth_derive(track: pd.DataFrame, fps: float) -> pd.DataFrame:
    n = len(track)
    win = min(int(fps * 0.5) | 1, n if n % 2 else n - 1)   # ~0.5 s odd window
    dt = 1.0 / fps
    tr = track.copy()
    tr["x"] = savgol_filter(track["x"], win, 2)
    tr["y"] = savgol_filter(track["y"], win, 2)
    tr["vx"] = savgol_filter(track["x"], win, 2, deriv=1, delta=dt)
    tr["vy"] = savgol_filter(track["y"], win, 2, deriv=1, delta=dt)
    tr["speed"] = np.hypot(tr["vx"], tr["vy"])
    tr["accel"] = savgol_filter(tr["speed"], win, 2, deriv=1, delta=dt)
    heading = np.arctan2(tr["vy"], tr["vx"])
    tr["heading"] = pd.Series(np.where(tr["speed"] > 0.5, heading, np.nan),
                              index=tr.index).ffill().bfill().fillna(0.0)
    return tr


def tracks_to_trajectories(tracks: pd.DataFrame, H: np.ndarray, fps: float,
                           out_hz: float = 10.0, min_seconds: float = 1.0) -> pd.DataFrame:
    tracks = tracks.sort_values(["track_id", "frame"]).copy()
    # ground contact point = bottom-centre of the box, NOT the box centre
    tracks["u"] = (tracks["x1"] + tracks["x2"]) / 2
    tracks["v"] = tracks["y2"]
    xy = pixels_to_metres(H, tracks[["u", "v"]].to_numpy())
    tracks["x"], tracks["y"] = xy[:, 0], xy[:, 1]

    out = []
    for _, tr in tracks.groupby("track_id"):
        if len(tr) < fps * min_seconds:          # drop flicker tracks
            continue
        # fill frames where the detector missed the car (up to 1 s) by interpolation
        tr = tr.set_index("frame").reindex(range(tr.frame.min(), tr.frame.max() + 1))
        tr[["x", "y", "u", "v"]] = tr[["x", "y", "u", "v"]].interpolate(limit=int(fps))
        tr = tr.ffill().rename_axis("frame").reset_index().dropna(subset=["x"])
        out.append(_smooth_derive(tr, fps))
    traj = pd.concat(out, ignore_index=True)
    step = max(1, round(fps / out_hz))
    traj = traj[traj.frame % step == 0].copy()   # resample to ~10 Hz
    traj["t"] = traj["frame"] / fps
    traj["source"] = "video"
    traj["track_id"] = traj["track_id"].astype(int)
    return traj[TRAJ_COLUMNS].reset_index(drop=True)
