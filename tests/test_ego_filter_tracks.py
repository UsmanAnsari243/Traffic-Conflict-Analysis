"""N-A1-1: what is on the camera's own mount is decided from a whole track, not from one frame."""

import cv2
import numpy as np

from traffic_conflict.tracking import tracker


class _EchoTracker:
    def update(self, dets, img=None):
        ids = np.where(dets.conf > 0.8, 1.0, 2.0)            # the two synthetic boxes keep their ids
        return np.column_stack([dets.xyxy, ids, dets.conf, dets.cls, np.arange(len(ids))])


def _run(tmp_path, monkeypatch, pan_px):
    """30 frames of textured road; the camera pans ``pan_px`` per frame. Returns the tracks."""
    rng = np.random.default_rng(1)
    ground = np.full((720, 2000, 3), 90, np.uint8)
    for _ in range(2500):
        x, y = int(rng.uniform(0, 1980)), int(rng.uniform(0, 700))
        cv2.rectangle(ground, (x, y), (x + int(rng.uniform(6, 18)), y + int(rng.uniform(6, 18))),
                      tuple(int(c) for c in rng.uniform(0, 255, 3)), -1)
    video = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
    for i in range(30):
        writer.write(np.ascontiguousarray(ground[:, pan_px * i:pan_px * i + 1280]))
    writer.release()
    frame = iter(range(30))

    def boxes(self, pred):
        i = next(frame)
        car = [40.0 * i, 520.0, 40.0 * i + 400.0, 660.0]     # sweeps across the lower frame
        hood = [200.0, 600.0, 1100.0, 718.0]                 # never moves
        return np.array([car, hood], np.float32), np.array([0.9, 0.7], np.float32), ["car", "car"]

    monkeypatch.setattr(tracker, "build_ultralytics_tracker", lambda cfg: _EchoTracker())
    monkeypatch.setattr(tracker.MultiScaleTrafficDetector, "_extract_raw", boxes)
    model = type("M", (), {"predict": lambda self, *a, **k: [None], "names": {2: "car"}})()
    return tracker.track_video(str(video), scene_id="s", weights="x.pt", model=model, multiscale=True)[0]


def test_fixed_camera_a_car_crossing_the_foreground_survives_and_the_hood_does_not(tmp_path, monkeypatch):
    tracks = _run(tmp_path, monkeypatch, pan_px=0)
    assert set(tracks.track_id) == {1} and len(tracks) >= 28


def test_moving_camera_keeps_the_single_frame_filter(tmp_path, monkeypatch):
    tracks = _run(tmp_path, monkeypatch, pan_px=12)
    assert 2 not in set(tracks.track_id)
    assert not ((tracks.y1 >= 0.70 * 720) & (tracks.y2 >= 0.88 * 720)).any()
