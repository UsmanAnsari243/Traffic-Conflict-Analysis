"""UX-1: a live source that stops unexpectedly is reported; a video file reaching its end is not an error."""

import os
import time

import cv2
import numpy as np
import pytest

from traffic_conflict.pipeline.camera_manager import CameraSession
from traffic_conflict.pipeline.camera_manager import (
    live_source_lost as _live_source_lost,
)


@pytest.mark.parametrize("source, frames_read, frame_count", [
    ("data/clip.mp4", 319, 319),     # a whole pass through the file
    ("data/clip.mp4", 310, 319),     # container frame counts are approximate
    ("data/clip.mp4", 40, 0),        # length unknown
])
def test_reaching_the_end_of_a_file_is_not_an_error(source, frames_read, frame_count):
    assert _live_source_lost(source, frames_read, frame_count) is None


@pytest.mark.parametrize("source, frames_read, frame_count", [
    ("data/clip.mp4", 34, 319),      # cut off part way
    ("data/clip.mp4", 0, 319),       # a looping file that gives nothing after the rewind
    ("data/clip.mp4", 0, 0),
    ("rtsp://camera/stream", 500, 0),
    (0, 12, 0),                      # webcam index
])
def test_a_source_that_stops_delivering_is_an_error(source, frames_read, frame_count):
    assert _live_source_lost(source, frames_read, frame_count)


class _NoDetector:
    def __init__(self, **_):
        self.latest_tracks = []

    def process_frame(self, frame, timestamp=None):
        return frame, []


@pytest.mark.parametrize("loop_file", [True, False])
def test_a_camera_whose_video_is_cut_reports_failure(tmp_path, monkeypatch, loop_file):
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "t.db"))
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    rng = np.random.default_rng(0)     # noise does not compress, so the decoder cannot buffer the whole file
    for _ in range(90):
        writer.write(rng.integers(0, 255, (240, 320, 3), np.uint8))
    writer.release()
    session = CameraSession("cam", source=str(video), loop_file=loop_file, detector_factory=_NoDetector)
    session.start()
    deadline = time.monotonic() + 30
    while session.snapshot()["frame"] < 10 and time.monotonic() < deadline:
        time.sleep(0.05)
    os.truncate(video, 2048)
    while session.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    ended = session.snapshot()          # read before stop(), which is a deliberate stop and says so
    session.stop()
    assert ended["state"] == "failed" and ended["error"]
