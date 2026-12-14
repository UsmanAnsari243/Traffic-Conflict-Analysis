"""A stream viewer must not starve the camera it is watching."""

import time

from traffic_conflict.pipeline.camera_manager import CameraSession


def test_a_viewer_who_arrives_before_the_first_frame_waits_instead_of_spinning():
    session = CameraSession("cam", source="data/clip.mp4")
    started = time.monotonic()
    seq, jpeg = session.wait_next_jpeg(-1, timeout_s=0.5)     # what the stream handler passes first
    assert jpeg is None
    assert time.monotonic() - started >= 0.4     # an immediate return is a busy loop that starves processing
