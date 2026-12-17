"""P6-3: the click calibrator stops with a message when the window is closed or too few points were clicked."""

import runpy
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

SCRIPT = str(Path(__file__).resolve().parents[1] / "scripts" / "calibrate.py")


@pytest.mark.parametrize("key, visible", [(ord("q"), 1.0), (-1, 0.0)], ids=["q pressed", "window closed"])
def test_too_few_points_ends_with_a_message(tmp_path, monkeypatch, key, visible):
    video = tmp_path / "v.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    out.write(np.zeros((48, 64, 3), np.uint8))
    out.release()
    frames = []

    def show(*_):
        frames.append(1)
        assert len(frames) < 50, "the loop did not end"

    for name, stub in (("namedWindow", lambda *a: None), ("setMouseCallback", lambda *a: None), ("imshow", show),
                       ("destroyAllWindows", lambda: None), ("waitKey", lambda *a: key),
                       ("getWindowProperty", lambda *a: visible)):
        monkeypatch.setattr(cv2, name, stub)
    monkeypatch.setattr(sys, "argv", ["calibrate.py", "--video", str(video), "--out", str(tmp_path / "c.json")])
    with pytest.raises(SystemExit, match="at least 4 points"):
        runpy.run_path(SCRIPT, run_name="__main__")
    assert not (tmp_path / "c.json").exists()
