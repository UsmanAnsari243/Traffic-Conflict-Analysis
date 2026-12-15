"""N-A1-5: a box cut off by the zoom crop does not move the full box found in the whole frame."""

import numpy as np

from traffic_conflict.tracking.tracker import (
    compute_horizon_crop_rect,
    fuse_multiscale_detections,
)


def test_a_box_clipped_by_the_crop_leaves_the_ground_contact_where_it_is():
    x0, y0, _, y1 = rect = compute_horizon_crop_rect(1280, 720)
    full = np.array([[600.0, 400.0, 700.0, 500.0]], np.float32)
    clipped = np.array([[600.0 - x0, 400.0 - y0, 700.0 - x0, float(y1 - y0)]], np.float32)
    boxes, confs, _ = fuse_multiscale_detections(full, np.array([0.5]), ["car"], clipped, np.array([0.6]), ["car"],
                                                 rect, 1280)
    assert len(boxes) == 1 and np.allclose(boxes[0], full[0])
    assert confs[0] > 0.6
