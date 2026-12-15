"""N-A1-2, N-A1-3: a brief overlap does not delete a whole road user."""

import pandas as pd

from traffic_conflict.tracking.tracker import (
    deduplicate_overlapping_tracks,
    fuse_rider_tracks,
)


def _rows(tid, cls, frames, x=lambda f: 100.0, conf=0.8, box=(40.0, 80.0), y=160.0):
    return [{"scene_id": "s", "frame": f, "track_id": tid, "cls": cls, "conf": conf, "x1": x(f), "y1": y, "x2": x(f) + box[0],
                 "y2": y + box[1]} for f in frames]


def test_a_pedestrian_walking_past_a_parked_bicycle_is_kept():
    walker = _rows(30, "person", range(100), x=lambda f: 100.0 + 3.0 * f)
    parked = _rows(40, "bicycle", range(40, 45), x=lambda f: 226.0, box=(60.0, 60.0), y=200.0)
    out = fuse_rider_tracks(pd.DataFrame(walker + parked))
    assert (out.track_id == 30).sum() == 100


def test_a_new_id_on_the_same_car_continues_the_track():
    car = lambda f: 100.0 + 2.0 * f
    first = _rows(1, "car", range(100), x=car, conf=0.9, box=(80.0, 60.0))
    second = _rows(2, "car", range(97, 147), x=car, conf=0.6, box=(80.0, 60.0))
    out = deduplicate_overlapping_tracks(pd.DataFrame(first + second))
    assert set(out.track_id) == {1}
    assert sorted(out.frame) == list(range(147))


def test_a_rider_whose_bike_is_only_sometimes_detected_is_still_one_road_user():
    rider = _rows(10, "person", range(100), x=lambda f: 108.0, box=(34.0, 75.0))
    bike = _rows(20, "motorcycle", range(30, 60), x=lambda f: 100.0, box=(50.0, 60.0), y=200.0)
    out = fuse_rider_tracks(pd.DataFrame(rider + bike))
    assert set(out.track_id) == {20}
