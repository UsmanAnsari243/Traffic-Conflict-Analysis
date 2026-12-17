"""Event playback uses recorded point times, never invented ones (N-D-5)."""
import pandas as pd

from traffic_conflict.server import api_server
from traffic_conflict.server.studio_bridge import _build_traj_from_report_bev


def test_playback_uses_the_recorded_times_of_each_point():
    traj = pd.DataFrame({"track_id": 1, "t": [4.0, 5.0, 6.0], "x": [0.0, 10.0, 20.0], "y": 0.0, "cls": "car"})
    bev = api_server._build_bev_map(traj, None, None)
    assert bev["tracks"][0]["times"] == [4.0, 5.0, 6.0]
    samples = _build_traj_from_report_bev({"bev_map": bev, "video_duration_s": 60.0})
    assert [s["t"] for s in samples] == [4.0, 5.0, 6.0]
    assert [s["speed"] for s in samples] == [None, 10.0, 10.0]


def test_a_report_without_point_times_gets_no_invented_times_or_speeds():
    bev = {"tracks": [{"id": 1, "cls": "car", "points": [[0, 0], [10, 0]]}]}
    assert _build_traj_from_report_bev({"bev_map": bev, "video_duration_s": 60.0}) == []
