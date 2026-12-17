"""N-A2-7: the synthetic benchmark labels are scripted, and the published figures say so.

These numbers pin how far the hand-typed labels are from the trajectories, so the wording stays accurate.
"""

from pathlib import Path

import numpy as np

from traffic_conflict.trajectory.benchmark_adapter import generate_benchmark_suite

ROOT = Path(__file__).resolve().parents[1]


def _xy(traj, track_id):
    rows = traj[traj.track_id == track_id].sort_values("t")
    return rows.t.to_numpy(), rows.x.to_numpy(), rows.y.to_numpy()


def test_labels_do_not_all_agree_with_the_trajectories(tmp_path):
    suite = generate_benchmark_suite(tmp_path)
    traj, _ = suite["benchmark_highway_rear_end"]
    t, lead_x, _ = _xy(traj, 1)
    _, follower_x, _ = _xy(traj, 2)
    assert (lead_x - follower_x)[-1] < -100            # the follower drives straight through the lead
    for name, a, b, t_at, apart, t_crit in (
            ("benchmark_junction_crossing", 10, 20, 6.0, 0.0, 6.0),
            ("benchmark_highway_cut_in", 30, 31, 6.0, 4.26, 5.5)):
        traj, gt = suite[name]
        t, ax, ay = _xy(traj, a)
        _, bx, by = _xy(traj, b)
        dist = np.hypot(ax - bx, ay - by)
        assert round(float(t[dist.argmin()]), 1) == t_at and abs(float(dist.min()) - apart) < 0.05
        assert float(gt.t_crit.iloc[0]) == t_crit


def test_published_figures_say_the_times_are_scripted():
    for path in (ROOT / "README.md", ROOT / "report" / "final_report.md"):
        line = next(l for l in path.read_text(encoding="utf-8").splitlines() if "lead gain" in l and "benchmark" in l.lower())
        assert "hand-entered" in line, path.name
    assert "Ground-Truth" not in (ROOT / "scripts" / "evaluate_benchmark.py").read_text(encoding="utf-8")
