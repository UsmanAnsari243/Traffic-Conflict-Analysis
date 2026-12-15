from pathlib import Path


def test_the_ego_track_id_is_defined_once():
    root = Path(__file__).resolve().parents[1] / "src/traffic_conflict"
    defs = [p.name for p in root.rglob("*.py") if any(l.startswith("EGO_TRACK_ID =") for l in p.read_text(encoding="utf-8").splitlines())]
    assert defs == ["io.py"]
    from traffic_conflict.analytics import traffic_stats
    from traffic_conflict.trajectory import motion
    from traffic_conflict.utils import io
    assert traffic_stats.EGO_TRACK_ID is motion.EGO_TRACK_ID is io.EGO_TRACK_ID
