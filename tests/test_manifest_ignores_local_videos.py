"""A saved dataset manifest does not depend on which video files happen to be on this machine (N-G-3)."""
import json

import pandas as pd

from traffic_conflict.risk import manifest as mf


def _build(tmp_path, monkeypatch, videos, persist):
    feature_dir = tmp_path / "features"
    feature_dir.mkdir(exist_ok=True)
    pd.DataFrame({"ttc_capped": [1.0], "label": [0]}).to_parquet(feature_dir / "safe_interaction_s1.parquet")
    root = tmp_path / "root"
    (root / "data/raw/videos").mkdir(parents=True, exist_ok=True)
    for name in videos:
        (root / "data/raw/videos" / name).write_bytes(b"x")
    monkeypatch.setattr(mf, "ROOT", root)
    out = tmp_path / "m.json"
    built = mf.build_dataset_manifest(train_scenes=["safe_interaction_s1"], val_scenes=[], test_scenes=[],
                                      feature_dir=feature_dir, out_path=out, persist=persist)
    return built, out


def test_saved_manifest_is_the_same_with_and_without_local_videos(tmp_path, monkeypatch):
    _, with_videos = _build(tmp_path, monkeypatch, ["WhatsApp Video 2026-11-30 at 10.11.12.mp4"], True)
    first = json.loads(with_videos.read_text(encoding="utf-8"))
    _, without = _build(tmp_path, monkeypatch, [], True)
    second = json.loads(without.read_text(encoding="utf-8"))
    for key in ("generated_at_utc",):
        first.pop(key, None); second.pop(key, None)
    assert first == second
    assert first["real_world_videos"] == [] and "WhatsApp" not in json.dumps(first)


def test_an_in_memory_manifest_still_lists_local_videos(tmp_path, monkeypatch):
    built, _ = _build(tmp_path, monkeypatch, ["clip_a.mp4"], False)
    assert built["real_world_videos"] == ["clip_a.mp4"]
