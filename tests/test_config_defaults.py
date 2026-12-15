"""DEAD-8: configs/default.yaml is wired into utils.config helpers and downstream callers."""
from __future__ import annotations

import importlib
from pathlib import Path

from traffic_conflict.risk import dataset as dataset_mod
from traffic_conflict.utils import config as config_mod


def test_default_yaml_keys_are_read():
    config_mod.cfg.cache_clear()
    raw = config_mod.cfg("default")
    assert raw["paths"]["features"] == "data/processed/features/scenes"
    assert raw["video"]["fps"] == 30
    assert raw["video"]["resize_width"] == 1280

    assert config_mod.default_path("features") == config_mod.ROOT / "data/processed/features/scenes"
    assert config_mod.default_path("models_detector") == config_mod.ROOT / "models/detector"
    assert config_mod.default_video_setting("fps") == 30
    assert config_mod.default_video_setting("resize_width") == 1280
    assert dataset_mod.FEATURE_DIR == config_mod.default_path("features")


def test_overriding_default_cfg_honors_custom_paths_and_video_settings(tmp_path, monkeypatch):
    custom_feat = tmp_path / "custom_features"
    custom_cfg = {
        "paths": {"features": str(custom_feat), "models_detector": "custom_models/det"},
        "video": {"fps": 24, "resize_width": 960},
    }
    monkeypatch.setattr(config_mod, "cfg", lambda name: custom_cfg if name == "default" else {})

    assert config_mod.default_path("features") == Path(custom_feat)
    assert config_mod.default_path("models_detector") == config_mod.ROOT / "custom_models/det"
    assert config_mod.default_video_setting("fps") == 24
    assert config_mod.default_video_setting("resize_width") == 960

    try:
        reloaded = importlib.reload(dataset_mod)
        assert reloaded.FEATURE_DIR == Path(custom_feat)
    finally:
        monkeypatch.undo()
        config_mod.cfg.cache_clear()
        importlib.reload(dataset_mod)
