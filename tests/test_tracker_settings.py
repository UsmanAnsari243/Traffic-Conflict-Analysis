from pathlib import Path

import yaml

from traffic_conflict.tracking.tracker import (
    compute_horizon_crop_rect,
    resolve_profile_spec,
    resolve_tracker_config,
)

ROOT = Path(__file__).resolve().parents[1]


def test_a_bare_tracker_name_loads_the_traffic_tuned_file():
    for name in ("botsort", "bytetrack"):
        assert Path(resolve_tracker_config(name)).name == f"traffic_{name}.yaml"


def test_the_stock_preset_is_still_available_by_its_file_name():
    assert resolve_tracker_config("botsort.yaml") == "botsort.yaml"


def test_the_low_threshold_is_one_the_detector_can_actually_deliver():
    floor = min(resolve_profile_spec(p)["conf"] for p in ("fast", "balanced", "accurate", "sota"))
    for name in ("botsort", "bytetrack"):
        cfg = yaml.safe_load((ROOT / "configs" / f"traffic_{name}.yaml").read_text(encoding="utf-8"))
        assert floor <= cfg["track_low_thresh"] < cfg["track_high_thresh"]


def test_the_crop_really_magnifies_the_horizon():
    for w, h in ((480, 368), (1280, 720), (1920, 1080)):
        x0, _, x1, _ = compute_horizon_crop_rect(w, h)
        assert w / (x1 - x0) >= 1.9
        assert abs((x0 + x1) / 2 - w / 2) <= 1
