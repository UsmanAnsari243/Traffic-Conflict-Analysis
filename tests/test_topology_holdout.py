"""SCI-5: a road network can be held out entirely; training to a new path leaves the canonical manifest alone."""

import sys
from pathlib import Path

import pytest

from traffic_conflict.risk.manifest import topology_holdout_split, topology_of

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_risk  # noqa: E402

TRAIN = ["near_miss_s1", "safe_interaction_s4", "highway_cutin_s1", "arterial_cross_s101"]
VAL = ["near_miss_s2", "highway_cutin_s104"]
TEST = ["near_miss_s3", "highway_cutin_s105"]


def test_scene_names_map_to_their_road_network():
    assert topology_of("near_miss_s1") == topology_of("after_intervention_s3") == "urban_grid"
    assert topology_of("highway_cutin_s105") == "highway_cutin"


def test_the_held_out_network_is_only_tested():
    train, val, test = topology_holdout_split(TRAIN, VAL, TEST, "highway_cutin")
    assert train == ["near_miss_s1", "safe_interaction_s4", "arterial_cross_s101"] and val == ["near_miss_s2"]
    assert test == ["highway_cutin_s1", "highway_cutin_s104", "highway_cutin_s105"]


@pytest.mark.parametrize("holdout", ["no_such_network", "urban_grid"])
def test_a_split_that_would_be_empty_is_refused(holdout):
    with pytest.raises(ValueError):
        topology_holdout_split(["near_miss_s1"], ["near_miss_s2"], ["near_miss_s3"], holdout)


def test_holdout_training_cannot_target_the_published_model(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_risk.py", "--holdout-topology", "highway_cutin"])
    with pytest.raises(SystemExit, match="--out"):
        train_risk.main()


def test_only_the_canonical_model_updates_the_canonical_manifest():
    assert train_risk.manifest_target(ROOT / "models/risk/gbm.joblib") is None
    other = ROOT / "models/risk_phase6/gbm.joblib"
    assert train_risk.manifest_target(other) == other.with_suffix(".manifest.json")
    assert train_risk.manifest_target(ROOT / "models/risk/gbm_ttc.joblib") != None   # noqa: E711
