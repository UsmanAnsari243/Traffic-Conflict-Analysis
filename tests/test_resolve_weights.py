"""B-12: resolve_weights does what prefer_finetuned says; without it, a named weight wins."""

from pathlib import Path

import pytest

from traffic_conflict.tracking import tracker


@pytest.fixture
def weights(tmp_path, monkeypatch):
    tuned, named = tmp_path / "tuned.pt", tmp_path / "named.pt"
    tuned.write_bytes(b"t")
    named.write_bytes(b"n")
    settings = {"finetuned_model": str(tuned), "model": str(named), "prefer_finetuned": True, "prefer_exported": False}
    monkeypatch.setattr(tracker, "get", lambda section, key, default=None: settings.get(key, default))
    monkeypatch.setattr(tracker.Path, "mkdir", lambda *a, **k: None)
    return tuned, named


def test_asking_for_the_fine_tuned_weight_is_honoured_when_a_name_is_given(weights):
    tuned, named = weights
    assert Path(tracker.resolve_weights(str(named), prefer_finetuned=True)) == tuned


@pytest.mark.parametrize("prefer", [False, None])
def test_a_named_weight_wins_otherwise(weights, prefer):
    _, named = weights
    assert Path(tracker.resolve_weights(str(named), prefer_finetuned=prefer)) == named


def test_with_no_name_the_setting_decides(weights):
    tuned, named = weights
    assert Path(tracker.resolve_weights()) == tuned
    assert Path(tracker.resolve_weights(prefer_finetuned=False)) == named


def test_without_the_fine_tuned_file_the_name_is_used(weights):
    tuned, named = weights
    tuned.unlink()
    assert Path(tracker.resolve_weights(str(named), prefer_finetuned=True)) == named
