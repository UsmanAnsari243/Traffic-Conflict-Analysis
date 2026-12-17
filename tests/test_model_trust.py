"""SEC-2 and B-03: no model is unpickled unless its hash is registered, and the active model is the one used."""

import hashlib
import pickle
import subprocess

import numpy as np
import pandas as pd
import pytest

import run_all
from traffic_conflict.models import registry, trust
from traffic_conflict.pipeline.stream import LiveConflictDetector
from traffic_conflict.risk.features import FEATURES
from traffic_conflict.risk.scorer import MLScorer
from traffic_conflict.server.routes_platform import handle_v1_post
from traffic_conflict.tracking import tracker


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository with its own models/ folder and database."""
    models = tmp_path / "models"
    (models / "risk").mkdir(parents=True)
    (models / "detector").mkdir()
    monkeypatch.setattr(registry, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "MODELS_ROOT", models.resolve())
    monkeypatch.setattr(tracker, "ROOT", tmp_path)
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "db.sqlite"))
    return tmp_path


def frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({c: rng.random(n) for c in FEATURES})
    f["label"] = (f[FEATURES[0]] > 0.5).astype(int)
    return f


def train(path, seed):
    MLScorer(backend="gbm").fit(frame(seed=seed)).save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Payload:
    """Unpickling this creates a file, standing in for any code a hostile model could run."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (open, (self.marker, "w"))


def test_an_unregistered_file_is_refused_before_anything_runs(repo):
    train(repo / "models/risk/gbm.joblib", 0)
    registry.sync_local_models()
    bad = repo / "models/risk/new.joblib"
    bad.write_bytes(pickle.dumps(Payload(repo / "ran")))
    with pytest.raises(trust.UntrustedModel, match="not registered"):
        MLScorer.load(bad)
    assert not (repo / "ran").exists()


def test_a_replaced_file_is_refused_and_not_trusted_again_by_itself(repo):
    model = repo / "models/risk/gbm.joblib"
    train(model, 0)
    assert MLScorer.load().path == model                      # first use records what is there
    model.write_bytes(pickle.dumps(Payload(repo / "ran")))
    registry.list_registered_models()                         # listing must not register the new bytes
    for attempt in (lambda: MLScorer.load(), lambda: MLScorer.load(model)):
        with pytest.raises(trust.UntrustedModel, match="registered"):
            attempt()
    assert not (repo / "ran").exists()


def test_activating_a_model_changes_what_is_loaded(repo):
    a, b = repo / "models/risk/gbm.joblib", repo / "models/risk/b.joblib"
    sha_a = train(a, 0)
    registry.sync_local_models()
    sha_b = train(b, 1)
    entry = registry.register_model(b, expected_sha256=sha_b)
    assert MLScorer.load().sha256 == sha_a
    registry.activate_model(entry["model_id"])
    assert MLScorer.load().sha256 == sha_b
    first = next(m for m in registry.list_registered_models("risk") if m["sha256"] == sha_a)
    registry.activate_model(first["model_id"])
    assert MLScorer.load().sha256 == sha_a


def test_a_retrained_model_stays_active_once_recorded(repo):
    model = repo / "models/risk/gbm.joblib"
    train(model, 0)
    registry.sync_local_models()
    new = train(model, 1)
    trust.record_created(model)
    assert MLScorer.load().sha256 == new


def test_the_api_will_not_load_a_file_without_its_hash(repo):
    (repo / "models/risk/x.joblib").write_bytes(pickle.dumps(Payload(repo / "ran")))
    body, status = handle_v1_post("/api/v1/models/register", {"path": "models/risk/x.joblib"})
    assert status == 400 and "sha256" in body["error"]
    body, status = handle_v1_post("/api/v1/models/register", {"path": "models/risk/x.joblib", "sha256": "0" * 64})
    assert status == 400 and not (repo / "ran").exists()


def test_a_tampered_detector_is_refused(repo):
    weights = repo / "models/detector/yolo26n.pt"
    weights.write_bytes(b"original")
    registry.sync_local_models()
    trust.verify_weights(weights)
    weights.write_bytes(b"something else")
    with pytest.raises(trust.UntrustedModel):
        trust.verify_weights(weights)
    with pytest.raises(trust.UntrustedModel):
        tracker._load_yolo_into_detector_dir(str(weights))


def test_only_a_detector_the_user_activated_replaces_the_profile_choice(repo):
    for name in ("yolo26n.pt", "yolo26s.pt", "mine.pt"):
        (repo / "models/detector" / name).write_bytes(name.encode())
    registry.sync_local_models()                             # yolo26s is the first-run default
    assert tracker.resolve_profile_spec("fast")["model_label"] != "mine"
    mine = next(m for m in registry.list_registered_models("detector") if m["path"].endswith("mine.pt"))
    registry.activate_model(mine["model_id"])
    for profile in ("fast", "balanced", "accurate"):
        spec = tracker.resolve_profile_spec(profile)
        assert spec["model_label"] == "mine" and spec["weights"].endswith("mine.pt")


def test_the_live_view_says_why_the_model_was_not_loaded(repo):
    model = repo / "models/risk/gbm.joblib"
    train(model, 0)
    registry.sync_local_models()
    model.write_bytes(b"changed")
    with pytest.raises(trust.UntrustedModel) as refused:
        MLScorer.load()
    detector = object.__new__(LiveConflictDetector)
    detector._note_ml_failure(refused.value)
    assert "register_model.py" in detector.ml_error and detector.ml_error.endswith("using the rule score")


def test_run_all_stops_instead_of_retraining_over_a_refused_model(tmp_path, monkeypatch):
    model = tmp_path / "gbm.joblib"
    model.write_bytes(b"x")
    ran = []
    monkeypatch.setattr(run_all, "MODEL", model)
    monkeypatch.setattr(run_all, "run", lambda *a, **k: ran.append(a))
    monkeypatch.setattr(run_all.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, 1, "", "Traceback\ntraffic_conflict.models.trust.UntrustedModel: Model gbm.joblib is not registered"))
    with pytest.raises(SystemExit, match="not registered"):
        run_all.ensure_model(retrain=False)
    assert ran == [] and model.read_bytes() == b"x"
