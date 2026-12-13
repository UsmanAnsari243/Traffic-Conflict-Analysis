"""The committed evaluation record must match the committed files on every platform."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def test_recorded_hashes_match_checked_out_files():
    record = json.loads((ROOT / "evaluation/results/comprehensive_metrics.json").read_text(encoding="utf-8"))
    run = record["evaluation_run"]
    assert run["results_sha256"]
    for name, expected in run["results_sha256"].items():
        assert _sha(f"evaluation/results/{name}") == expected, name
    assert _sha("data/manifests/dataset_manifest.json") == run["dataset_manifest_sha256"]
    assert _sha("models/risk/gbm.json") == run["training_metadata_sha256"]


def test_model_that_differs_from_its_metadata_is_reported(tmp_path):
    from traffic_conflict.risk.scorer import model_metadata_mismatch

    model = tmp_path / "gbm.joblib"
    model.write_bytes(b"model")
    assert "could not be checked" in model_metadata_mismatch(model)
    model.with_suffix(".json").write_text(json.dumps({"artifact_sha256": _sha_of(b"model")}))
    assert model_metadata_mismatch(model) is None
    model.write_bytes(b"other model")
    assert "is not the model described" in model_metadata_mismatch(model)


def _sha_of(data):
    return hashlib.sha256(data).hexdigest()
