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
