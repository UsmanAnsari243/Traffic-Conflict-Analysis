"""Small checks for modules and scripts that had no test."""
import py_compile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("path", sorted((ROOT / "scripts").glob("*.py")) + [ROOT / "run_all.py"], ids=lambda p: p.name)
def test_every_script_compiles(path, tmp_path):
    py_compile.compile(str(path), cfile=str(tmp_path / "out.pyc"), doraise=True)


def test_detector_keeps_only_target_classes():
    from traffic_conflict.detection.detector import VehicleDetector

    fake = SimpleNamespace(id_to_name={2: "car"})
    class Boxes:
        xyxy, conf, cls = np.array([[0, 0, 1, 1], [1, 1, 2, 2]]), np.array([0.9, 0.8]), np.array([2, 77])

        def __len__(self):
            return 2

    boxes = Boxes()
    xyxy, conf, names = VehicleDetector._extract_boxes(fake, SimpleNamespace(boxes=boxes))
    assert names == ["car"] and xyxy.shape == (1, 4) and conf.tolist() == [pytest.approx(0.9)]
    assert VehicleDetector._extract_boxes(fake, SimpleNamespace(boxes=None))[2] == []


def test_load_features_reads_existing_scenes_and_names_the_fix_when_none(tmp_path, monkeypatch):
    from traffic_conflict.risk import dataset

    monkeypatch.setattr(dataset, "FEATURE_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="build_dataset"):
        dataset.load_features(["absent"])
    dataset.save_scene("s1", pd.DataFrame({"ttc_capped": [1.0]}))
    assert len(dataset.load_features(["s1", "absent"])) == 1


def test_analysis_list_leaves_missing_report_values_unknown(tmp_path, monkeypatch):
    from traffic_conflict.server import api_server

    run = tmp_path / "outputs" / "job_x"
    run.mkdir(parents=True)
    (run / "report.json").write_text('{"job_id": "job_x"}', encoding="utf-8")
    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    monkeypatch.setattr(api_server, "JOBS", {})
    row = api_server._list_recent_jobs()[0]
    assert row["overall_rating"] is None and row["accident_probability"] is None
