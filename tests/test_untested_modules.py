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


def test_scene_features_are_labelled_by_the_stated_rules():
    """One car closing at 5 m/s on a stopped one 28 m ahead, sampled at 10 Hz."""
    from traffic_conflict.risk import dataset

    rows = []
    for i in range(45):
        for track, x, v in ((1, 0.5 * i, 5.0), (2, 28.0, 0.0)):
            rows.append({"scene_id": "s", "source": "test", "frame": i, "t": round(0.1 * i, 1), "track_id": track,
                         "cls": "car", "x": x, "y": 0.0, "vx": v, "vy": 0.0, "speed": v, "accel": 0.0,
                         "heading": 0.0, "u": 0.0, "v": 0.0})
    gt = pd.DataFrame([{"scene_id": "s", "pair_id": "1_2", "t_crit": 3.0}])
    f = dataset.build_scene_features(pd.DataFrame(rows), gt=gt).sort_values("frame").reset_index(drop=True)

    assert f.pair_id.unique().tolist() == ["1_2"] and len(f) == 45
    # SUMO label: 0 < t_crit - t <= 2.0 s, that is t = 1.0 ... 2.9
    assert f.index[f.label_ssm == 1].tolist() == list(range(10, 30))
    # TTC label: TTC below 1.5 s within the next 2.0 s (20 samples), looking only forward
    first_low = int(f.index[f.ttc < 1.5][0])
    assert int(f.index[f.label == 1][0]) == first_low - 20
    assert f.ttc_capped.dtype == "float32"


def test_loading_old_and_new_scene_files_together_leaves_no_blanks(tmp_path, monkeypatch):
    """P6-4: one rebuilt scene beside older ones used to leave the older rows' newer features empty."""
    from traffic_conflict.risk import dataset
    from traffic_conflict.risk.features import EXTENDED_FEATURES

    monkeypatch.setattr(dataset, "FEATURE_DIR", tmp_path)
    dataset.save_scene("new", pd.DataFrame({c: [1.0] for c in EXTENDED_FEATURES}))
    dataset.save_scene("old", pd.DataFrame({"ttc": [3.0], "speed_a": [1.0], "speed_b": [2.0], "lat": [-1.0]}))
    loaded = dataset.load_features(["new", "old"])
    assert loaded[EXTENDED_FEATURES].isna().sum().sum() == 0
    old = loaded.iloc[1]
    assert (old.ttc_capped, old.abs_lat, old.speed_max) == (3.0, 1.0, 2.0)
