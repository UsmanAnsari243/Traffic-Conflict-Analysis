# Copyright (C) 2026 Traffic Conflict Analysis Contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for M1 multi-source corpus adapters, checksum QA, leakage-free splits, and schema v3."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.risk.annotations import audit_trajectory_quality
from traffic_conflict.risk.manifest import (
    REAL_TRAJECTORY_PREFIXES,
    classify_scene_provenance,
)
from traffic_conflict.risk.real_datasets import (
    _clean_real_world_kinematics,
    _qa_and_persist_scene,
)
from traffic_conflict.storage import db
from traffic_conflict.trajectory.corpus_adapters import (
    BDD100K_CLASS_MAP,
    CANONICAL_CLASSES,
    DASHCAM_EVENT_COLUMNS,
    adapt_av2_scenario,
    adapt_bdd100k_detection,
    adapt_ccd_events,
    adapt_dad_events,
    adapt_dota_events,
    adapt_levelxdata_file,
    adapt_nuscenes_trajectories,
    adapt_waymo_motion,
    assign_corpus_disjoint_splits,
    assign_dashcam_disjoint_splits,
    build_corpus_manifest,
    ingest_dataset,
    load_corpus_profiles,
    location_of_corpus_scene,
    verify_file_checksums,
)
from traffic_conflict.utils.io import TRAJ_COLUMNS, validate_trajectories


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_corpus_profiles_and_acquisition_docs() -> None:
    cfg = load_corpus_profiles()
    assert set(cfg["profiles"]) >= {"tier_200gb", "tier_1tb", "commercial_clean"}
    assert cfg["profiles"]["tier_200gb"]["usage_scope"] == "non_commercial_research"
    assert cfg["profiles"]["commercial_clean"]["commercial_use_allowed"] is True
    assert cfg["canonical_classes"] == CANONICAL_CLASSES

    doc = (ROOT / "docs" / "DATASET_ACQUISITION.md").read_text(encoding="utf-8")
    for required in (
        "BDD100K",
        "Waymo Open",
        "nuScenes",
        "Argoverse 2",
        "DoTA",
        "DAD",
        "CCD",
        "LevelXData",
        "INTERACTION",
        "NGSIM",
        "Songdo",
        "KITTI",
        "COCO-2017",
        "/content/drive/MyDrive/traffic_conflict_ai",
        "sha256sum",
    ):
        assert required in doc


def test_bdd100k_adapter_maps_canonical_classes_and_preserves_splits(tmp_path: Path) -> None:
    assert BDD100K_CLASS_MAP["pedestrian"] == 0
    assert BDD100K_CLASS_MAP["rider"] == 0
    assert BDD100K_CLASS_MAP["bike"] == 1
    assert BDD100K_CLASS_MAP["motor"] == 3
    assert BDD100K_CLASS_MAP["traffic light"] is None
    assert BDD100K_CLASS_MAP["traffic sign"] is None
    assert BDD100K_CLASS_MAP["train"] is None

    src = tmp_path / "bdd100k_raw"
    (src / "labels" / "det_20").mkdir(parents=True)
    (src / "images" / "100k" / "train").mkdir(parents=True)
    (src / "images" / "100k" / "val").mkdir(parents=True)

    # Create tiny valid PNG images via cv2
    import cv2

    img = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.imwrite(str(src / "images" / "100k" / "train" / "vidA-001.jpg"), img)
    cv2.imwrite(str(src / "images" / "100k" / "val" / "vidB-001.jpg"), img)

    train_ann = [
        {
            "name": "vidA-001.jpg",
            "videoName": "vidA",
            "frameIndex": 1,
            "labels": [
                {"id": 10, "category": "rider", "box2d": {"x1": 10, "y1": 20, "x2": 50, "y2": 100}},
                {"id": 11, "category": "bike", "box2d": {"x1": 60, "y1": 80, "x2": 120, "y2": 150}},
                {"id": 12, "category": "motor", "box2d": {"x1": 200, "y1": 100, "x2": 280, "y2": 200}},
                {"id": 13, "category": "traffic light", "box2d": {"x1": 300, "y1": 20, "x2": 320, "y2": 60}},
                {"id": 14, "category": "train", "box2d": {"x1": 10, "y1": 10, "x2": 300, "y2": 200}},
            ],
        }
    ]
    val_ann = [
        {
            "name": "vidB-001.jpg",
            "videoName": "vidB",
            "frameIndex": 1,
            "labels": [
                {"id": 21, "category": "car", "box2d": {"x1": 100, "y1": 120, "x2": 260, "y2": 240}},
                {"id": 22, "category": "traffic sign", "box2d": {"x1": 5, "y1": 5, "x2": 30, "y2": 30}},
            ],
        }
    ]
    (src / "labels" / "det_20" / "det_train.json").write_text(json.dumps(train_ann), encoding="utf-8")
    (src / "labels" / "det_20" / "det_val.json").write_text(json.dumps(val_ann), encoding="utf-8")

    out = tmp_path / "bdd_out"
    res = adapt_bdd100k_detection(src, out)
    assert res["counts"]["train"] == 1
    assert res["counts"]["val"] == 1
    assert res["kept_boxes"] == 4
    assert res["dropped_boxes"] == 3
    assert Path(res["data_yaml"]).is_file()
    assert Path(res["mot_parquet"]).is_file()

    train_txt = (out / "labels" / "train" / "vidA-001.txt").read_text(encoding="utf-8").splitlines()
    cls_ids = [int(line.split()[0]) for line in train_txt]
    assert cls_ids == [0, 1, 3]


def test_trajectory_adapters_emit_valid_10hz_schema(tmp_path: Path) -> None:
    t_steps = np.arange(15)
    # 1. Argoverse 2 scenario
    av2_df = pd.DataFrame({
        "scenario_id": ["log1"] * 30,
        "city": ["pittsburgh"] * 30,
        "track_id": ["uuid_a"] * 15 + ["uuid_b"] * 15,
        "timestep": np.concatenate([t_steps, t_steps]),
        "position_x": np.concatenate([t_steps * 1.2, 40.0 - t_steps * 1.0]),
        "position_y": np.concatenate([np.zeros(15), np.full(15, 1.5)]),
        "object_type": ["vehicle"] * 15 + ["pedestrian"] * 15,
    })
    av2_traj, av2_sid = adapt_av2_scenario(av2_df)
    assert av2_sid == "av2_pittsburgh_log1"
    assert list(av2_traj.columns) == TRAJ_COLUMNS
    validate_trajectories(av2_traj)
    assert set(av2_traj["cls"]) == {"car", "person"}

    # 2. Waymo Motion
    waymo_df = pd.DataFrame({
        "run_segment": ["seg42"] * 24,
        "object_id": ["obj1"] * 12 + ["obj2"] * 12,
        "timestamp_micros": np.concatenate([np.arange(12) * 100_000, np.arange(12) * 100_000]),
        "center_x": np.concatenate([np.arange(12) * 1.5, 30.0 - np.arange(12) * 0.8]),
        "center_y": np.zeros(24),
        "object_type": ["car"] * 12 + ["cyclist"] * 12,
    })
    w_traj, w_sid = adapt_waymo_motion(waymo_df)
    assert w_sid == "waymo_seg42"
    validate_trajectories(w_traj)
    assert set(w_traj["cls"]) == {"car", "bicycle"}

    # 3. nuScenes
    nus_df = pd.DataFrame({
        "location": ["boston-seaport"] * 12,
        "scene_token": ["sc001"] * 12,
        "instance_token": ["instA"] * 6 + ["instB"] * 6,
        "timestamp": np.concatenate([np.arange(6) * 500_000, np.arange(6) * 500_000]),
        "translation_x": np.concatenate([np.arange(6) * 4.0, 40.0 - np.arange(6) * 3.0]),
        "translation_y": np.zeros(12),
        "category_name": ["vehicle.car"] * 6 + ["human.pedestrian.adult"] * 6,
    })
    n_traj, n_sid = adapt_nuscenes_trajectories(nus_df)
    assert n_sid.startswith("nuscenes_bostonseaport_")
    validate_trajectories(n_traj)

    # 4. LevelXData (inD)
    ind_csv = tmp_path / "01_tracks.csv"
    meta_csv = tmp_path / "01_recordingMeta.csv"
    meta_csv.write_text("locationId,frameRate\n3,25.0\n", encoding="utf-8")
    pd.DataFrame({
        "trackId": [1] * 25 + [2] * 25,
        "frame": np.concatenate([np.arange(25), np.arange(25)]),
        "xCenter": np.concatenate([np.arange(25) * 0.5, 25.0 - np.arange(25) * 0.4]),
        "yCenter": np.zeros(50),
        "xVelocity": np.concatenate([np.full(25, 12.5), np.full(25, -10.0)]),
        "yVelocity": np.zeros(50),
        "class": ["car"] * 25 + ["bicycle"] * 25,
    }).to_csv(ind_csv, index=False)
    l_traj, l_sid, l_loc = adapt_levelxdata_file(ind_csv, dataset_name="ind")
    assert l_loc == "loc3"
    assert "ind_loc3_" in l_sid
    validate_trajectories(l_traj)


def test_dashcam_event_adapters_dota_dad_ccd(tmp_path: Path) -> None:
    dota_dir = tmp_path / "dota"
    dota_dir.mkdir()
    (dota_dir / "clips.json").write_text(
        json.dumps([
            {"clip_id": "nyc_001", "fps": 10.0, "num_frames": 80, "anomaly_start": 40, "anomaly_end": 75, "ego_involve": True, "accident_name": "cut_in"},
            {"clip_id": "la_002", "fps": 10.0, "num_frames": 80, "anomaly_start": 35, "anomaly_end": 70, "ego_involve": False, "accident_name": "crossing"},
            {"clip_id": "sf_003", "fps": 10.0, "num_frames": 80, "anomaly_start": -1, "anomaly_end": -1, "ego_involve": False, "accident_name": "normal"},
        ]),
        encoding="utf-8",
    )
    dota_df = adapt_dota_events(dota_dir)
    assert list(dota_df.columns) == DASHCAM_EVENT_COLUMNS
    assert len(dota_df) == 3

    dad_dir = tmp_path / "dad"
    dad_dir.mkdir()
    pd.DataFrame([
        {"clip_id": "c01_a", "fps": 20.0, "num_frames": 100, "anomaly_start_frame": 60, "ego_involved": False},
        {"clip_id": "c02_a", "fps": 20.0, "num_frames": 100, "anomaly_start_frame": -1, "ego_involved": False},
    ]).to_csv(dad_dir / "dad.csv", index=False)
    dad_df = adapt_dad_events(dad_dir)
    assert list(dad_df.columns) == DASHCAM_EVENT_COLUMNS
    assert len(dad_df) == 2

    ccd_dir = tmp_path / "ccd"
    ccd_dir.mkdir()
    bins = ",".join(["0"] * 30 + ["1"] * 20)
    (ccd_dir / "Crash-1500.txt").write_text(
        f"0001,[{bins}],30,yt1,day,sunny,Yes\n0002,[{','.join(['0']*50)}],-1,yt2,day,sunny,No\n",
        encoding="utf-8",
    )
    ccd_df = adapt_ccd_events(ccd_dir)
    assert list(ccd_df.columns) == DASHCAM_EVENT_COLUMNS
    assert len(ccd_df) == 2
    assert ccd_df.loc[ccd_df["clip_id"] == "ccd_0001", "anomaly_start_s"].iloc[0] == pytest.approx(3.0)


def test_leakage_free_corpus_splits_and_checksums(tmp_path: Path) -> None:
    scenes = [
        "ngsim_us-101_seg0",
        "ngsim_us-101_seg1",
        "ngsim_i-80_seg0",
        "songdo_2024-01-01_A01",
        "songdo_2024-01-02_A01",
        "av2_pittsburgh_log1_0",
        "av2_pittsburgh_log1_1",
        "av2_miami_log9_0",
        "waymo_seg11_a",
        "waymo_seg11_b",
    ]
    tr, va, te = assign_corpus_disjoint_splits(scenes)
    assert len(tr) + len(va) + len(te) == len(scenes)
    tr_locs = {location_of_corpus_scene(s) for s in tr}
    va_locs = {location_of_corpus_scene(s) for s in va}
    te_locs = {location_of_corpus_scene(s) for s in te}
    assert not (tr_locs & va_locs)
    assert not (tr_locs & te_locs)
    assert not (va_locs & te_locs)

    # Explicit split violating location disjointness must fail
    with pytest.raises(ValueError, match="leakage"):
        assign_corpus_disjoint_splits(
            ["ngsim_us-101_seg0", "ngsim_us-101_seg1"],
            explicit_splits={"ngsim_us-101_seg0": "train", "ngsim_us-101_seg1": "val"},
        )

    # Checksum verification
    f = tmp_path / "sample.csv"
    f.write_text("a,b\n1,2\n", encoding="utf-8")
    ok_res = verify_file_checksums(tmp_path, {"sample.csv": _sha256(f)})
    assert ok_res["ok"] is True
    bad_res = verify_file_checksums(tmp_path, {"sample.csv": "0" * 64})
    assert bad_res["ok"] is False


def test_ingest_corpus_cli_and_qa_rejection_preserves_canonical_manifest(tmp_path: Path) -> None:
    from scripts import ingest_corpus

    canon_manifest = ROOT / "data" / "manifests" / "dataset_manifest.json"
    before_canon = _sha256(canon_manifest) if canon_manifest.exists() else None

    raw_root = tmp_path / "raw"
    av2_raw = raw_root / "av2"
    av2_raw.mkdir(parents=True)

    # Valid AV2 scenario + corrupt high-speed (>70 m/s) scenario rejected by QA
    t_steps = np.arange(15)
    pd.DataFrame({
        "scenario_id": ["logA"] * 30,
        "city": ["austin"] * 30,
        "track_id": ["a"] * 15 + ["b"] * 15,
        "timestep": np.concatenate([t_steps, t_steps]),
        "position_x": np.concatenate([t_steps * 1.0, 20.0 - t_steps * 1.0]),
        "position_y": np.zeros(30),
        "object_type": ["car"] * 30,
    }).to_parquet(av2_raw / "valid_logA.parquet", index=False)

    pd.DataFrame({
        "scenario_id": ["badB"] * 30,
        "city": ["austin"] * 30,
        "track_id": ["a"] * 15 + ["b"] * 15,
        "timestep": np.concatenate([t_steps, t_steps]),
        "position_x": np.concatenate([t_steps * 25.0, np.zeros(15)]),  # 250 m/s -> invalid
        "position_y": np.zeros(30),
        "object_type": ["car"] * 30,
    }).to_parquet(av2_raw / "corrupt_badB.parquet", index=False)

    dota_raw = raw_root / "dota"
    dota_raw.mkdir(parents=True)
    (dota_raw / "dota.json").write_text(
        json.dumps([
            {"clip_id": "c_01", "fps": 10.0, "num_frames": 60, "anomaly_start": 30, "anomaly_end": 55, "ego_involve": True},
            {"clip_id": "n_01", "fps": 10.0, "num_frames": 60, "anomaly_start": -1, "anomaly_end": -1, "ego_involve": False},
        ]),
        encoding="utf-8",
    )

    corpus_out = tmp_path / "corpus"
    rc = ingest_corpus.main([
        "--dataset", "av2",
        "--source-dir", str(av2_raw),
        "--out-dir", str(corpus_out),
        "--verify-checksums",
    ])
    assert rc == 0
    rc2 = ingest_corpus.main([
        "--dataset", "dota",
        "--source-dir", str(dota_raw),
        "--out-dir", str(corpus_out),
    ])
    assert rc2 == 0

    av2_prov = json.loads((corpus_out / "av2" / "provenance.json").read_text(encoding="utf-8"))
    assert av2_prov["usage_scope"] == "non_commercial_research"
    assert av2_prov["commercial_use_allowed"] is False
    assert av2_prov["trajectory_quality_audit"]["accepted_scene_count"] == 1
    assert av2_prov["trajectory_quality_audit"]["rejected_scene_count"] == 1

    manifest = build_corpus_manifest(corpus_out, persist=True)
    assert manifest["usage_scope"] == "non_commercial_research"
    assert Path(manifest["dashcam_events_parquet"]).is_file()
    if before_canon is not None:
        assert _sha256(canon_manifest) == before_canon


def test_sqlite_schema_v3_migration_adds_experiment_runs(tmp_path: Path) -> None:
    dbp = tmp_path / "v2.sqlite"
    with closing(sqlite3.connect(dbp)) as con, con:
        con.executescript(db.SCHEMA_SQL)
        for stmt in db.MIGRATIONS[2]:
            con.execute(stmt)
        con.execute("INSERT INTO schema_migrations (version, applied_at) VALUES (2, 'earlier')")
        con.execute("INSERT INTO jobs (job_id, status, created_at, updated_at) VALUES ('j2', 'completed', 't', 't')")

    db.ensure_initialized(dbp)
    assert db.SCHEMA_VERSION == 3
    with closing(sqlite3.connect(dbp)) as con:
        assert con.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == 3
        assert con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1
        cols = {row[1] for row in con.execute("PRAGMA table_info(experiment_runs)").fetchall()}
        assert {
            "run_id",
            "created_at",
            "model_type",
            "dataset_manifest_sha256",
            "config_hash",
            "gpu_profile",
            "usage_scope",
            "metrics_json",
            "artifact_path",
        } <= cols
    assert (tmp_path / "v2.sqlite.v2.bak").is_file()

    # Also exercise ingest_dataset direct commercial_clean tagging on ngsim_full
    ng_src = tmp_path / "ng_src"
    ng_src.mkdir()
    pd.DataFrame({
        "vehicle_id": [1] * 12 + [2] * 12,
        "global_time": np.concatenate([np.arange(12) * 100, np.arange(12) * 100]),
        "local_x": np.concatenate([np.arange(12) * 3.0, 60.0 - np.arange(12) * 3.0]),
        "local_y": np.zeros(24),
        "v_class": [2] * 24,
        "location": ["us-101"] * 24,
    }).to_csv(ng_src / "us101.csv", index=False)
    ng_prov = ingest_dataset("ngsim_full", source_dir=ng_src, out_dir=tmp_path / "ng_out")
    assert ng_prov["usage_scope"] == "agpl_commercial_clean"
    assert ng_prov["commercial_use_allowed"] is True


def test_dashcam_disjoint_splits_non_empty_and_preserves_explicit(tmp_path: Path) -> None:
    # 1. Multi-clip DoTA, DAD, and CCD without explicit splits produce non-empty train/val/test
    dota_dir = tmp_path / "dota_multi"
    dota_dir.mkdir()
    (dota_dir / "clips.json").write_text(
        json.dumps([
            {"clip_id": f"clip_{i:02d}", "fps": 10.0, "num_frames": 60, "anomaly_start": 20, "anomaly_end": 50}
            for i in range(6)
        ]),
        encoding="utf-8",
    )
    dota_df = adapt_dota_events(dota_dir)
    assert set(dota_df["split"]) == {"train", "val", "test"}

    dad_dir = tmp_path / "dad_multi"
    dad_dir.mkdir()
    pd.DataFrame([
        {"clip_id": f"vid_{i:02d}", "fps": 20.0, "num_frames": 100, "anomaly_start_frame": 50}
        for i in range(6)
    ]).to_csv(dad_dir / "dad.csv", index=False)
    dad_df = adapt_dad_events(dad_dir)
    assert set(dad_df["split"]) == {"train", "val", "test"}

    ccd_dir = tmp_path / "ccd_multi"
    ccd_dir.mkdir()
    bins = ",".join(["0"] * 25 + ["1"] * 25)
    (ccd_dir / "Crash-1500.txt").write_text(
        "\n".join(f"{i:04d},[{bins}],25,yt{i},day,sunny,Yes" for i in range(6)) + "\n",
        encoding="utf-8",
    )
    ccd_df = adapt_ccd_events(ccd_dir)
    assert set(ccd_df["split"]) == {"train", "val", "test"}

    # 2. Explicit splits are preserved without false prefix collisions
    explicit_df = pd.DataFrame([
        {"clip_id": "dota_clip_01", "dataset": "dota", "split": "train"},
        {"clip_id": "dota_clip_02", "dataset": "dota", "split": "val"},
        {"clip_id": "dota_clip_03", "dataset": "dota", "split": "test"},
    ])
    assigned = assign_dashcam_disjoint_splits(explicit_df)
    assert dict(zip(assigned["clip_id"], assigned["split"], strict=True)) == {
        "dota_clip_01": "train",
        "dota_clip_02": "val",
        "dota_clip_03": "test",
    }

    # 3. Segments of the same video never split across train/val/test
    seg_df = pd.DataFrame([
        {"clip_id": "dota_vidA_seg0", "dataset": "dota", "split": ""},
        {"clip_id": "dota_vidA_seg1", "dataset": "dota", "split": ""},
        {"clip_id": "dota_vidB_seg0", "dataset": "dota", "split": ""},
        {"clip_id": "dota_vidC_seg0", "dataset": "dota", "split": ""},
    ])
    seg_assigned = assign_dashcam_disjoint_splits(seg_df)
    s0 = seg_assigned.loc[seg_assigned["clip_id"] == "dota_vidA_seg0", "split"].iloc[0]
    s1 = seg_assigned.loc[seg_assigned["clip_id"] == "dota_vidA_seg1", "split"].iloc[0]
    assert s0 == s1


def test_real_trajectory_prefixes_include_av2_waymo_nuscenes() -> None:
    for prefix in ("av2_", "waymo_", "nuscenes_"):
        assert prefix in REAL_TRAJECTORY_PREFIXES
        assert classify_scene_provenance(f"{prefix}sample_01") == "real_world_trajectory"


def test_trajectory_qa_rejects_non_finite_values_cleanly(tmp_path: Path) -> None:
    base_rows = [
        {
            "scene_id": "av2_austin_log1", "source": "benchmark", "frame": f, "t": f * 0.1,
            "track_id": tid, "cls": "car", "x": float(f) * 1.0, "y": float(tid) * 3.5,
            "vx": 10.0, "vy": 0.0, "speed": 10.0, "accel": 0.0, "heading": 0.0, "u": 0.0, "v": 0.0,
        }
        for tid in (1, 2)
        for f in range(8)
    ]

    # 1. audit_trajectory_quality catches NaN/Inf across kinematic columns, including all-NaN columns
    for col, bad_val in (
        ("x", np.nan),
        ("y", np.inf),
        ("vx", -np.inf),
        ("vy", np.nan),
        ("t", np.nan),
        ("speed", np.nan),
        ("accel", np.inf),
    ):
        bad_df = pd.DataFrame(base_rows).copy()
        bad_df.loc[0, col] = bad_val
        rep = audit_trajectory_quality(bad_df)
        assert rep["valid"] is False
        assert any(iss.startswith("non_finite_rows:") for iss in rep["issues"]), f"Missing non_finite_rows for {col}"

    all_nan_df = pd.DataFrame(base_rows).copy()
    all_nan_df["speed"] = np.nan
    all_nan_df["accel"] = np.nan
    all_nan_df["t"] = np.nan
    rep_all = audit_trajectory_quality(all_nan_df)
    assert rep_all["valid"] is False
    assert f"non_finite_rows:{len(all_nan_df)}" in rep_all["issues"]

    # 2. _clean_real_world_kinematics and _qa_and_persist_scene drop NaN/Inf tracks without savgol_filter crash
    corrupt_traj = pd.DataFrame(base_rows).copy()
    corrupt_traj.loc[corrupt_traj["track_id"] == 1, "x"] = np.nan
    corrupt_traj.loc[corrupt_traj["track_id"] == 2, "accel"] = np.inf
    cleaned = _clean_real_world_kinematics(corrupt_traj)
    assert cleaned.empty

    outcome, _ = _qa_and_persist_scene(
        corrupt_traj,
        scene_id="av2_austin_corrupt",
        out_dir=tmp_path / "qa_out",
        min_tracks_per_scene=2,
        build_features=True,
    )
    assert outcome["accepted"] is False
    assert outcome["reason"] == "empty_adapted_trajectory"

    # Partially corrupt scene (1 of 2 tracks corrupt) fails min_tracks_per_scene cleanly
    partial_corrupt = pd.DataFrame(base_rows).copy()
    partial_corrupt.loc[0, "y"] = np.inf
    outcome_part, _ = _qa_and_persist_scene(
        partial_corrupt,
        scene_id="av2_austin_partial",
        out_dir=tmp_path / "qa_out",
        min_tracks_per_scene=2,
        build_features=True,
    )
    assert outcome_part["accepted"] is False
    assert outcome_part["reason"] == "insufficient_tracks:1<2"
