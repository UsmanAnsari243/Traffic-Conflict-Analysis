"""Tests for R2 open-benchmark ingestion, adapters, location-disjoint splits, PyTorch train round-trip, and DEAD-4/DEAD-6."""
from __future__ import annotations

import importlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.metrics.ttc import (
    COMFORTABLE_DECEL_MPS2,
    EMERGENCY_DECEL_MPS2,
    psd_2d,
    psd_2d_array,
    psd_emergency_2d,
)
from traffic_conflict.risk.evt import enrich_safety_indicators
from traffic_conflict.risk.features import ensure_feature_columns
from traffic_conflict.risk.manifest import (
    REAL_TRAJECTORY_PREFIXES,
    build_dataset_manifest,
    classify_scene_provenance,
    hash_evaluation_tables,
    validate_scene_splits,
    verify_auxiliary_results,
)
from traffic_conflict.risk.real_datasets import (
    fetch_ngsim_trajectories,
    fetch_zenodo_traffic_sample,
)
from traffic_conflict.risk.scorer import MLScorer
from traffic_conflict.trajectory.benchmark_adapter import (
    adapt_ngsim,
    adapt_songdo,
)
from traffic_conflict.utils.io import TRAJ_COLUMNS, validate_trajectories


def _make_ngsim_rows(location: str, t0_ms: int = 1_700_000_000_000, n_frames: int = 35) -> list[dict]:
    rows = []
    for f in range(n_frames):
        # Track 0 (tests _free_reserved_id -> 1) and Track 1 (-> 2) closing along local_y (feet)
        rows.append({
            "vehicle_id": "0",
            "frame_id": str(f),
            "global_time": str(t0_ms + f * 100),
            "local_x": "10.0",
            "local_y": f"{50.0 + f * 3.0:.3f}",  # 30 ft/s = 9.144 m/s
            "v_class": "2",
            "location": location,
        })
        rows.append({
            "vehicle_id": "1",
            "frame_id": str(f),
            "global_time": str(t0_ms + f * 100),
            "local_x": "10.0",
            "local_y": f"{20.0 + f * 4.5:.3f}",  # 45 ft/s = 13.716 m/s (closing)
            "v_class": "1",
            "location": location,
        })
        rows.append({
            "vehicle_id": "2",
            "frame_id": str(f),
            "global_time": str(t0_ms + f * 100),
            "local_x": "22.0",
            "local_y": f"{80.0 + f * 2.5:.3f}",
            "v_class": "3",
            "location": location,
        })
    return rows


def test_adapt_ngsim_units_classes_and_reserved_id():
    raw = pd.DataFrame(_make_ngsim_rows("us-101", n_frames=30))
    traj = adapt_ngsim(raw, scene_id="ngsim_us-101_seg0")
    assert list(traj.columns) == TRAJ_COLUMNS
    validate_trajectories(traj)
    assert 0 not in set(traj["track_id"])
    assert sorted(traj["track_id"].unique()) == [1, 2, 3]
    cls_map = traj.groupby("track_id")["cls"].first().to_dict()
    assert cls_map == {1: "car", 2: "motorcycle", 3: "truck"}
    # 30 ft/s * 0.3048 m/ft = 9.144 m/s
    t1_speed = float(traj.loc[traj["track_id"] == 1, "speed"].median())
    assert abs(t1_speed - 9.144) < 0.15


def test_adapt_songdo_local_time_large_coords_and_classes():
    rows = []
    # 29.97 Hz Songdo-like samples over 3 seconds (~90 frames)
    for idx in range(90):
        t_s = idx / 29.97
        hh = 8
        mm = 10 + int(t_s // 60)
        ss = t_s % 60.0
        time_str = f"{hh:02d}:{mm:02d}:{ss:06.3f}"
        for vid, vcls, vx, base_x, base_y in (
            (0, 0, 12.0, 165_000.0, 430_000.0),
            (5, 1, 8.5, 165_020.0, 430_000.0),
            (6, 2, 9.0, 165_005.0, 430_003.5),
            (7, 3, 14.0, 164_990.0, 430_000.0),
        ):
            rows.append({
                "Vehicle_ID": vid,
                "Local_Time": time_str,
                "Local_X": base_x + vx * t_s,
                "Local_Y": base_y,
                "Vehicle_Class": vcls,
            })
    raw = pd.DataFrame(rows)
    traj = adapt_songdo(raw, scene_id="songdo_2022-10-04_G_AM1")
    assert list(traj.columns) == TRAJ_COLUMNS
    validate_trajectories(traj)
    assert 0 not in set(traj["track_id"])
    assert sorted(traj["track_id"].unique()) == [1, 6, 7, 8]
    cls_map = traj.groupby("track_id")["cls"].first().to_dict()
    assert cls_map == {1: "car", 6: "bus", 7: "truck", 8: "motorcycle"}
    assert abs(float(traj.loc[traj["track_id"] == 1, "speed"].median()) - 12.0) < 0.25


def test_manifest_real_prefixes_license_and_ignores_videos(tmp_path, monkeypatch):
    from traffic_conflict.risk import manifest as mf

    for prefix in ("ngsim_", "songdo_", "zenodo_"):
        assert prefix in REAL_TRAJECTORY_PREFIXES
        assert classify_scene_provenance(f"{prefix}sample_01") == "real_world_trajectory"

    root = tmp_path / "root"
    (root / "data/raw/videos").mkdir(parents=True)
    (root / "data/raw/videos/private.mp4").write_bytes(b"video")
    monkeypatch.setattr(mf, "ROOT", root)

    fdir = tmp_path / "features"
    fdir.mkdir()
    pd.DataFrame({
        "scene_id": ["ngsim_us-101_seg0"],
        "pair_id": ["1_2"],
        "frame": [0],
        "label": [0],
        "label_ssm": [0],
    }).to_parquet(fdir / "ngsim_us-101_seg0.parquet")

    out = tmp_path / "manifest.json"
    built = build_dataset_manifest(
        train_scenes=["ngsim_us-101_seg0"],
        val_scenes=[],
        test_scenes=[],
        feature_dir=fdir,
        out_path=out,
        persist=True,
    )
    assert built["license"] == "AGPL-3.0"
    assert built["real_world_videos"] == []
    assert built["is_synthetic_only_training"] is False


def test_fetch_ngsim_trajectories_mocked_with_dead4_qa(tmp_path):
    def fake_get(url: str) -> bytes:
        if "us-101" in url:
            return json.dumps(_make_ngsim_rows("us-101", n_frames=35)).encode("utf-8")
        if "i-80" in url:
            return json.dumps(_make_ngsim_rows("i-80", n_frames=35)).encode("utf-8")
        return b"[]"

    out_dir = tmp_path / "ngsim"
    prov = fetch_ngsim_trajectories(
        out_dir,
        locations=("us-101", "i-80", "lankershim"),
        max_rows_per_location=500,
        http_get=fake_get,
    )
    assert (out_dir / "provenance.json").is_file()
    assert prov["license"] == "Public Domain (US DOT / FHWA)"
    assert prov["trajectory_quality_audit"]["status"] == "evaluated"
    assert prov["trajectory_quality_audit"]["accepted_scene_count"] == 2
    assert prov["trajectory_quality_audit"]["rejected_scene_count"] == 1
    assert set(prov["scenes"]) == {"ngsim_us-101_seg0", "ngsim_i-80_seg0"}
    for sc in prov["scenes"]:
        assert (out_dir / "trajectories" / f"{sc}.parquet").is_file()
        assert (out_dir / f"{sc}.parquet").is_file()
        assert prov["trajectory_quality_audit"]["per_scene"][sc]["valid"] is True
        assert prov["trajectory_quality_audit"]["per_scene"][sc]["status"] == "evaluated"


def test_fetch_zenodo_traffic_sample_mocked_zip_and_qa(tmp_path):
    # Build two small valid Songdo CSVs inside an in-memory ZIP archive
    def _songdo_csv_bytes() -> bytes:
        rows = []
        for idx in range(60):
            t_s = idx / 29.97
            ts = f"08:00:{t_s:06.3f}"
            rows.append({"Vehicle_ID": 1, "Local_Time": ts, "Local_X": 100.0 + 10.0 * t_s, "Local_Y": 0.0, "Vehicle_Class": 0})
            rows.append({"Vehicle_ID": 2, "Local_Time": ts, "Local_X": 85.0 + 14.0 * t_s, "Local_Y": 0.0, "Vehicle_Class": 3})
        return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("2022-10-04_G_AM1.csv", _songdo_csv_bytes())
    zip_bytes = buf.getvalue()

    record_payload = {
        "doi": "10.5281/zenodo.13828383",
        "metadata": {
            "title": "Songdo Traffic: High Accuracy Georeferenced Vehicle Trajectories",
            "license": {"id": "cc-by-4.0"},
        },
        "files": [
            {"key": "sample_videos.zip", "size": 999999999, "links": {"self": "https://zenodo.org/bad"}},
            {"key": "2022-10-04_G.zip", "size": len(zip_bytes), "checksum": "md5:abc", "links": {"self": "https://zenodo.org/g.zip"}},
        ],
    }

    def fake_get(url: str) -> bytes:
        assert "13828383" in url
        return json.dumps(record_payload).encode("utf-8")

    def fake_download(url: str, dest: Path) -> Path:
        assert url == "https://zenodo.org/g.zip"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(zip_bytes)
        return dest

    out_dir = tmp_path / "zenodo"
    prov = fetch_zenodo_traffic_sample(
        out_dir,
        max_files=2,
        http_get=fake_get,
        download_file=fake_download,
    )
    assert prov["license"] == "cc-by-4.0"
    assert prov["selected_archives"] == ["2022-10-04_G.zip"]
    assert prov["scenes"] == ["songdo_2022-10-04_G_AM1"]
    assert prov["location_map"] == {"songdo_2022-10-04_G_AM1": "G"}
    assert prov["trajectory_quality_audit"]["status"] == "evaluated"
    assert (out_dir / "songdo_2022-10-04_G_AM1.parquet").is_file()


def test_location_disjoint_splits_zero_leakage():
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_risk

    scenes = [
        "ngsim_us-101_seg0", "ngsim_us-101_seg1",
        "ngsim_i-80_seg0", "ngsim_i-80_seg1",
        "ngsim_lankershim_seg0",
        "ngsim_peachtree_seg0",
        "songdo_2022-10-04_G_AM1", "songdo_2022-10-04_G_PM1",
        "songdo_2022-10-04_O_AM1",
        "songdo_2022-10-04_C_AM1",
        "songdo_2022-10-04_H_AM1",
    ]
    tr, va, te = train_risk.assign_location_disjoint_splits(scenes)
    assert tr and va and te
    validate_scene_splits(tr, va, te)

    tr_locs = {train_risk.location_of_scene(s) for s in tr}
    va_locs = {train_risk.location_of_scene(s) for s in va}
    te_locs = {train_risk.location_of_scene(s) for s in te}
    assert not (tr_locs & va_locs)
    assert not (tr_locs & te_locs)
    assert not (va_locs & te_locs)
    # Segments of the same highway/intersection stay together in a single split
    assert ("ngsim_us-101_seg0" in tr) == ("ngsim_us-101_seg1" in tr)
    assert ("songdo_2022-10-04_G_AM1" in tr) == ("songdo_2022-10-04_G_PM1" in tr)


def test_train_risk_pytorch_mlp_round_trip_and_archiving(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_risk

    def _synth_feat(scene_id: str, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        n = 48
        ttc = np.linspace(0.5, 6.0, n)
        closing = np.linspace(12.0, 0.2, n)
        dist = np.linspace(3.0, 32.0, n)
        df = pd.DataFrame({
            "scene_id": scene_id,
            "pair_id": ["1_2"] * n,
            "track_id_a": [1] * n,
            "track_id_b": [2] * n,
            "frame": np.arange(n),
            "t": np.arange(n) * 0.1,
            "ttc": ttc,
            "ttc_2d": ttc,
            "ttc_capped": np.minimum(ttc, 10.0),
            "ttc_obb": ttc,
            "ttc_obb_capped": np.minimum(ttc, 10.0),
            "distance": dist,
            "rel_speed": closing,
            "closing_speed": closing,
            "heading_diff": rng.uniform(0.0, 40.0, n),
            "lateral_closing": rng.uniform(0.0, 1.0, n),
            "lat": rng.uniform(-1.0, 1.0, n),
            "abs_lat": rng.uniform(0.0, 1.0, n),
            "max_decel": rng.uniform(0.0, 4.0, n),
            "accel_min": -rng.uniform(0.0, 4.0, n),
            "speed_max": np.full(n, 14.0),
            "density": np.full(n, 3.0),
            "in_zone": np.ones(n, dtype=int),
            "drac": np.maximum(0.0, closing**2 / np.maximum(2.0 * dist, 1.0)),
            "psd": np.full(n, 1.5),
            "vru_involved": np.zeros(n, dtype=int),
            "dttc_dt": np.full(n, -0.4),
            "closing_trend": np.full(n, 0.1),
            "label": (ttc < 1.8).astype(int),
            "label_ssm": (ttc < 1.5).astype(int),
        })
        return df

    fdir = tmp_path / "features"
    fdir.mkdir()
    _synth_feat("near_miss_s1", 1).to_parquet(fdir / "near_miss_s1.parquet", index=False)
    _synth_feat("near_miss_s2", 2).to_parquet(fdir / "near_miss_s2.parquet", index=False)
    _synth_feat("near_miss_s3", 3).to_parquet(fdir / "near_miss_s3.parquet", index=False)

    monkeypatch.setattr(train_risk, "default_path", lambda k, fb=None: fdir if k == "features" else (tmp_path / "models_risk" if k == "models_risk" else ROOT / str(fb)))
    monkeypatch.setattr(train_risk, "scenes_for", lambda sp: ["near_miss_s1"] if sp == "train" else (["near_miss_s2"] if sp == "val" else ["near_miss_s3"]))
    monkeypatch.setattr(train_risk, "extra_train_scenes", list)
    monkeypatch.setattr(train_risk, "_extra_scenes_for", lambda k: [])

    out_pt = tmp_path / "models_risk" / "mlp_gpu.pt"
    out_pt.parent.mkdir(parents=True)
    # Seed pre-existing file to verify archive_previous_model runs cleanly
    out_pt.write_bytes(b"old-pt-bytes")
    out_pt.with_suffix(".json").write_text(json.dumps({"is_synthetic_only": True}), encoding="utf-8")

    train_risk.main([
        "--backend", "pytorch_mlp",
        "--out", str(out_pt),
        "--no-include-extra",
    ])

    assert out_pt.is_file()
    assert (out_pt.parent / "legacy_synthetic_2026_mlp_gpu.pt").is_file()
    meta = json.loads(out_pt.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["license"] == "AGPL-3.0"
    assert meta["backend"] == "pytorch_mlp"

    loaded = MLScorer.load(out_pt, expected_sha256=meta["artifact_sha256"])
    scores_out = loaded.score(_synth_feat("near_miss_s3", 3))
    assert len(scores_out) == 48
    assert np.all((scores_out >= 0.0) & (scores_out <= 100.0))


def test_dead6_psd_2d_array_parity_across_ttc_evt_features():
    df = pd.DataFrame({
        "distance": [8.0, 15.0, 30.0, 3.0],
        "closing_speed": [10.0, 5.0, 0.2, 12.0],
        "collision_radius": [2.5, 2.5, 2.5, 2.5],
        "vx_a": [10.0, 5.0, 0.2, 12.0],
        "vy_a": [0.0, 0.0, 0.0, 0.0],
        "vx_b": [0.0, 0.0, 0.0, 0.0],
        "vy_b": [0.0, 0.0, 0.0, 0.0],
    })
    ref_comf = psd_2d_array(
        df["distance"].to_numpy(),
        df["closing_speed"].to_numpy(),
        radius=df["collision_radius"].to_numpy(),
        decel_mps2=COMFORTABLE_DECEL_MPS2,
    )
    ref_emerg = psd_2d_array(
        df["distance"].to_numpy(),
        df["closing_speed"].to_numpy(),
        radius=df["collision_radius"].to_numpy(),
        decel_mps2=EMERGENCY_DECEL_MPS2,
    )
    assert np.allclose(ref_comf, psd_2d(df["distance"], df["closing_speed"], radius=df["collision_radius"]))
    assert np.allclose(ref_emerg, psd_emergency_2d(df["distance"], df["closing_speed"], radius=df["collision_radius"]))

    evt_df = enrich_safety_indicators(df)
    feat_df = ensure_feature_columns(df, ["psd"], copy=True)
    assert np.allclose(evt_df["psd"].to_numpy(), ref_comf)
    assert np.allclose(evt_df["psd_emergency"].to_numpy(), ref_emerg)
    assert np.allclose(feat_df["psd"].to_numpy(), ref_comf)


def test_make_figures_zero_import_side_effects_and_aux_hash_sync(tmp_path):
    cm_path = ROOT / "evaluation/results/comprehensive_metrics.json"
    before = cm_path.read_bytes() if cm_path.is_file() else None

    from scripts import make_figures

    importlib.reload(make_figures)
    assert callable(make_figures.main)
    if before is not None:
        assert cm_path.read_bytes() == before

    # Verify _sync_auxiliary_hashes updates comprehensive_metrics.json cleanly
    (tmp_path / "shap_global.csv").write_text("feature,mean_abs_shap\nttc_capped,0.5\n", encoding="utf-8")
    (tmp_path / "model_comparison.csv").write_text("model,pr_auc\ngbm,0.9\n", encoding="utf-8")
    comp = {"evaluation_run": {"results_sha256": {}, "auxiliary_results_sha256": {}}}
    (tmp_path / "comprehensive_metrics.json").write_text(json.dumps(comp), encoding="utf-8")

    make_figures._sync_auxiliary_hashes(tmp_path)
    synced = json.loads((tmp_path / "comprehensive_metrics.json").read_text(encoding="utf-8"))
    assert synced["evaluation_run"]["auxiliary_results_sha256"] == hash_evaluation_tables(tmp_path)
    assert verify_auxiliary_results(tmp_path, synced) == "verified_matched"


def test_prepare_real_data_cli_invokes_fetchers(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import prepare_real_data

    calls = []
    monkeypatch.setattr(
        prepare_real_data,
        "fetch_ngsim_trajectories",
        lambda out_dir, **kw: calls.append(("ngsim", Path(out_dir))) or {
            "trajectory_quality_audit": {
                "accepted_scene_count": 1,
                "rejected_scene_count": 0,
                "total_trajectory_rows": 10,
                "total_feature_rows": 5,
            }
        },
    )
    monkeypatch.setattr(
        prepare_real_data,
        "fetch_zenodo_traffic_sample",
        lambda out_dir, **kw: calls.append(("zenodo", Path(out_dir))) or {
            "trajectory_quality_audit": {
                "accepted_scene_count": 1,
                "rejected_scene_count": 0,
                "total_trajectory_rows": 12,
                "total_feature_rows": 6,
            }
        },
    )

    prepare_real_data.main(["--ngsim", "--zenodo", "--out-dir", str(tmp_path)])
    assert calls == [("ngsim", tmp_path / "ngsim"), ("zenodo", tmp_path / "zenodo")]
