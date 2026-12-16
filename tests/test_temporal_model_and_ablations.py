# Copyright (C) 2026 Traffic Conflict Analysis Contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for M1 TemporalRiskModel, ExperimentTracker, dashcam evaluation, training wiring, ablations & notebooks."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.compute.experiment_tracker import ExperimentTracker
from traffic_conflict.evaluation.dashcam_eval import evaluate_dashcam_events
from traffic_conflict.risk.features import EXTENDED_FEATURES
from traffic_conflict.risk.temporal_model import (
    TEMPORAL_RISK_FORMAT,
    TemporalRiskModel,
    build_temporal_sequences,
    load_temporal_risk_model,
    predict_temporal_proba,
    save_temporal_risk_model,
    score_temporal_df,
    train_temporal_risk_model,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synthetic_seq_df(scene_id: str, n: int = 40, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ttc = np.linspace(5.0, 0.5, n)
    closing = np.linspace(0.5, 14.0, n)
    dist = np.linspace(35.0, 3.0, n)
    return pd.DataFrame({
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
        "heading_diff": rng.uniform(0.0, 45.0, n),
        "lateral_closing": rng.uniform(0.0, 1.0, n),
        "lat": rng.uniform(-1.0, 1.0, n),
        "abs_lat": rng.uniform(0.0, 1.0, n),
        "max_decel": rng.uniform(0.0, 4.0, n),
        "accel_min": -rng.uniform(0.0, 4.0, n),
        "speed_a": np.full(n, 15.0),
        "speed_b": np.full(n, 5.0),
        "speed_max": np.full(n, 15.0),
        "density": np.full(n, 3.0),
        "in_zone": np.ones(n, dtype=int),
        "drac": np.maximum(0.0, closing**2 / np.maximum(2.0 * dist, 1.0)),
        "psd": np.full(n, 1.5),
        "vru_involved": np.zeros(n, dtype=int),
        "dttc_dt": np.full(n, -0.5),
        "closing_trend": np.full(n, 0.2),
        "lane_change": np.zeros(n, dtype=float),
        "label": (ttc < 1.8).astype(int),
        "label_ssm": (ttc < 1.5).astype(int),
    })


def test_temporal_model_sequence_causality_and_weights_only_roundtrip(tmp_path: Path) -> None:
    df = _synthetic_seq_df("s1", n=24, seed=1)
    windows, labels = build_temporal_sequences(df, EXTENDED_FEATURES, seq_len=8, label_col="label")
    assert windows.shape == (24, 8, len(EXTENDED_FEATURES))
    assert labels is not None and labels.shape == (24,)

    # Causal check: modifying future row 20 must NOT affect window at row 5
    df_mod = df.copy()
    df_mod.loc[20, "closing_speed"] = 999.0
    windows_mod, _ = build_temporal_sequences(df_mod, EXTENDED_FEATURES, seq_len=8, label_col="label")
    assert np.allclose(windows[5], windows_mod[5])

    # 2-row isolated smoke input (no scene_id/pair_id) does not mix rows
    smoke_df = df.iloc[[23, 0]][EXTENDED_FEATURES].copy()
    w_smoke, _ = build_temporal_sequences(smoke_df, EXTENDED_FEATURES, seq_len=8, label_col=None)
    assert w_smoke.shape == (2, 8, len(EXTENDED_FEATURES))
    assert np.allclose(w_smoke[0, 0], w_smoke[0, 7])
    assert not np.allclose(w_smoke[0, 0], w_smoke[1, 0])

    # Save & load strictly with weights_only=True
    model = TemporalRiskModel(len(EXTENDED_FEATURES), hidden_dim=32, num_layers=2, seq_len=8)
    iso_knots = {"X_thresholds": [0.0, 0.5, 1.0], "y_thresholds": [0.02, 0.45, 0.95], "y_min": 0.0, "y_max": 1.0}
    pt_path = tmp_path / "temporal_risk.pt"
    save_temporal_risk_model(pt_path, model, EXTENDED_FEATURES, iso=iso_knots, write_metadata=True)

    raw_ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    assert raw_ckpt["model_format"] == TEMPORAL_RISK_FORMAT
    assert raw_ckpt["iso"]["X_thresholds"] == [0.0, 0.5, 1.0]

    loaded_model, meta = load_temporal_risk_model(pt_path, device="cpu")
    assert meta["model_format"] == TEMPORAL_RISK_FORMAT
    p1 = score_temporal_df(model, df, feature_cols=EXTENDED_FEATURES, iso=iso_knots, seq_len=8)
    p2 = score_temporal_df(loaded_model, df, feature_cols=EXTENDED_FEATURES, iso=meta["iso"], seq_len=8)
    assert np.allclose(p1, p2, atol=1e-6)


def test_temporal_risk_resumed_checkpoint_parity(tmp_path: Path) -> None:
    tr = pd.concat([_synthetic_seq_df("s1", n=48, seed=1), _synthetic_seq_df("s2", n=48, seed=2)], ignore_index=True)
    va = _synthetic_seq_df("s3", n=32, seed=3)

    cont = train_temporal_risk_model(
        tr, va, artifact_dir=tmp_path / "cont", epochs=4, seq_len=6, checkpoint_every=2, resume=False, seed=17
    )
    _ = train_temporal_risk_model(
        tr, va, artifact_dir=tmp_path / "res", epochs=4, stop_after_epoch=2, seq_len=6, checkpoint_every=2, resume=False, seed=17
    )
    resumed = train_temporal_risk_model(
        tr, va, artifact_dir=tmp_path / "res", epochs=4, seq_len=6, checkpoint_every=2, resume=True, seed=17
    )
    p_cont = predict_temporal_proba(cont["model_path"], va, seq_len=6)
    p_res = predict_temporal_proba(resumed["model_path"], va, seq_len=6)
    assert np.allclose(p_cont, p_res, atol=1e-6)


def test_experiment_tracker_jsonl_and_sqlite_v3(tmp_path: Path) -> None:
    db_path = tmp_path / "exp.sqlite"
    art_dir = tmp_path / "art"
    tracker = ExperimentTracker(artifact_dir=art_dir, db_path=db_path)

    rec = tracker.log_run(
        model_type="temporal_gru",
        metrics={
            "pr_auc": 0.72,
            "roc_auc": 0.96,
            "f1": 0.65,
            "ece": 0.01,
            "brier_score": 0.02,
            "event_recall": 0.85,
            "median_lead_s": float("nan"),
        },
        dataset_manifest_sha256="abc123",
        config={"seq_len": 10, "epochs": 12},
        usage_scope="non_commercial_research",
        artifact_path=art_dir / "models" / "temporal_risk.pt",
    )
    assert rec["metrics"]["median_lead_s"] is None
    assert (art_dir / "logs" / "experiments.jsonl").is_file()

    runs = tracker.list_runs(model_type="temporal_gru")
    assert len(runs) == 1
    assert runs[0]["usage_scope"] == "non_commercial_research"
    assert runs[0]["metrics"]["pr_auc"] == pytest.approx(0.72)


def test_dashcam_event_eval_protocol_and_cli(tmp_path: Path) -> None:
    # Clip 1: positive onset at 10.0s..12.0s.
    # Pre-onset false alarms at t=1.0s and t=2.0s (within 3s refractory -> 1 FA episode!)
    # Early detection at t=8.5s (inside [8.0, 12.0] lead window -> caught, lead=1.5s)
    # Clip 2: normal clip 20s long with 2 separate alerts at t=2.0s and t=7.0s (>3s apart -> 2 FA episodes)
    events = pd.DataFrame([
        {
            "clip_id": "clip_pos", "dataset": "dota", "split": "test", "fps": 10.0,
            "num_frames": 140, "anomaly_start_frame": 100, "anomaly_end_frame": 120,
            "anomaly_start_s": 10.0, "ego_involved": True, "scenario_type": "cut_in", "sha256": "a",
        },
        {
            "clip_id": "clip_norm", "dataset": "dota", "split": "test", "fps": 10.0,
            "num_frames": 200, "anomaly_start_frame": -1, "anomaly_end_frame": -1,
            "anomaly_start_s": -1.0, "ego_involved": False, "scenario_type": "normal", "sha256": "b",
        },
    ])

    rows = []
    for i in range(140):
        t_s = i * 0.1
        score = 5.0
        if i in (10, 20):  # t=1.0s, 2.0s -> pre-onset < 5.0s, 1 refractory FA
            score = 80.0
        elif 85 <= i <= 120:  # t=8.5s..12.0s -> detected 1.5s early
            score = 85.0
        rows.append({"clip_id": "clip_pos", "t_s": t_s, "risk_score": score})

    for j in range(200):
        t_s = j * 0.1
        score = 80.0 if j in (20, 70) else 5.0  # t=2.0s and t=7.0s -> 2 refractory FAs
        rows.append({"clip_id": "clip_norm", "t_s": t_s, "risk_score": score})

    preds = pd.DataFrame(rows)
    res = evaluate_dashcam_events(events, preds, threshold=50.0)
    assert res["event_recall"] == pytest.approx(1.0)
    assert res["median_lead_s"] == pytest.approx(1.5)
    assert res["caught_1s_early"] == pytest.approx(1.0)
    assert res["false_alarm_episodes"] == 3  # 1 pre-onset + 2 normal
    # Normal+preonset duration = 5.0s + 20.0s = 25.0s -> 3 / (25/60) = 7.2 FA/min
    assert res["false_alarms_per_min"] == pytest.approx(7.2, abs=0.05)
    assert res["pr_auc"] > 0.9
    assert res["roc_auc"] > 0.9

    # Exercise scripts/evaluate.py --dashcam-events --dashcam-only
    from scripts import evaluate

    ev_p = tmp_path / "dashcam_events.parquet"
    pr_p = tmp_path / "dashcam_preds.parquet"
    events.to_parquet(ev_p, index=False)
    preds.to_parquet(pr_p, index=False)
    out_dir = tmp_path / "eval_out"
    evaluate.main([
        "--dashcam-events", str(ev_p),
        "--dashcam-preds", str(pr_p),
        "--dashcam-threshold", "50.0",
        "--dashcam-only",
        "--out-dir", str(out_dir),
    ])
    assert (out_dir / "dashcam_eval.json").is_file()
    assert (out_dir / "dashcam_eval.csv").is_file()


def test_train_detector_corpus_manifest_and_train_risk_temporal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import train_detector, train_risk

    data_yaml = tmp_path / "bdd" / "data.yaml"
    data_yaml.parent.mkdir(parents=True)
    data_yaml.write_text("path: .\ntrain: images/train\nval: images/val\nnames: {0: person}\n", encoding="utf-8")

    manifest_path = tmp_path / "corpus_manifest.json"
    manifest_path.write_text(
        json.dumps({
            "usage_scope": "non_commercial_research",
            "commercial_use_allowed": False,
            "detector_data_yamls": {"bdd100k": str(data_yaml)},
            "trajectory_feature_dirs": [],
            "splits": {"train": [], "val": [], "test": []},
        }),
        encoding="utf-8",
    )

    weights_pt = tmp_path / "local_det.pt"
    weights_pt.write_bytes(b"stub")

    class _FakeYOLO:
        def __init__(self, mp: str) -> None:
            self.names = {0: "person"}

        def train(self, **kwargs):
            sd = Path(kwargs["project"]) / kwargs["name"]
            (sd / "weights").mkdir(parents=True, exist_ok=True)
            (sd / "weights" / "best.pt").write_bytes(b"best")
            return SimpleNamespace(save_dir=sd)

        def val(self, **_kwargs):
            return SimpleNamespace(box=SimpleNamespace(map50=0.61, map=0.42, mp=0.7, mr=0.6))

    det_art = tmp_path / "det_art"
    with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=_FakeYOLO)}), \
         patch("traffic_conflict.models.trust.record_created", lambda _p: None), \
         patch.dict("os.environ", {"ARTIFACT_DIR": str(det_art)}):
        rc = train_detector.main([
            "--corpus-manifest", str(manifest_path),
            "--arch", str(weights_pt),
            "--epochs", "1",
            "--offline",
        ])
    assert rc == 0
    det_meta = json.loads((det_art / "models" / "traffic_sota.json").read_text(encoding="utf-8"))
    assert det_meta["usage_scope"] == "non_commercial_research"
    assert det_meta["dataset_manifest_sha256"] == _sha256(manifest_path)

    # Train temporal_gru via scripts/train_risk.py
    fdir = tmp_path / "features"
    fdir.mkdir()
    _synthetic_seq_df("near_miss_s1", n=48, seed=1).to_parquet(fdir / "near_miss_s1.parquet", index=False)
    _synthetic_seq_df("near_miss_s2", n=32, seed=2).to_parquet(fdir / "near_miss_s2.parquet", index=False)
    _synthetic_seq_df("near_miss_s3", n=32, seed=3).to_parquet(fdir / "near_miss_s3.parquet", index=False)

    monkeypatch.setattr(
        train_risk,
        "default_path",
        lambda key, fb=None: fdir if key == "features" else (tmp_path / "models_risk" if key == "models_risk" else ROOT / str(fb)),
    )
    monkeypatch.setattr(
        train_risk,
        "scenes_for",
        lambda sp: ["near_miss_s1"] if sp == "train" else (["near_miss_s2"] if sp == "val" else ["near_miss_s3"]),
    )
    monkeypatch.setattr(train_risk, "extra_train_scenes", list)
    monkeypatch.setattr(train_risk, "_extra_scenes_for", lambda _k: [])

    out_pt = tmp_path / "models_risk" / "temporal_risk.pt"
    train_risk.main([
        "--model-type", "temporal_gru",
        "--corpus-manifest", str(manifest_path),
        "--epochs", "2",
        "--seq-len", "6",
        "--out", str(out_pt),
        "--no-include-extra",
    ])
    assert out_pt.is_file()
    risk_meta = json.loads(out_pt.with_suffix(".json").read_text(encoding="utf-8"))
    assert risk_meta["model_format"] == "temporal_gru"
    assert risk_meta["usage_scope"] == "non_commercial_research"


def test_run_ablations_isolated_reports_and_notebooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import run_ablations

    canon_cm = ROOT / "evaluation" / "results" / "comprehensive_metrics.json"
    before_cm = _sha256(canon_cm) if canon_cm.exists() else None

    fdir = tmp_path / "features"
    fdir.mkdir()
    _synthetic_seq_df("near_miss_s1", n=48, seed=1).to_parquet(fdir / "near_miss_s1.parquet", index=False)
    _synthetic_seq_df("near_miss_s2", n=32, seed=2).to_parquet(fdir / "near_miss_s2.parquet", index=False)
    _synthetic_seq_df("near_miss_s3", n=32, seed=3).to_parquet(fdir / "near_miss_s3.parquet", index=False)

    monkeypatch.setattr(
        run_ablations,
        "scenes_for",
        lambda sp: ["near_miss_s1"] if sp == "train" else (["near_miss_s2"] if sp == "val" else ["near_miss_s3"]),
    )
    monkeypatch.setattr(run_ablations, "_load_gt_any", lambda _sc: pd.DataFrame())
    monkeypatch.setattr(run_ablations, "default_path", lambda k, fb=None: (tmp_path / "models_risk") if k == "models_risk" else (ROOT / str(fb)))
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path / "abl_art"))

    out_dir = tmp_path / "abl_out"
    rc = run_ablations.main([
        "--feature-dir", str(fdir),
        "--out-dir", str(out_dir),
        "--no-include-extra",
        "--fast",
        "--seq-len", "5",
    ])
    assert rc == 0
    assert (out_dir / "ablation_report.csv").is_file()
    assert (out_dir / "ablation_report.json").is_file()
    assert (out_dir / "ablation_report.md").is_file()

    rep = json.loads((out_dir / "ablation_report.json").read_text(encoding="utf-8"))
    variants = {r["variant"] for r in rep["rows"]}
    assert "Baseline: Rule-based" in variants
    assert "Scale: SUMO-only" in variants
    assert "Arch: TabularRiskMLP" in variants
    assert "Arch: TemporalRiskModel (GRU)" in variants
    assert "Feature: all 18 (reference)" in variants
    assert "Feature: base 11 only" in variants

    if before_cm is not None:
        assert _sha256(canon_cm) == before_cm

    # Validate all M1 notebooks parse and every code cell compiles
    for nb_name in (
        "colab_gpu_runner.ipynb",
        "colab_corpus_and_detector.ipynb",
        "colab_risk_and_ablation.ipynb",
    ):
        nb_path = ROOT / "notebooks" / nb_name
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb.get("nbformat", 0) >= 4
        code_cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
        assert code_cells
        for code in code_cells:
            compile(code, nb_name, "exec")


def test_dashcam_eval_handles_nan_metadata_without_crashing() -> None:
    events = pd.DataFrame([
        {
            "clip_id": "nan_normal",
            "dataset": "dota",
            "split": "test",
            "fps": float("nan"),
            "num_frames": float("nan"),
            "anomaly_start_frame": float("nan"),
            "anomaly_end_frame": float("nan"),
            "anomaly_start_s": float("nan"),
            "ego_involved": False,
            "scenario_type": "normal",
            "sha256": "x",
        },
        {
            "clip_id": "pos_clip",
            "dataset": "dota",
            "split": "test",
            "fps": 10.0,
            "num_frames": 80,
            "anomaly_start_frame": 40,
            "anomaly_end_frame": float("nan"),
            "anomaly_start_s": 4.0,
            "ego_involved": True,
            "scenario_type": "cut_in",
            "sha256": "y",
        },
    ])
    preds = pd.DataFrame([
        {"clip_id": "nan_normal", "frame": 0, "risk_score": 10.0},
        {"clip_id": "nan_normal", "frame": 10, "risk_score": 12.0},
        {"clip_id": "pos_clip", "t_s": 1.0, "risk_score": 5.0},
        {"clip_id": "pos_clip", "t_s": 3.5, "risk_score": 75.0},
        {"clip_id": "pos_clip", "t_s": 5.0, "risk_score": 85.0},
    ])
    res = evaluate_dashcam_events(events, preds, threshold=50.0)
    assert res["clips_total"] == 2
    assert res["positive_clips"] == 1
    assert res["normal_clips"] == 1
    assert res["caught_clips"] == 1
    assert res["event_recall"] == pytest.approx(1.0)


def test_train_risk_resume_cli_flag_forwards_to_temporal_trainer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import train_risk

    fdir = tmp_path / "features"
    fdir.mkdir()
    _synthetic_seq_df("near_miss_s1", n=36, seed=1).to_parquet(fdir / "near_miss_s1.parquet", index=False)
    _synthetic_seq_df("near_miss_s2", n=24, seed=2).to_parquet(fdir / "near_miss_s2.parquet", index=False)
    _synthetic_seq_df("near_miss_s3", n=24, seed=3).to_parquet(fdir / "near_miss_s3.parquet", index=False)

    monkeypatch.setattr(
        train_risk,
        "default_path",
        lambda key, fb=None: fdir if key == "features" else (tmp_path / "models_risk" if key == "models_risk" else ROOT / str(fb)),
    )
    monkeypatch.setattr(
        train_risk,
        "scenes_for",
        lambda sp: ["near_miss_s1"] if sp == "train" else (["near_miss_s2"] if sp == "val" else ["near_miss_s3"]),
    )
    monkeypatch.setattr(train_risk, "extra_train_scenes", list)
    monkeypatch.setattr(train_risk, "_extra_scenes_for", lambda _k: [])

    seen_resume: list[bool] = []
    orig_train = train_risk.train_temporal_risk_model

    def _spy_train(*args, **kwargs):
        seen_resume.append(bool(kwargs.get("resume")))
        return orig_train(*args, **kwargs)

    monkeypatch.setattr(train_risk, "train_temporal_risk_model", _spy_train)

    art_dir = tmp_path / "art"
    monkeypatch.setenv("ARTIFACT_DIR", str(art_dir))
    out_pt = tmp_path / "models_risk" / "temporal_risk.pt"

    train_risk.main([
        "--model-type", "temporal_gru",
        "--epochs", "1",
        "--seq-len", "4",
        "--out", str(out_pt),
        "--no-include-extra",
    ])
    train_risk.main([
        "--model-type", "temporal_gru",
        "--epochs", "2",
        "--seq-len", "4",
        "--out", str(out_pt),
        "--no-include-extra",
        "--resume",
    ])
    assert seen_resume == [False, True]
