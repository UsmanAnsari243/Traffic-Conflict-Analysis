"""Black-box CLI parsing, zero-import-side-effect, and isolated smoke tests for all 12 scripts."""
from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.models import registry
from traffic_conflict.risk.features import EXTENDED_FEATURES
from traffic_conflict.risk.gpu_trainer import TabularRiskMLP, save_pt_risk_model
from traffic_conflict.risk.manifest import (
    hash_evaluation_tables,
    verify_auxiliary_results,
)

SCRIPT_MODULES: list[tuple[str, list[str], bool]] = [
    ("scripts.download_weights", ["--all", "--sota"], True),
    ("scripts.train_detector", ["--dataset", "--custom-yaml", "--arch", "--prepare-only", "--allow-download", "--offline", "--export-onnx"], True),
    ("scripts.export_detector", ["--weights", "--all", "--format", "--half", "--dynamic", "--sha256"], True),
    ("scripts.prepare_real_data", ["--ngsim", "--zenodo", "--out-dir", "--max-rows", "--max-files", "--no-features"], True),
    ("scripts.train_risk", ["--backend", "pytorch_mlp", "--ngsim-dir", "--zenodo-dir", "--real-benchmark", "--archive-previous", "--holdout-topology"], True),
    ("scripts.evaluate", ["--include-extra", "--base-only", "--out-dir", "--feature-dir", "--pt-model", "--baseline-model", "--real-dir"], True),
    ("scripts.compare_models", ["--include-extra", "--fresh", "--out-dir", "--pt-model", "--baseline-model"], True),
    ("scripts.make_figures", ["--eval-dir", "--fig-dir", "--model", "--feature-dir"], True),
    ("scripts.export_dashboard_data", ["--eval-dir", "--out"], True),
    ("scripts.colab_train_and_serve", ["--check", "--retrain", "--backend", "pytorch_mlp", "--deploy-pt", "--ngsim-dir", "--zenodo-dir", "--train-gpu-risk"], True),
    ("scripts.run_video", ["--video", "--calib", "--model", "--mode", "--weights", "--speed-limit"], True),
    ("scripts.audit_artifacts", ["--json", "--summary"], False),
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _protected_snapshot() -> dict[str, bytes | set[str]]:
    watched_files = [
        ROOT / "evaluation" / "results" / "comprehensive_metrics.json",
        ROOT / "frontend" / "data" / "dashboard.json",
        ROOT / "data" / "manifests" / "dataset_manifest.json",
    ]
    snap: dict[str, bytes | set[str]] = {
        str(p): p.read_bytes() for p in watched_files if p.is_file()
    }
    fig_dir = ROOT / "report" / "figures"
    snap["figures"] = {p.name for p in fig_dir.iterdir() if p.is_file()} if fig_dir.is_dir() else set()
    return snap


def _synthetic_feature_df(scene_id: str, n: int = 36, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ttc = np.linspace(0.5, 5.5, n)
    closing = np.linspace(12.0, 0.4, n)
    dist = np.linspace(3.5, 32.0, n)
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
        "heading_diff": rng.uniform(0.0, 40.0, n),
        "lateral_closing": rng.uniform(0.0, 1.0, n),
        "lat": rng.uniform(-1.0, 1.0, n),
        "abs_lat": rng.uniform(0.0, 1.0, n),
        "max_decel": rng.uniform(0.0, 4.0, n),
        "accel_min": -rng.uniform(0.0, 4.0, n),
        "speed_a": np.full(n, 14.0),
        "speed_b": np.full(n, 5.0),
        "speed_max": np.full(n, 14.0),
        "density": np.full(n, 3.0),
        "in_zone": np.ones(n, dtype=int),
        "drac": np.maximum(0.0, closing**2 / np.maximum(2.0 * dist, 1.0)),
        "psd": np.full(n, 1.5),
        "vru_involved": np.zeros(n, dtype=int),
        "dttc_dt": np.full(n, -0.4),
        "closing_trend": np.full(n, 0.2),
        "lane_change": np.zeros(n, dtype=float),
        "label": (ttc < 1.8).astype(int),
        "label_ssm": (ttc < 1.5).astype(int),
    })


def _make_pt_risk_model(path: Path) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    model = TabularRiskMLP(len(EXTENDED_FEATURES))
    with torch.no_grad():
        w = torch.zeros(len(EXTENDED_FEATURES))
        w[EXTENDED_FEATURES.index("closing_speed")] = 1.2
        w[EXTENDED_FEATURES.index("ttc_capped")] = -1.2
        model.net[0].weight[0].copy_(w)
        model.net[-1].weight.fill_(1.0)
    return save_pt_risk_model(path, model, list(EXTENDED_FEATURES), write_metadata=True)


def test_all_12_scripts_import_with_zero_side_effects() -> None:
    before = _protected_snapshot()
    for mod_name, _flags, _accepts_argv in SCRIPT_MODULES:
        mod = importlib.import_module(mod_name)
        importlib.reload(mod)
        assert callable(mod.main)
    assert _protected_snapshot() == before


@pytest.mark.parametrize(("mod_name", "expected_flags", "accepts_argv"), SCRIPT_MODULES)
def test_script_help_exits_zero_and_lists_expected_flags(
    mod_name: str,
    expected_flags: list[str],
    accepts_argv: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = importlib.import_module(mod_name)
    with pytest.raises(SystemExit) as exc:
        if accepts_argv:
            mod.main(["--help"])
        else:
            monkeypatch.setattr(sys, "argv", [mod_name.split(".")[-1] + ".py", "--help"])
            mod.main()
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for flag in expected_flags:
        assert flag in help_text


def test_audit_artifacts_subprocess_and_temp_dir_json_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    proc = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "audit_artifacts.py"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--json" in proc.stdout and "--summary" in proc.stdout

    from scripts import audit_artifacts

    (tmp_path / "models" / "risk").mkdir(parents=True)
    (tmp_path / "models" / "risk" / "gbm.joblib").write_bytes(b"12345")
    (tmp_path / "outputs" / "clip1").mkdir(parents=True)
    (tmp_path / "outputs" / "clip1" / "report.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(audit_artifacts, "ROOT", tmp_path)
    monkeypatch.setattr(
        audit_artifacts,
        "git_paths",
        lambda *args: {"models/risk/gbm.joblib"} if "ls-files" in args and "--ignored" not in args else set(),
    )

    monkeypatch.setattr(sys, "argv", ["audit_artifacts.py", "--json"])
    assert audit_artifacts.main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["read_only"] is True
    assert payload["summary"]["total"]["files"] == 2
    assert payload["summary"]["total"]["size_bytes"] == 7
    states = {row["path"]: row["git_state"] for row in payload["artifacts"]}
    assert states == {
        "models/risk/gbm.joblib": "tracked",
        "outputs/clip1/report.json": "untracked",
    }

    monkeypatch.setattr(sys, "argv", ["audit_artifacts.py", "--summary"])
    assert audit_artifacts.main() == 0
    summary_out = capsys.readouterr().out
    assert "Total: 2 files, 7 bytes" in summary_out


def test_download_weights_offline_and_cached_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import download_weights

    dest_dir = tmp_path / "detector"
    monkeypatch.setattr(download_weights, "DEST_DIR", dest_dir)

    class _FailYOLO:
        def __init__(self, *_a, **_kw) -> None:
            raise AssertionError("YOLO download should not be called")

    with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=_FailYOLO), "ultralytics.utils": SimpleNamespace(SETTINGS={"weights_dir": str(tmp_path)})}):
        monkeypatch.setenv("YOLO_OFFLINE", "1")
        assert download_weights.main([]) == 1
        assert "YOLO_OFFLINE" in capsys.readouterr().err

        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / "yolo26n.pt").write_bytes(b"cached")
        (dest_dir / "yolo26s.pt").write_bytes(b"cached")
        assert download_weights.main(["--all"]) == 0
        assert "already present:" in capsys.readouterr().out


def test_train_detector_prepare_only_custom_and_offline_guard(tmp_path: Path) -> None:
    from scripts import train_detector

    custom_yaml = tmp_path / "data.yaml"
    custom_yaml.write_text("path: .\ntrain: images\nval: images\nnames: {0: person}\n", encoding="utf-8")
    assert train_detector.main([
        "--dataset", "custom",
        "--custom-yaml", str(custom_yaml),
        "--prepare-only",
        "--offline",
    ]) == 0

    with pytest.raises(FileNotFoundError, match="Offline mode enabled"):
        train_detector.prepare_traffic_dataset(
            "kitti",
            train_detector.load_detector_dataset_cfg(),
            out_root=tmp_path / "missing_kitti",
            offline=True,
        )


def test_export_detector_missing_and_mocked_onnx_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import export_detector

    monkeypatch.setattr(export_detector, "ROOT", tmp_path)
    assert export_detector.main(["--all"]) == 1

    pt_path = tmp_path / "models" / "detector" / "toy.pt"
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    pt_path.write_bytes(b"toy-pt")
    digest = _sha256(pt_path)

    exported_calls: list[dict] = []

    class _FakeYOLO:
        def __init__(self, model_path: str) -> None:
            self.model_path = model_path

        def export(self, **kwargs):
            exported_calls.append(kwargs)
            out_onnx = pt_path.with_suffix(".onnx")
            out_onnx.write_bytes(b"onnx")
            return str(out_onnx)

    with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=_FakeYOLO)}):
        rc = export_detector.main([
            "--weights", str(pt_path),
            "--format", "onnx",
            "--imgsz", "640",
            "--dynamic",
            "--device", "cpu",
            "--sha256", digest,
        ])
    assert rc == 0
    assert exported_calls == [{"format": "onnx", "imgsz": 640, "half": False, "dynamic": True, "device": "cpu", "simplify": False}]
    assert pt_path.with_suffix(".onnx").is_file()


def test_prepare_real_data_cli_modes_with_mocked_fetchers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import prepare_real_data

    calls: list[tuple[str, Path, bool]] = []
    fake_qa = {
        "trajectory_quality_audit": {
            "accepted_scene_count": 2,
            "rejected_scene_count": 0,
            "total_trajectory_rows": 40,
            "total_feature_rows": 20,
        }
    }

    monkeypatch.setattr(
        prepare_real_data,
        "fetch_ngsim_trajectories",
        lambda out_dir, **kw: calls.append(("ngsim", Path(out_dir), bool(kw.get("build_features")))) or fake_qa,
    )
    monkeypatch.setattr(
        prepare_real_data,
        "fetch_zenodo_traffic_sample",
        lambda out_dir, **kw: calls.append(("zenodo", Path(out_dir), bool(kw.get("build_features")))) or fake_qa,
    )

    prepare_real_data.main(["--out-dir", str(tmp_path), "--no-features"])
    assert calls == [
        ("ngsim", tmp_path / "ngsim", False),
        ("zenodo", tmp_path / "zenodo", False),
    ]

    calls.clear()
    prepare_real_data.main(["--ngsim", "--out-dir", str(tmp_path / "only_ng")])
    assert calls == [("ngsim", tmp_path / "only_ng" / "ngsim", True)]


def test_train_risk_cli_validation_and_isolated_pt_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import train_risk

    with pytest.raises(SystemExit, match="requires a .pt output path"):
        train_risk.main(["--backend", "pytorch_mlp", "--out", str(tmp_path / "bad.joblib")])

    with pytest.raises(SystemExit, match="holdout-topology"):
        train_risk.main(["--holdout-topology", "highway_cutin"])

    fdir = tmp_path / "features"
    fdir.mkdir()
    _synthetic_feature_df("near_miss_s1", n=48, seed=1).to_parquet(fdir / "near_miss_s1.parquet", index=False)
    _synthetic_feature_df("near_miss_s2", n=32, seed=2).to_parquet(fdir / "near_miss_s2.parquet", index=False)
    _synthetic_feature_df("near_miss_s3", n=32, seed=3).to_parquet(fdir / "near_miss_s3.parquet", index=False)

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

    out_pt = tmp_path / "models_risk" / "mlp_gpu.pt"
    train_risk.main(["--backend", "pytorch_mlp", "--out", str(out_pt), "--no-include-extra"])
    assert out_pt.is_file()
    assert out_pt.with_suffix(".manifest.json").is_file()
    meta = json.loads(out_pt.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["backend"] == "pytorch_mlp"
    assert meta["license"] == "AGPL-3.0"


def test_evaluate_compare_make_figures_and_export_dashboard_isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import compare_models, evaluate, export_dashboard_data, make_figures

    with pytest.raises(SystemExit):
        evaluate.main(["--model", str(tmp_path / "m.joblib")])

    fdir = tmp_path / "features"
    fdir.mkdir()
    eval_dir = tmp_path / "eval_out"
    fig_dir = tmp_path / "figures"

    tr_df = _synthetic_feature_df("near_miss_s1", n=48, seed=1)
    va_df = _synthetic_feature_df("near_miss_s2", n=30, seed=2)
    te_df = _synthetic_feature_df("near_miss_s3", n=30, seed=3)
    te_df.to_parquet(fdir / "near_miss_s3.parquet", index=False)
    gt_df = pd.DataFrame([{"scene_id": "near_miss_s3", "pair_id": "1_2", "t_crit": 0.4, "measure": "TTC"}])

    monkeypatch.setattr(evaluate, "scenes_for", lambda sp: ["near_miss_s2"] if sp == "val" else ["near_miss_s3"])
    monkeypatch.setattr(evaluate, "load_features", lambda sc, **kw: va_df.copy() if "near_miss_s2" in sc else te_df.copy())
    monkeypatch.setattr(evaluate, "_load_gt_any", lambda _sc: gt_df.copy())
    monkeypatch.setattr(evaluate, "MODELS", {})
    monkeypatch.setattr(evaluate, "default_path", lambda k, fb=None: (tmp_path / "models_risk") if k == "models_risk" else (ROOT / str(fb)))

    evaluate.main(["--base-only", "--out-dir", str(eval_dir), "--feature-dir", str(fdir)])
    assert (eval_dir / "comprehensive_metrics.json").is_file()
    assert (eval_dir / "event_level_vs_sumo.csv").is_file()

    monkeypatch.setattr(
        compare_models,
        "scenes_for",
        lambda sp: ["near_miss_s1"] if sp == "train" else (["near_miss_s2"] if sp == "val" else ["near_miss_s3"]),
    )
    monkeypatch.setattr(
        compare_models,
        "load_features",
        lambda sc: tr_df.copy() if "near_miss_s1" in sc else (va_df.copy() if "near_miss_s2" in sc else te_df.copy()),
    )
    monkeypatch.setattr(compare_models, "_load_gt_any", lambda _sc: gt_df.copy())
    monkeypatch.setattr(compare_models, "NEG_FRAC", 1.0)
    monkeypatch.setattr(compare_models, "default_path", lambda k, fb=None: (tmp_path / "models_risk") if k == "models_risk" else (ROOT / str(fb)))

    compare_models.main(["--no-include-extra", "--fresh", "--out-dir", str(eval_dir)])
    assert (eval_dir / "model_comparison.csv").is_file()
    assert (eval_dir / "ablation.csv").is_file()

    # Run make_figures against a temp-registered .pt model & temp eval_dir
    monkeypatch.setattr(registry, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "MODELS_ROOT", (tmp_path / "models").resolve())
    pt_model_path = tmp_path / "models" / "risk" / "mlp_gpu.pt"
    _make_pt_risk_model(pt_model_path)
    registry.register_model(pt_model_path, model_type="risk", run_smoke=False)
    monkeypatch.setattr(make_figures, "_test_scenes_with_extra", lambda _fdir=None: ["near_miss_s3"])

    make_figures.main([
        "--eval-dir", str(eval_dir),
        "--fig-dir", str(fig_dir),
        "--model", str(pt_model_path),
        "--feature-dir", str(fdir),
    ])
    assert (eval_dir / "shap_global.csv").is_file()
    assert (fig_dir / "shap_global.png").is_file()
    assert (fig_dir / "event_level.png").is_file()

    synced = json.loads((eval_dir / "comprehensive_metrics.json").read_text(encoding="utf-8"))
    assert synced["evaluation_run"]["auxiliary_results_sha256"] == hash_evaluation_tables(eval_dir)
    assert verify_auxiliary_results(eval_dir, synced) == "verified_matched"

    dash_out = tmp_path / "dashboard.json"
    export_dashboard_data.main(["--eval-dir", str(eval_dir), "--out", str(dash_out)])
    dash = json.loads(dash_out.read_text(encoding="utf-8"))
    assert dash["evidence"]["auxiliary_results_provenance"] == "verified_matched"

    dash_empty = tmp_path / "dashboard_empty.json"
    export_dashboard_data.main(["--eval-dir", str(tmp_path / "empty_eval"), "--out", str(dash_empty)])
    assert json.loads(dash_empty.read_text(encoding="utf-8"))["evidence"] is None


def test_colab_train_and_serve_check_and_install_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import colab_train_and_serve as cts

    art_dir = tmp_path / "colab_art"
    monkeypatch.setenv("ARTIFACT_DIR", str(art_dir))
    monkeypatch.setattr(cts, "ROOT", tmp_path)
    assert cts.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "GPU Profile" in out
    assert "Accelerator" in out

    parsed = cts.parse_args([
        "--retrain",
        "--backend", "pytorch_mlp",
        "--deploy-pt",
        "--ngsim-dir", "data/real/ngsim",
        "--zenodo-dir", "data/real/zenodo",
    ])
    assert parsed.backend == "pytorch_mlp"
    assert parsed.deploy_pt is True
    assert parsed.ngsim_dir == "data/real/ngsim"
    assert parsed.zenodo_dir == "data/real/zenodo"

    if sys.platform == "win32":
        with pytest.raises(SystemExit, match="Refusing --install-extras on local Windows"):
            cts.main(["--install-extras"])


def test_run_video_validation_errors_and_isolated_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import run_video

    with pytest.raises(SystemExit) as missing_exc:
        run_video.main(["--video", str(tmp_path / "does_not_exist.mp4")])
    assert missing_exc.value.code == 2

    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for _ in range(5):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    bad_calib = tmp_path / "bad_calib.json"
    bad_calib.write_text("{bad json", encoding="utf-8")
    with pytest.raises(SystemExit) as calib_exc:
        run_video.main(["--video", str(video), "--calib", str(bad_calib)])
    assert calib_exc.value.code == 2

    monkeypatch.chdir(tmp_path)
    empty_tracks = pd.DataFrame(columns=["frame", "track_id", "cls", "conf", "x1", "y1", "x2", "y2", "scene_id"])
    monkeypatch.setattr(run_video, "track_video", lambda *a, **kw: (empty_tracks, 10.0))
    monkeypatch.setattr(run_video, "analyse", lambda *a, **kw: (pd.DataFrame(), pd.DataFrame()))
    assert run_video.main(["--video", str(video), "--model", "unused.pt"]) == 0
    assert (tmp_path / "outputs" / "clip" / "report.json").is_file()
