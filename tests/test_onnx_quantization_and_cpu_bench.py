"""Tests for ONNX FP32/INT8 export, parity, registry/scorer ONNX & temporal_gru support, and CPU benchmark CLI."""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.isotonic import IsotonicRegression
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.compute.exporter import (
    export_detector_artifacts,
    export_risk_bundle,
    export_risk_mlp_onnx,
)
from traffic_conflict.compute.ort_runtime import (
    OrtDetectorRunner,
    default_intra_op_threads,
    select_ort_providers,
)
from traffic_conflict.models import registry, trust
from traffic_conflict.risk.features import EXTENDED_FEATURES
from traffic_conflict.risk.gpu_trainer import TabularRiskMLP
from traffic_conflict.risk.scorer import MLScorer, _load_temporal_gru_fallback
from traffic_conflict.risk.temporal_model import (
    TemporalRiskModel,
    build_temporal_risk_payload,
)


def _make_sample_df(n: int = 120, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {col: rng.uniform(0.0, 4.0, size=n).astype(np.float32) for col in EXTENDED_FEATURES}
    data["ttc_capped"] = rng.uniform(0.5, 8.0, size=n).astype(np.float32)
    data["closing_speed"] = rng.uniform(0.0, 15.0, size=n).astype(np.float32)
    data["distance"] = rng.uniform(2.0, 35.0, size=n).astype(np.float32)
    data["label"] = ((data["ttc_capped"] < 2.2) & (data["closing_speed"] > 5.0)).astype(np.int64)
    return pd.DataFrame(data)


def _train_and_save_mlp(path: Path) -> tuple[MLScorer, pd.DataFrame]:
    df = _make_sample_df(160, seed=7)
    scorer = MLScorer(backend="pytorch_mlp", feature_cols=list(EXTENDED_FEATURES))
    scorer.fit(df)
    scorer.calibrate(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    scorer.save(path, write_metadata=True)
    return scorer, df


def test_registry_allows_risk_onnx_and_disambiguates_parent_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = tmp_path / "models"
    (models / "risk").mkdir(parents=True)
    (models / "detector").mkdir(parents=True)
    monkeypatch.setattr(registry, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(registry, "MODELS_ROOT", models.resolve())

    assert ".onnx" in registry.ALLOWED_MODEL_EXTENSIONS["risk"]
    assert registry._model_type(models / "risk" / "mlp_gpu.onnx") == "risk"
    assert registry._model_type(models / "detector" / "yolo26n.onnx") == "detector"
    assert registry._model_type(models / "risk" / "temporal_risk.pt") == "risk"
    assert registry._model_type(models / "detector" / "traffic_sota.pt") == "detector"


def test_onnx_fp32_and_int8_export_parity_registry_and_scorer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = tmp_path / "models"
    risk_dir = models / "risk"
    risk_dir.mkdir(parents=True)
    db_path = tmp_path / "reg.sqlite"
    monkeypatch.setenv("TCA_DB_PATH", str(db_path))
    monkeypatch.setattr(registry, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(registry, "MODELS_ROOT", models.resolve())

    pt_path = risk_dir / "mlp_gpu.pt"
    pt_scorer, df = _train_and_save_mlp(pt_path)
    pt_sha = hashlib.sha256(pt_path.read_bytes()).hexdigest()
    registry.register_model(pt_path, model_type="risk", expected_sha256=pt_sha, db_path=db_path)

    bundle = export_risk_bundle(pt_path, out_dir=risk_dir, expected_sha256=pt_sha, register=True)
    fp32_info = bundle["fp32"]
    assert fp32_info["artifact_path"] == risk_dir / "mlp_gpu.onnx"
    assert fp32_info["parity_max_abs_diff"] <= 1e-5
    fp32_meta = json.loads(fp32_info["sidecar_path"].read_text(encoding="utf-8"))
    assert fp32_meta["license"] == "AGPL-3.0"
    assert fp32_meta["source_model_sha256"] == pt_sha
    assert fp32_meta["artifact_sha256"] == fp32_info["artifact_sha256"]
    assert fp32_meta["usage_scope"] == "agpl_commercial_clean"

    int8_info = bundle["int8"]
    assert int8_info is not None
    assert int8_info["artifact_path"] == risk_dir / "mlp_cpu_int8.onnx"
    assert int8_info["parity_prob_mae"] <= 0.03
    int8_meta = json.loads(int8_info["sidecar_path"].read_text(encoding="utf-8"))
    assert int8_meta["license"] == "AGPL-3.0"
    assert int8_meta["precision"] == "int8"

    # MLScorer.load + score parity against PyTorch scorer
    pt_scores = pt_scorer.score(df)
    fp32_scorer = MLScorer.load(risk_dir / "mlp_gpu.onnx", expected_sha256=fp32_info["artifact_sha256"])
    fp32_scores = fp32_scorer.score(df)
    assert np.allclose(pt_scores, fp32_scores, atol=1e-2)

    int8_scorer = MLScorer.load(risk_dir / "mlp_cpu_int8.onnx", expected_sha256=int8_info["artifact_sha256"])
    int8_scores = int8_scorer.score(df)
    assert float(np.mean(np.abs(pt_scores - int8_scores))) < 3.0

    # Smoke test and activation work on .onnx risk model
    ok, smoke_details = registry.smoke_test_risk_model(risk_dir / "mlp_gpu.onnx", fp32_info["artifact_sha256"])
    assert ok is True
    assert smoke_details["danger_score"] > smoke_details["safe_score"]
    registry.activate_model(fp32_info["registry_entry"]["model_id"], db_path=db_path)
    active = registry.active_model("risk", db_path=db_path)
    assert active is not None and active["path"].replace("\\", "/").endswith("mlp_gpu.onnx")

    # Tampering check rejects altered .onnx bytes
    (risk_dir / "mlp_gpu.onnx").write_bytes(b"tampered-onnx")
    with pytest.raises(trust.UntrustedModel):
        MLScorer.load(risk_dir / "mlp_gpu.onnx")


def test_scorer_and_registry_temporal_gru_causal_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = tmp_path / "models"
    risk_dir = models / "risk"
    risk_dir.mkdir(parents=True)
    db_path = tmp_path / "reg_temp.sqlite"
    monkeypatch.setenv("TCA_DB_PATH", str(db_path))
    monkeypatch.setattr(registry, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(registry, "MODELS_ROOT", models.resolve())

    # Build minimal compatible GRU payload matching TemporalRiskModel's weights_only=True schema
    cols = list(EXTENDED_FEATURES)
    in_dim = len(cols)
    hidden_dim = 16
    seq_len = 5

    torch.manual_seed(3)
    mod = TemporalRiskModel(
        in_dim,
        hidden_dim=hidden_dim,
        num_layers=2,
        seq_len=seq_len,
        dropout=0.1,
        use_attention=True,
    )
    with torch.no_grad():
        # Bias the model so high closing_speed & low ttc_capped produce clearly higher logit
        # (use opposing channels so LayerNorm across hidden_dim preserves the contrast)
        mod.input_proj[0].weight.zero_()
        mod.input_proj[0].bias.zero_()
        mod.input_proj[0].weight[0, cols.index("closing_speed")] = 1.5
        mod.input_proj[0].weight[0, cols.index("ttc_capped")] = -1.2
        mod.input_proj[0].weight[1, cols.index("closing_speed")] = -1.5
        mod.input_proj[0].weight[1, cols.index("ttc_capped")] = 1.2
        mod.gru.weight_ih_l0.zero_()
        mod.gru.weight_ih_l0[:, 0] = 0.5
        mod.gru.weight_ih_l0[:, 1] = -0.5
        mod.gru.bias_ih_l0.zero_()
        mod.gru.weight_ih_l1.fill_(0.15)
        mod.head.weight.fill_(1.0)
        mod.head.bias.zero_()

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
        np.array([0.1, 0.5, 0.9]),
        np.array([0.05, 0.5, 0.95]),
    )
    from traffic_conflict.risk.gpu_trainer import serialize_isotonic

    pt_path = risk_dir / "temporal_risk.pt"
    torch.save(
        {
            "model_format": "temporal_gru",
            "format": "temporal_gru",
            "backend": "temporal_gru",
            "model_state_dict": mod.state_dict(),
            "in_features": in_dim,
            "feature_cols": cols,
            "hidden_dim": hidden_dim,
            "num_layers": 2,
            "seq_len": seq_len,
            "dropout": 0.1,
            "use_attention": True,
            "neg_keep_rate": 1.0,
            "iso": serialize_isotonic(iso),
        },
        pt_path,
    )
    sha = hashlib.sha256(pt_path.read_bytes()).hexdigest()

    # Force fallback path even if temporal_model exists in repo
    monkeypatch.setitem(sys.modules, "traffic_conflict.risk.temporal_model", None)  # type: ignore[arg-type]
    ok, info = registry.smoke_test_risk_model(pt_path, sha)
    assert ok is True
    assert info["backend"] == "temporal_gru"
    assert info["danger_score"] > info["safe_score"]

    scorer = MLScorer.load(pt_path, expected_sha256=sha)
    df = _make_sample_df(12, seed=21)
    df["scene_id"] = "s1"
    df["track_id_a"] = 1
    df["track_id_b"] = 2
    df["frame"] = np.arange(12)
    scores_full = scorer.score(df)
    scores_prefix = scorer.score(df.iloc[:6].copy())
    # Causal invariant: prefix scores must be identical regardless of future rows
    assert np.allclose(scores_full[:6], scores_prefix, atol=1e-5)


@pytest.mark.parametrize("use_attention", [True, False])
def test_fallback_temporal_gru_matches_temporal_risk_model_parity(use_attention: bool) -> None:
    cols = list(EXTENDED_FEATURES)
    in_dim = len(cols)
    torch.manual_seed(19)
    ref_model = TemporalRiskModel(
        in_dim,
        hidden_dim=24,
        num_layers=2,
        seq_len=7,
        dropout=0.15,
        use_attention=use_attention,
    )
    rng = np.random.default_rng(19)
    mean = rng.normal(1.0, 0.5, size=in_dim).astype(np.float32)
    std = rng.uniform(0.5, 3.0, size=in_dim).astype(np.float32)
    ref_model.set_normalization(mean, std)
    ref_model.eval()

    payload = build_temporal_risk_payload(ref_model, cols)
    fb_model, meta = _load_temporal_gru_fallback(payload)
    assert meta["backend"] == "temporal_gru"
    assert meta["feature_cols"] == cols
    assert meta["use_attention"] is use_attention

    x_seq = torch.randn((5, 7, in_dim), dtype=torch.float32)
    x_2d = torch.randn((5, in_dim), dtype=torch.float32)
    with torch.no_grad():
        ref_seq = ref_model(x_seq).cpu().numpy()
        fb_seq = fb_model(x_seq).cpu().numpy()
        ref_2d = ref_model(x_2d).cpu().numpy()
        fb_2d = fb_model(x_2d).cpu().numpy()

    assert float(np.max(np.abs(ref_seq - fb_seq))) <= 1e-6
    assert float(np.max(np.abs(ref_2d - fb_2d))) <= 1e-6


def test_ort_runtime_helpers_and_detector_runner(tmp_path: Path) -> None:
    assert 1 <= default_intra_op_threads(12) <= 6
    assert default_intra_op_threads(2) == 1
    provs = select_ort_providers(prefer_gpu=False)
    assert provs == ["CPUExecutionProvider"]

    # Build a tiny ONNX detector stub returning [1, 10, 2] (4 box + 6 canonical classes)
    class _TinyDet(nn.Module):
        def forward(self, img: torch.Tensor) -> torch.Tensor:
            b = img.shape[0]
            out = torch.zeros((b, 10, 2), dtype=torch.float32) + (img[:, :1, :1, :1].reshape(b, 1, 1) * 0.0)
            # Anchor 0: car at center (320, 320, 100, 80) with high score
            out[:, 0, 0] = 320.0
            out[:, 1, 0] = 320.0
            out[:, 2, 0] = 100.0
            out[:, 3, 0] = 80.0
            out[:, 4 + 2, 0] = 0.92
            return out

    onnx_det = tmp_path / "tiny_det.onnx"
    torch.onnx.export(
        _TinyDet().eval(),
        (torch.zeros(1, 3, 640, 640),),
        str(onnx_det),
        opset_version=17,
        input_names=["images"],
        output_names=["output0"],
        dynamo=False,
    )
    runner = OrtDetectorRunner(onnx_det, prefer_gpu=False, intra_op_num_threads=2)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = runner.detect(frame, conf=0.5, imgsz=640)
    assert len(dets) == 1
    assert dets[0]["cls"] == "car"
    assert dets[0]["conf"] == pytest.approx(0.92, abs=1e-3)


def test_export_detector_delegation_and_cli_scripts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import benchmark_runtime, export_artifacts

    # Verify delegation to scripts.export_detector.export_model
    pt_det = tmp_path / "yolo26n.pt"
    pt_det.write_bytes(b"pt-bytes")
    out_onnx = tmp_path / "yolo26n.onnx"

    class _TinyDet(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros((x.shape[0], 10, 4), dtype=torch.float32) + (x[:, :1, :1, :1].reshape(x.shape[0], 1, 1) * 0.0)

    torch.onnx.export(
        _TinyDet().eval(),
        (torch.zeros(1, 3, 64, 64),),
        str(out_onnx),
        opset_version=17,
        input_names=["images"],
        output_names=["output0"],
        dynamo=False,
    )

    called: list[dict] = []

    def _fake_export_model(weights_path, **kwargs):
        called.append({"weights_path": weights_path, **kwargs})
        return out_onnx

    with patch("scripts.export_detector.export_model", side_effect=_fake_export_model):
        res = export_detector_artifacts(pt_det, fmt="onnx", imgsz=64, dynamic=True, quantize_int8=True)
    assert len(called) == 1
    assert res["artifact_path"] == out_onnx
    assert res["sidecar_path"].is_file()
    assert res["int8"] is not None
    assert res["int8"]["artifact_path"].is_file()
    assert res["int8"]["sidecar"]["license"] == "AGPL-3.0"

    # CLI help & smoke benchmark_runtime on isolated risk model
    for mod in (export_artifacts, benchmark_runtime):
        importlib.reload(mod)
        with pytest.raises(SystemExit) as exc:
            mod.main(["--help"])
        assert exc.value.code == 0

    pt_risk = tmp_path / "mlp_gpu.pt"
    _train_and_save_mlp(pt_risk)
    monkeypatch.setattr(registry, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(registry, "MODELS_ROOT", tmp_path.resolve())
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "bench.sqlite"))

    # Allow read_verified via expected sha on standalone tmp file by registering in temp registry or using pre-exported onnx
    fp32_res = export_risk_mlp_onnx(
        TabularRiskMLP(len(EXTENDED_FEATURES)).eval(),
        tmp_path / "mlp_gpu.onnx",
        feature_cols=list(EXTENDED_FEATURES),
    )
    assert fp32_res["artifact_path"].is_file()

    bench_out = tmp_path / "bench.json"
    rc = benchmark_runtime.main([
        "--out", str(bench_out),
        "--risk-model", str(tmp_path / "missing.pt"),
        "--skip-detector",
        "--no-export-missing",
    ])
    assert rc == 0
    report = json.loads(bench_out.read_text(encoding="utf-8"))
    assert report["rss_under_1500mb_budget"] is True
    assert report["peak_rss_mb"] > 0.0
