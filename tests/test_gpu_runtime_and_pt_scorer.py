"""Comprehensive tests for unified GPU runtime detection, DepthAnchor, .pt registry, MLScorer & PyTorch explainability."""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.compute.colab_gpu import (
    configure_torch_precision,
    detect_gpu_profile,
    detect_runtime_accelerator,
    select_best_cuda_device,
)
from traffic_conflict.compute.hardware import detect_hardware, resolve_compute_profile
from traffic_conflict.explainability.explainer import (
    RiskExplainer,
    full_contributions,
    global_importance,
)
from traffic_conflict.models import registry, trust
from traffic_conflict.risk.features import EXTENDED_FEATURES, FEATURES
from traffic_conflict.risk.gpu_trainer import (
    TabularRiskMLP,
    load_pt_risk_model_bytes,
)
from traffic_conflict.risk.scorer import MLScorer
from traffic_conflict.trajectory.calibration import DepthAnchor


def _risk_df(n_rows: int = 160, seed: int = 13, cols: list[str] | None = None) -> pd.DataFrame:
    use_cols = list(cols or EXTENDED_FEATURES)
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {c: rng.uniform(0.0, 5.0, size=n_rows).astype(np.float32) for c in use_cols}
    if "ttc_capped" in data:
        data["ttc_capped"] = rng.uniform(0.4, 8.0, size=n_rows).astype(np.float32)
    if "closing_speed" in data:
        data["closing_speed"] = rng.uniform(0.0, 16.0, size=n_rows).astype(np.float32)
    if "distance" in data:
        data["distance"] = rng.uniform(1.5, 40.0, size=n_rows).astype(np.float32)
    ttc = data.get("ttc_capped", np.full(n_rows, 5.0, dtype=np.float32))
    closing = data.get("closing_speed", np.zeros(n_rows, dtype=np.float32))
    data["label"] = ((ttc < 2.2) & (closing > 5.0)).astype(np.int64)
    return pd.DataFrame(data)


@pytest.mark.parametrize(
    ("gpu_name", "vram_gb", "sm", "exp_tier", "exp_prec", "exp_tf32", "exp_scaler"),
    [
        ("Tesla T4", 15.0, (7, 5), "t4", "float16", False, True),
        ("Tesla V100-SXM2-16GB", 16.0, (7, 0), "v100", "float16", False, True),
        ("Tesla P100-PCIE-16GB", 16.0, (6, 0), "p100", "float32", False, False),
        ("NVIDIA L4", 24.0, (8, 9), "l4", "bfloat16", True, False),
        ("NVIDIA A100-SXM4-80GB", 80.0, (8, 0), "a100", "bfloat16", True, False),
        ("NVIDIA H100 PCIe", 80.0, (9, 0), "h100", "bfloat16", True, False),
        ("NVIDIA RTX Pro 6000 Blackwell", 96.0, (10, 0), "rtx_pro", "bfloat16", True, False),
        ("NVIDIA L40S", 48.0, (8, 9), "l40", "bfloat16", True, False),
    ],
)
def test_all_gpu_tiers_detection_and_precision(
    monkeypatch: pytest.MonkeyPatch,
    gpu_name: str,
    vram_gb: float,
    sm: tuple[int, int],
    exp_tier: str,
    exp_prec: str,
    exp_tf32: bool,
    exp_scaler: bool,
) -> None:
    orig_matmul = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn = torch.backends.cudnn.allow_tf32

    props = SimpleNamespace(total_memory=int(vram_gb * (1024**3)), major=sm[0], minor=sm[1])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: gpu_name)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx=0: props)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda _idx=0: (int(vram_gb * 0.9 * (1024**3)), int(vram_gb * (1024**3))),
    )

    try:
        prof = detect_gpu_profile(target_effective_batch=32, base_batch_16gb=16)
        assert prof["tier"] == exp_tier
        assert prof["precision"] == exp_prec
        assert prof["tf32_enabled"] is exp_tf32
        assert prof["use_grad_scaler"] is exp_scaler

        acc = detect_runtime_accelerator(target_effective_batch=32, base_batch_16gb=16)
        assert acc["accelerator"] == "cuda"
        assert acc["tier"] == exp_tier
        assert acc["precision"] == exp_prec
        assert acc["pytorch"]["autocast_enabled"] is (exp_prec in ("bfloat16", "float16"))

        cfg = configure_torch_precision(prof)
        assert cfg["precision"] == exp_prec
        assert cfg["scaler"].is_enabled() is exp_scaler
        assert torch.backends.cuda.matmul.allow_tf32 is exp_tf32
        assert torch.backends.cudnn.allow_tf32 is exp_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_matmul
        torch.backends.cudnn.allow_tf32 = orig_cudnn


def test_select_best_cuda_device_multi_gpu_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_best_cuda_device() == "cpu"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    props_map = {
        0: SimpleNamespace(total_memory=16 * 1024**3),
        1: SimpleNamespace(total_memory=24 * 1024**3),
        2: SimpleNamespace(total_memory=24 * 1024**3),
    }
    mem_map = {
        0: (4 * 1024**3, 16 * 1024**3),
        1: (20 * 1024**3, 24 * 1024**3),
        2: (12 * 1024**3, 24 * 1024**3),
    }
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: props_map[idx])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda idx: mem_map[idx])
    assert select_best_cuda_device() == "cuda:1"

    # Fallback when mem_get_info fails: highest total_memory wins
    def _broken_mem(_idx: int):
        raise RuntimeError("nvml unavailable")

    monkeypatch.setattr(torch.cuda, "mem_get_info", _broken_mem)
    assert select_best_cuda_device() == "cuda:1"


def test_detect_runtime_accelerator_mps_directml_ort_and_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. MPS active when CUDA unavailable
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("traffic_conflict.compute.colab_gpu._mps_is_available", lambda: True)
    fake_ort = SimpleNamespace(get_available_providers=lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    acc_mps = detect_runtime_accelerator()
    assert acc_mps["accelerator"] == "mps"
    assert acc_mps["mps_available"] is True
    assert acc_mps["device"] == "mps"
    assert acc_mps["onnxruntime"]["coreml_provider"] is True
    assert acc_mps["onnxruntime"]["preferred_provider"] == "CoreMLExecutionProvider"

    # 2. Windows DirectML ORT provider on CPU fallback
    monkeypatch.setattr("traffic_conflict.compute.colab_gpu._mps_is_available", lambda: False)
    dml_ort = SimpleNamespace(get_available_providers=lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setitem(sys.modules, "onnxruntime", dml_ort)
    acc_dml = detect_runtime_accelerator()
    assert acc_dml["accelerator"] == "cpu"
    assert acc_dml["onnxruntime"]["dml_provider"] is True
    assert acc_dml["onnxruntime"]["preferred_provider"] == "DmlExecutionProvider"

    # 3. Pure CPU + ORT missing
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # type: ignore[arg-type]
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    acc_cpu = detect_runtime_accelerator()
    assert acc_cpu["accelerator"] == "cpu"
    assert acc_cpu["device"] == "cpu"
    assert acc_cpu["precision"] == "float32"
    assert acc_cpu["onnxruntime"]["installed"] is False
    assert acc_cpu["onnxruntime"]["preferred_provider"] is None


def test_hardware_and_compute_profile_scaling(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_acc = {
        "accelerator": "cuda",
        "cuda_available": True,
        "mps_available": False,
        "device": "cuda:0",
        "device_index": 0,
        "gpu_name": "Tesla T4",
        "vram_gb": 6.0,
        "total_memory_gb": 6.0,
        "free_memory_gb": 5.5,
        "compute_capability": (7, 5),
        "tier": "t4",
        "precision": "float16",
        "tf32_enabled": False,
        "use_grad_scaler": True,
        "gpu_profile": {"tier": "t4", "precision": "float16"},
        "onnxruntime": {"installed": True, "available_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"], "preferred_provider": "CUDAExecutionProvider"},
        "huggingface": {"pipeline_device": 0, "torch_dtype": "float16"},
    }
    monkeypatch.setattr("traffic_conflict.compute.hardware.detect_runtime_accelerator", lambda: fake_acc)
    hw = detect_hardware()
    assert hw["gpu_tier"] == "t4"
    assert hw["precision"] == "float16"
    assert hw["preferred_ort_provider"] == "CUDAExecutionProvider"
    prof = resolve_compute_profile("high_performance")
    assert prof["imgsz"] <= 960
    assert prof["degraded"] is True


def test_depth_anchor_device_selection_and_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, Any]] = []

    def _fake_pipeline(_task, model=None, device=None, torch_dtype=None):
        calls.append((device, torch_dtype))
        if device == 0:
            raise RuntimeError("CUDA out of memory")
        return SimpleNamespace(device=device, torch_dtype=torch_dtype, model=model)

    fake_tf = SimpleNamespace(
        DepthAnythingForDepthEstimation=object,
        pipeline=_fake_pipeline,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(
        "traffic_conflict.compute.colab_gpu.detect_runtime_accelerator",
        lambda: {"huggingface": {"pipeline_device": 0, "torch_dtype": "float16"}},
    )
    anchor = DepthAnchor()
    pipe = anchor._get_pipeline()
    assert pipe is not None
    # Attempted CUDA device=0 with float16, then fell back cleanly to CPU device=-1 with float32
    assert calls[0] == (0, torch.float16)
    assert calls[1] == (-1, torch.float32)
    assert anchor.resolved_device == -1
    assert anchor.resolved_dtype == torch.float32

    # Explicit CPU target uses float32 directly
    calls.clear()
    cpu_anchor = DepthAnchor(device="cpu")
    cpu_pipe = cpu_anchor._get_pipeline()
    assert cpu_pipe is not None
    assert calls == [("cpu", torch.float32)]


def test_pytorch_mlp_scorer_roundtrip_registry_and_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _risk_df(160, seed=5, cols=list(EXTENDED_FEATURES))
    db_path = tmp_path / "reg.sqlite"
    models_root = (tmp_path / "models").resolve()
    risk_dir = models_root / "risk"
    risk_dir.mkdir(parents=True)
    monkeypatch.setenv("TCA_DB_PATH", str(db_path))
    monkeypatch.setattr(registry, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(registry, "MODELS_ROOT", models_root)

    # 1. Fit, calibrate, score, save .pt with metadata + AGPL-3.0 license
    scorer = MLScorer(backend="pytorch_mlp", feature_cols=list(EXTENDED_FEATURES))
    scorer.fit(df)
    scorer.calibrate(df)
    scores_before = scorer.score(df)
    assert len(scores_before) == len(df)
    assert scores_before.min() >= 0.0 and scores_before.max() <= 100.0
    assert scores_before[df["label"] == 1].mean() > scores_before[df["label"] == 0].mean()

    pt_path = risk_dir / "mlp_gpu.pt"
    scorer.save(pt_path, write_metadata=True)
    meta_path = pt_path.with_suffix(".json")
    assert pt_path.is_file() and meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["license"] == "AGPL-3.0"
    sha_pt = hashlib.sha256(pt_path.read_bytes()).hexdigest()
    assert meta["artifact_sha256"] == sha_pt

    # weights_only=True load succeeds
    loaded_mod, loaded_meta = load_pt_risk_model_bytes(pt_path.read_bytes(), device="cpu")
    assert isinstance(loaded_mod, TabularRiskMLP)
    assert loaded_meta["feature_cols"] == list(EXTENDED_FEATURES)

    # 2. Co-exist with gbm.joblib: sync_local_models registers both without duplicating, keeping gbm active
    gbm_path = risk_dir / "gbm.joblib"
    MLScorer(backend="hist_gbm", feature_cols=list(EXTENDED_FEATURES)).fit(df).save(gbm_path)
    registry.sync_local_models(db_path=db_path)
    registry.sync_local_models(db_path=db_path)  # idempotent, no duplicates
    risk_models = registry.list_registered_models("risk", db_path=db_path)
    assert len(risk_models) == 2
    active = registry.active_model("risk", db_path=db_path)
    assert active is not None and active["path"].replace("\\", "/").endswith("gbm.joblib")

    # 3. Smoke test & activate .pt model
    ok, info = registry.smoke_test_risk_model(pt_path, sha_pt)
    assert ok is True
    assert info["backend"] == "pytorch_mlp"
    assert info["danger_score"] > info["safe_score"]

    pt_entry = next(m for m in risk_models if m["path"].replace("\\", "/").endswith("mlp_gpu.pt"))
    activated = registry.activate_model(pt_entry["model_id"], db_path=db_path)
    assert activated["is_active"] is True

    loaded_scorer = MLScorer.load(pt_path, expected_sha256=sha_pt)
    scores_after = loaded_scorer.score(df)
    assert np.allclose(scores_before, scores_after, atol=1e-4)

    # 4. Tampering detection rejects modified .pt bytes
    pt_path.write_bytes(pt_path.read_bytes() + b"tamper")
    with pytest.raises(trust.UntrustedModel, match="registered"):
        MLScorer.load(pt_path)
    with pytest.raises(trust.UntrustedModel, match="registered"):
        registry.activate_model(pt_entry["model_id"], db_path=db_path)

    # 5. Incremental co-registration: when gbm.joblib is already registered and risk_mlp.pt is added later,
    # sync_local_models discovers risk_mlp.pt without duplicating gbm.joblib and keeps gbm.joblib active.
    db_inc = tmp_path / "inc.sqlite"
    pt_path.unlink()
    registry.sync_local_models(db_path=db_inc)
    assert len(registry.list_registered_models("risk", db_path=db_inc)) == 1
    scorer.save(risk_dir / "risk_mlp.pt", write_metadata=True)
    registry.sync_local_models(db_path=db_inc)
    inc_models = registry.list_registered_models("risk", db_path=db_inc)
    assert len(inc_models) == 2
    inc_active = registry.active_model("risk", db_path=db_inc)
    assert inc_active is not None and inc_active["path"].replace("\\", "/").endswith("gbm.joblib")

    # Also verify save_pt_risk_model rejects joblib mismatch
    with pytest.raises(ValueError, match=".pt extension"):
        scorer.save(tmp_path / "bad.joblib")


def test_risk_explainer_integrated_gradients_on_pytorch_and_preserves_tree(tmp_path: Path) -> None:
    del tmp_path
    df = _risk_df(120, seed=21, cols=list(FEATURES))
    scorer = MLScorer(backend="pytorch_mlp", feature_cols=list(FEATURES)).fit(df)

    explainer = RiskExplainer(scorer.model, feature_cols=list(FEATURES))
    assert explainer.is_torch is True

    sample = df.head(4).copy()
    c1, b1 = full_contributions(scorer.model, sample, explainer=explainer)
    c2, b2 = full_contributions(scorer.model, sample)
    assert list(c1.columns) == list(FEATURES)
    assert c1.shape == (4, len(FEATURES))
    assert isinstance(b1, float) and np.isfinite(b1)
    assert np.allclose(c1.to_numpy(), c2.to_numpy(), atol=1e-6)
    assert b1 == pytest.approx(b2, abs=1e-6)

    # Verify log-odds completeness against raw TabularRiskMLP logits
    x_t = torch.from_numpy(sample[FEATURES].to_numpy(dtype=np.float32, copy=True))
    with torch.no_grad():
        raw_logits = scorer.model(x_t).cpu().numpy()
    reconstructed = b1 + c1.sum(axis=1).to_numpy()
    assert np.allclose(reconstructed, raw_logits, atol=0.15)

    ev = sample.iloc[:2].copy()
    ev["event_id"] = ["ev_pt_1", "ev_pt_2"]
    ev["risk_peak"] = [82.0, 25.0]
    ev["risk_model"] = [40.0, 25.0]
    ev["risk_level"] = ["high", "low"]
    ev["conflict_type"] = ["rear_end", "crossing"]
    ev["ttc_2d"] = [0.9, 5.0]
    ev["miss_distance"] = [0.5, 4.0]
    out = explainer.explain(ev)
    assert list(out.columns) == ["event_id", "primary_factor", "factors", "summary", "kinematic_override"]
    assert bool(out.iloc[0]["kinematic_override"]) is True
    assert out.iloc[0]["primary_factor"] == "kinematic_override"
    single = explainer.explain_event(ev.iloc[1])
    assert single["event_id"] == "ev_pt_2"

    gi = global_importance(scorer.model, sample)
    assert len(gi) == len(FEATURES) and (gi >= 0.0).all()

    # Generic nn.Module outputting [N, 1] logits also works cleanly
    class _LinearLogitNet(nn.Module):
        def __init__(self, in_dim: int) -> None:
            super().__init__()
            self.lin = nn.Linear(in_dim, 1)
            with torch.no_grad():
                self.lin.weight.zero_()
                self.lin.weight[0, 0] = 2.0
                self.lin.bias.fill_(-0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    gen_net = _LinearLogitNet(len(FEATURES))
    gen_contrib, gen_base = full_contributions(gen_net, sample)
    assert gen_base == pytest.approx(-0.5, abs=1e-5)
    assert np.allclose(gen_contrib[FEATURES[0]].to_numpy(), 2.0 * sample[FEATURES[0]].to_numpy(), atol=1e-4)
    assert np.allclose(gen_contrib[FEATURES[1:]].to_numpy(), 0.0, atol=1e-5)

    # TreeExplainer remains intact for tree models
    tree_scorer = MLScorer(backend="hist_gbm", feature_cols=list(FEATURES)).fit(df)
    tree_expl = RiskExplainer(tree_scorer.model, feature_cols=list(FEATURES))
    assert tree_expl.is_torch is False
    tree_c, tree_b = full_contributions(tree_scorer.model, sample, explainer=tree_expl)
    assert tree_c.shape == (4, len(FEATURES))
    assert np.isfinite(tree_b)
