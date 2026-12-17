"""Tests for Colab GPU auto-detection, precision adaptation, ARTIFACT_DIR, checkpoints, and notebook."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from traffic_conflict.compute.colab_gpu import (
    configure_torch_precision,
    detect_gpu_profile,
    load_checkpoint,
    resolve_artifact_dir,
    save_checkpoint,
)
from traffic_conflict.risk.features import EXTENDED_FEATURES
from traffic_conflict.risk.gpu_trainer import (
    TabularRiskMLP,
    evaluate_gpu_risk_model,
    predict_proba,
    train_gpu_risk_model,
)


def _synthetic_risk_df(n_rows: int = 96, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {col: rng.normal(0.0, 1.0, size=n_rows).astype(np.float32) for col in EXTENDED_FEATURES}
    logit = 1.4 * data["closing_speed"] - 1.2 * data["ttc_capped"] + 0.8 * data["drac"]
    data["label"] = (logit > 0.0).astype(np.int64)
    data["label_ssm"] = data["label"]
    return pd.DataFrame(data)


@pytest.mark.parametrize(
    ("cuda_ok", "gpu_name", "vram_gb", "sm", "exp_tier", "exp_prec", "exp_tf32", "exp_scaler"),
    [
        (True, "NVIDIA A100-SXM4-40GB", 40.0, (8, 0), "a100", "bfloat16", True, False),
        (True, "NVIDIA L4", 24.0, (8, 9), "l4", "bfloat16", True, False),
        (True, "NVIDIA H100 PCIe", 80.0, (9, 0), "h100", "bfloat16", True, False),
        (True, "Tesla T4", 15.0, (7, 5), "t4", "float16", False, True),
        (False, None, 0.0, None, "cpu", "float32", False, False),
    ],
)
def test_detect_gpu_profile_and_configure_precision(
    monkeypatch: pytest.MonkeyPatch,
    cuda_ok: bool,
    gpu_name: str | None,
    vram_gb: float,
    sm: tuple[int, int] | None,
    exp_tier: str,
    exp_prec: str,
    exp_tf32: bool,
    exp_scaler: bool,
) -> None:
    orig_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn_tf32 = torch.backends.cudnn.allow_tf32

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_ok)
    if cuda_ok and gpu_name is not None and sm is not None:
        props = SimpleNamespace(
            total_memory=int(vram_gb * (1024**3)),
            major=sm[0],
            minor=sm[1],
        )
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: gpu_name)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx=0: props)

    try:
        profile = detect_gpu_profile(target_effective_batch=32, base_batch_16gb=16)
        assert profile["cuda_available"] is cuda_ok
        assert profile["tier"] == exp_tier
        assert profile["precision"] == exp_prec
        assert profile["tf32_enabled"] is exp_tf32
        assert profile["use_grad_scaler"] is exp_scaler
        assert profile["recommended_batch_size"] * profile["grad_accum_steps"] >= 32

        cfg = configure_torch_precision(profile)
        expected_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[exp_prec]
        assert cfg["autocast_dtype"] == expected_dtype
        assert cfg["scaler"].is_enabled() is exp_scaler
        if cuda_ok:
            assert torch.backends.cuda.matmul.allow_tf32 is exp_tf32
            assert torch.backends.cudnn.allow_tf32 is exp_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_matmul_tf32
        torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32


def test_vram_scaling_across_small_medium_large_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: "NVIDIA L4")

    batches: list[int] = []
    for vram_gb in (4.0, 16.0, 40.0, 80.0):
        props = SimpleNamespace(total_memory=int(vram_gb * (1024**3)), major=8, minor=9)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx=0, p=props: p)
        prof = detect_gpu_profile(target_effective_batch=64, base_batch_16gb=16)
        assert prof["recommended_batch_size"] * prof["grad_accum_steps"] >= 64
        batches.append(prof["recommended_batch_size"])

    assert batches[0] < batches[1] < batches[2] <= batches[3]


def test_resolve_artifact_dir_env_override_and_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_work = tmp_path / "local_cwd"
    local_work.mkdir()
    monkeypatch.chdir(local_work)
    monkeypatch.delenv("ARTIFACT_DIR", raising=False)

    default_dir = resolve_artifact_dir()
    assert default_dir == Path("./artifacts")
    for sub in ("checkpoints", "models", "logs", "evaluation"):
        assert (default_dir / sub).is_dir()

    custom_target = tmp_path / "drive_artifacts"
    monkeypatch.setenv("ARTIFACT_DIR", str(custom_target))
    resolved = resolve_artifact_dir()
    assert resolved == custom_target
    for sub in ("checkpoints", "models", "logs", "evaluation"):
        assert (custom_target / sub).is_dir()


def test_checkpoint_roundtrip_restores_model_optimizer_scheduler_scaler_and_rng(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = TabularRiskMLP(len(EXTENDED_FEATURES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)

    # Exercise enabled GradScaler serialization roundtrip with mocked CUDA availability
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    x = torch.randn(8, len(EXTENDED_FEATURES))
    y = torch.ones(8)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
    loss.backward()
    optimizer.step()
    scheduler.step()

    random.seed(1234)
    np.random.seed(5678)
    torch.manual_seed(91011)
    _ = random.random()
    _ = np.random.rand(3)
    _ = torch.rand(3)

    ckpt_path = tmp_path / "ckpt" / "roundtrip.pt"
    saved = save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        epoch=3,
        step=17,
        best_metric=0.875,
        gpu_profile={"tier": "t4", "precision": "float16"},
        extra={"tag": "unit-test"},
    )
    assert saved.is_file()
    assert not list(ckpt_path.parent.glob("*.tmp"))

    exp_py = random.random()
    exp_np = np.random.rand(4)
    exp_th = torch.rand(4)
    exp_weights = {k: v.clone() for k, v in model.state_dict().items()}
    exp_sched = scheduler.state_dict()
    exp_scaler = scaler.state_dict()

    # Mutate all states before restoration
    with torch.no_grad():
        for p in model.parameters():
            p.add_(5.0)
    scheduler.step()
    scaler.load_state_dict({"scale": 128.0, "growth_factor": 2.0, "backoff_factor": 0.5, "growth_interval": 2000, "_growth_tracker": 1})
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)

    loaded = load_checkpoint(
        ckpt_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        map_location="cpu",
        restore_rng=True,
    )
    assert loaded["epoch"] == 3
    assert loaded["step"] == 17
    assert loaded["best_metric"] == pytest.approx(0.875)
    assert loaded["extra"]["tag"] == "unit-test"
    assert scheduler.state_dict() == exp_sched
    assert scaler.state_dict() == exp_scaler
    for k, v in model.state_dict().items():
        assert torch.allclose(v, exp_weights[k])

    assert random.random() == exp_py
    assert np.allclose(np.random.rand(4), exp_np)
    assert torch.allclose(torch.rand(4), exp_th)

    # Also verify CPU loading skips mismatched CUDA RNG state cleanly
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    payload["rng_state"]["torch_cuda"] = [torch.zeros(4, dtype=torch.uint8)]
    torch.save(payload, ckpt_path)
    load_checkpoint(ckpt_path, model=model, map_location="cpu", restore_rng=True)


def test_train_gpu_risk_model_resumed_step_parity(tmp_path: Path) -> None:
    train_df = _synthetic_risk_df(96, seed=7)
    val_df = _synthetic_risk_df(32, seed=11)

    cont_dir = tmp_path / "continuous"
    res_dir = tmp_path / "resumed"

    cont = train_gpu_risk_model(
        train_df,
        val_df,
        artifact_dir=cont_dir,
        epochs=4,
        checkpoint_every=2,
        resume=False,
        seed=42,
        target_effective_batch=32,
    )

    part1 = train_gpu_risk_model(
        train_df,
        val_df,
        artifact_dir=res_dir,
        epochs=4,
        stop_after_epoch=2,
        checkpoint_every=2,
        resume=False,
        seed=42,
        target_effective_batch=32,
    )
    assert part1["metrics"]["epochs_completed"] == 2

    resumed = train_gpu_risk_model(
        train_df,
        val_df,
        artifact_dir=res_dir,
        epochs=4,
        checkpoint_every=2,
        resume=True,
        seed=42,
        target_effective_batch=32,
    )

    assert (res_dir / "checkpoints" / "latest.pt").is_file()
    assert (res_dir / "checkpoints" / "best.pt").is_file()
    metrics_json = res_dir / "evaluation" / "gpu_metrics.json"
    assert metrics_json.is_file()
    parsed_metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert parsed_metrics["epochs_completed"] == 4

    p_cont = predict_proba(cont["latest_checkpoint"], val_df)
    p_res = predict_proba(resumed["latest_checkpoint"], val_df)
    assert np.allclose(p_cont, p_res, atol=1e-6)

    ev = evaluate_gpu_risk_model(resumed["best_checkpoint"], val_df)
    assert 0.0 <= ev["pr_auc"] <= 1.0
    assert 0.0 <= ev["roc_auc"] <= 1.0


def test_colab_train_and_serve_check_and_download_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import colab_train_and_serve as cts

    art_dir = tmp_path / "colab_artifacts"
    monkeypatch.setenv("ARTIFACT_DIR", str(art_dir))
    rc = cts.main(["--check"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ARTIFACT_DIR" in out
    assert str(art_dir) in out
    assert "GPU Profile" in out

    # Point ROOT to an isolated tmp directory without detector weights
    fake_root = tmp_path / "repo"
    (fake_root / "models" / "detector").mkdir(parents=True)
    monkeypatch.setattr(cts, "ROOT", fake_root)

    with pytest.raises(FileNotFoundError, match="--download-weights"):
        cts.ensure_detector_weights(("yolo26n.pt",), allow_download=False)

    with pytest.raises(FileNotFoundError, match="--download-weights"):
        cts.serve_with_tunnel(port=8000, tunnel="none", download_weights=False)

    vdir = tmp_path / "videos"
    vdir.mkdir()
    with pytest.raises(FileNotFoundError, match="--download-weights"):
        cts.batch_analyze_videos(vdir, download_weights=False)

    with pytest.raises(FileNotFoundError, match="--download-weights"):
        cts.main(["--export-detector"])

    args = cts.parse_args([
        "--holdout-topology", "highway_cutin",
        "--zone-mode", "kinematic_proxy",
        "--train-gpu-risk",
    ])
    assert args.holdout_topology == "highway_cutin"
    assert args.zone_mode == "kinematic_proxy"
    assert args.train_gpu_risk is True
    assert args.download_weights is False


def test_train_detector_offline_and_resume_guards(tmp_path: Path) -> None:
    import train_detector as td

    args = td.parse_args([
        "--offline",
        "--resume",
        "--dataset", "custom",
        "--custom-yaml", "custom.yaml",
    ])
    assert args.offline is True
    assert args.resume is True

    with pytest.raises(FileNotFoundError, match="Offline mode enabled"):
        td.resolve_backbone("definitely_missing_weights_xyz.pt", {}, offline=True)

    cfg_data = td.load_detector_dataset_cfg()
    with pytest.raises(FileNotFoundError, match="Offline mode enabled"):
        td.prepare_traffic_dataset(
            "kitti",
            cfg_data,
            out_root=tmp_path / "missing_ds",
            offline=True,
        )

    # Verify --resume passes resume=True and resolves ARTIFACT_DIR when set
    custom_yaml = tmp_path / "data.yaml"
    custom_yaml.write_text("path: .\ntrain: images\nval: images\nnames: {0: person}\n", encoding="utf-8")
    weights_pt = tmp_path / "local.pt"
    weights_pt.write_bytes(b"stub")

    train_calls: list[dict] = []

    class _FakeYOLO:
        def __init__(self, model_path: str) -> None:
            self.model_path = model_path
            self.names = {0: "person"}

        def train(self, **kwargs):
            train_calls.append(kwargs)
            save_dir = Path(kwargs["project"]) / kwargs["name"]
            (save_dir / "weights").mkdir(parents=True, exist_ok=True)
            (save_dir / "weights" / "best.pt").write_bytes(b"best")
            return SimpleNamespace(save_dir=save_dir)

        def val(self, **_kwargs):
            return SimpleNamespace(box=SimpleNamespace(map50=0.5, map=0.4, mp=0.6, mr=0.5))

    with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=_FakeYOLO)}), \
         patch("traffic_conflict.models.trust.record_created", lambda _p: None), \
         patch.dict("os.environ", {"ARTIFACT_DIR": str(tmp_path / "det_art")}):
        rc = td.main([
            "--dataset", "custom",
            "--custom-yaml", str(custom_yaml),
            "--arch", str(weights_pt),
            "--epochs", "1",
            "--offline",
            "--resume",
        ])

    assert rc == 0
    assert len(train_calls) == 1
    assert train_calls[0]["resume"] is False  # no previous last.pt
    assert str(tmp_path / "det_art") in train_calls[0]["project"]
    assert (tmp_path / "det_art" / "models" / "traffic_sota.pt").is_file()


def test_colab_notebook_structure_and_zero_unconditional_downloads() -> None:
    nb_path = ROOT / "notebooks" / "colab_gpu_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    assert nb.get("nbformat", 0) >= 4
    cells = nb.get("cells", [])
    assert len(cells) >= 6
    cell_ids = {c.get("id") for c in cells}
    for required_id in ("cell-04-retrain", "cell-04b-detector", "cell-05-export", "cell-06-serve", "cell-07-batch"):
        assert required_id in cell_ids

    code_sources = [
        "".join(c.get("source", []))
        for c in cells
        if c.get("cell_type") == "code"
    ]
    joined = "\n".join(code_sources)

    assert "traffic_conflict.compute.colab_gpu" in joined
    assert "detect_runtime_accelerator" in joined
    assert "traffic_conflict.risk.gpu_trainer" in joined
    assert "scripts/colab_train_and_serve.py" in joined
    assert "ARTIFACT_DIR" in joined
    assert "--deploy-pt" in joined
    assert "--ngsim-dir" in joined
    assert "--zenodo-dir" in joined
    assert "DOWNLOAD_WEIGHTS = False" in joined
    assert "DOWNLOAD_DATASETS = False" in joined
    assert "ensure_detector_weights(" not in joined
    # Ensure persistence does not rely solely on /content/ (uses Drive or ./artifacts)
    assert "/content/drive/MyDrive" in joined
    assert "artifacts" in joined
    for cell in code_sources:
        compile(cell, "colab", "exec")
    assert "resume=False" not in joined
    assert '"--branch"' in joined


def test_colab_deploy_pt_and_ngsim_zenodo_passthrough(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import colab_train_and_serve as cts

    from traffic_conflict.models import registry
    from traffic_conflict.risk.gpu_trainer import save_pt_risk_model

    args = cts.parse_args([
        "--retrain",
        "--backend", "pytorch_mlp",
        "--deploy-pt",
        "--ngsim-dir", "data/real/ngsim",
        "--zenodo-dir", "data/real/zenodo",
    ])
    assert args.backend == "pytorch_mlp"
    assert args.deploy_pt is True
    assert args.ngsim_dir == "data/real/ngsim"
    assert args.zenodo_dir == "data/real/zenodo"

    commands: list[list[str]] = []
    art_dir = tmp_path / "art"
    monkeypatch.setenv("ARTIFACT_DIR", str(art_dir))
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "reg.sqlite"))
    monkeypatch.setattr(cts, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "MODELS_ROOT", (tmp_path / "models").resolve())
    (tmp_path / "models" / "risk").mkdir(parents=True)

    def _fake_run(cmd, *_args, **_kwargs):
        cmd_s = [str(c) for c in cmd]
        commands.append(cmd_s)
        if "scripts/train_risk.py" in cmd_s:
            out_p = Path(cmd_s[cmd_s.index("--out") + 1])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            model = TabularRiskMLP(len(EXTENDED_FEATURES))
            with torch.no_grad():
                w = torch.zeros(len(EXTENDED_FEATURES))
                w[EXTENDED_FEATURES.index("closing_speed")] = 1.5
                w[EXTENDED_FEATURES.index("ttc_capped")] = -1.5
                model.net[0].weight[0].copy_(w)
                model.net[-1].weight.fill_(1.0)
            save_pt_risk_model(out_p, model, list(EXTENDED_FEATURES), write_metadata=True)
        return 0

    monkeypatch.setattr(cts, "_run_cmd", _fake_run)
    cts.retrain_pipeline(
        backend="pytorch_mlp",
        ngsim_dir="data/real/ngsim",
        zenodo_dir="data/real/zenodo",
        deploy_pt=True,
    )

    train_cmds = [c for c in commands if "scripts/train_risk.py" in c]
    assert len(train_cmds) == 2
    for tc in train_cmds:
        assert "--ngsim-dir" in tc and "data/real/ngsim" in tc
        assert "--zenodo-dir" in tc and "data/real/zenodo" in tc
        assert "--backend" in tc and "pytorch_mlp" in tc
        assert tc[tc.index("--out") + 1].endswith(".pt")

    deployed_pt = tmp_path / "models" / "risk" / "mlp_gpu.pt"
    deployed_json = tmp_path / "models" / "risk" / "mlp_gpu.json"
    assert deployed_pt.is_file()
    assert deployed_json.is_file()
    meta = json.loads(deployed_json.read_text(encoding="utf-8"))
    assert meta["license"] == "AGPL-3.0"
    active = registry.active_model("risk")
    assert active is not None and active["path"].replace("\\", "/").endswith("models/risk/mlp_gpu.pt")


def test_resume_rejects_different_inputs(tmp_path):
    train, val = _synthetic_risk_df(12), _synthetic_risk_df(12, seed=2)
    train_gpu_risk_model(train, val, epochs=1, artifact_dir=tmp_path)
    train.loc[0, "distance"] += 1
    with pytest.raises(ValueError, match="checkpoint"):
        train_gpu_risk_model(train, val, epochs=1, artifact_dir=tmp_path)


def test_colab_requires_persistent_storage(tmp_path, monkeypatch):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "test")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ARTIFACT_DIR", raising=False)
    with pytest.raises(ValueError, match="ARTIFACT_DIR"):
        resolve_artifact_dir()


def test_colab_retrain_evaluates_its_own_models(tmp_path, monkeypatch):
    import colab_train_and_serve as cts
    commands = []
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    def record(cmd, *args, **kwargs):
        commands.append(cmd)
        if "scripts/train_risk.py" in cmd:
            Path(cmd[cmd.index("--out") + 1]).write_bytes(b"test")
    monkeypatch.setattr(cts, "_run_cmd", record)
    cts.retrain_pipeline()
    ev = next(cmd for cmd in commands if "scripts/evaluate.py" in cmd)
    assert ev[ev.index("--model") + 1] == str(tmp_path / "models" / "gbm.joblib")
    assert "--model-sha256" in ev
