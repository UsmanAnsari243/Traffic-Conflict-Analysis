# Copyright (C) 2026 Traffic Conflict Analysis Contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Black-box cross-milestone acceptance tests across M1 (Data/Temporal), M2 (ONNX/Remote GPU),
M3 (Directional Guidance/TTS), and M4 (Polars + fast_ops vectorization).
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.compute import polars_accel
from traffic_conflict.compute.exporter import export_risk_mlp_onnx
from traffic_conflict.compute.remote_client import RemoteInferenceClient
from traffic_conflict.metrics import fast_ops, pairs, ttc
from traffic_conflict.models import registry
from traffic_conflict.pipeline.camera_manager import CameraSession
from traffic_conflict.risk.features import (
    EXTENDED_FEATURES,
    add_features,
    add_future_label,
    ensure_feature_columns,
)
from traffic_conflict.risk.scorer import MLScorer
from traffic_conflict.risk.temporal_model import train_temporal_risk_model
from traffic_conflict.server.remote_infer import (
    RemoteInferenceEngine,
    create_remote_inference_server,
)
from traffic_conflict.trajectory.corpus_adapters import (
    adapt_av2_scenario,
    adapt_waymo_motion,
    assign_corpus_disjoint_splits,
)
from traffic_conflict.utils.io import TRAJ_COLUMNS, validate_trajectories

TEST_REMOTE_TOKEN = "tca-m2-m3-cross-milestone-token-32bytes!"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_correlated_pair_df(scene_id: str, n: int = 80, seed: int = 13) -> pd.DataFrame:
    """Create a synthetic pair sequence DataFrame with strong danger/safe contrast."""
    rng = np.random.default_rng(seed)
    half = n // 2
    # First half: safe separated traffic; second half: escalating high-risk conflict
    dist = np.concatenate([np.linspace(48.0, 28.0, half), np.linspace(16.0, 3.5, n - half)])
    closing = np.concatenate([np.linspace(-1.0, 0.2, half), np.linspace(5.0, 15.0, n - half)])
    ttc_vals = np.concatenate([np.full(half, 10.0), np.linspace(3.0, 0.5, n - half)])
    rel_speed = np.maximum(np.abs(closing) + rng.uniform(0.0, 0.8, n), 0.2)
    max_decel = np.concatenate([np.zeros(half), np.linspace(1.5, 5.5, n - half)])
    lat_close = np.concatenate([np.zeros(half), np.linspace(0.1, 1.0, n - half)])
    abs_lat = np.concatenate([np.full(half, 3.2), np.linspace(1.2, 0.2, n - half)])
    vru = np.concatenate([np.zeros(half, dtype=int), np.ones(n - half, dtype=int)])
    in_zone = np.concatenate([np.zeros(half, dtype=int), np.ones(n - half, dtype=int)])
    drac = np.where(closing > 0.2, (np.maximum(closing, 0.0) ** 2) / np.maximum(2.0 * (dist - 2.5), 0.5), 0.0)
    psd = np.where(closing > 0.5, np.clip((dist - 2.5) / np.maximum((closing**2) / 6.8, 0.2), 0.0, 99.0), 99.0)

    return pd.DataFrame({
        "scene_id": scene_id,
        "pair_id": ["1_2"] * n,
        "track_id_a": [1] * n,
        "track_id_b": [2] * n,
        "frame": np.arange(n),
        "t": np.arange(n) * 0.1,
        "distance": dist,
        "rel_speed": rel_speed,
        "closing_speed": closing,
        "ttc": ttc_vals,
        "ttc_2d": np.where(closing > 0.5, ttc_vals, np.inf),
        "ttc_capped": np.minimum(ttc_vals, 10.0),
        "ttc_obb": ttc_vals,
        "ttc_obb_capped": np.minimum(ttc_vals, 10.0),
        "heading_diff": np.concatenate([np.full(half, 2.0), np.full(n - half, 12.0)]),
        "lateral_closing": lat_close,
        "abs_lat": abs_lat,
        "max_decel": max_decel,
        "accel_min": -max_decel,
        "speed_max": np.concatenate([np.full(half, 8.0), np.full(n - half, 17.0)]),
        "density": np.concatenate([np.ones(half), np.full(n - half, 4.0)]),
        "in_zone": in_zone,
        "drac": drac,
        "psd": psd,
        "vru_involved": vru,
        "dttc_dt": np.concatenate([np.zeros(half), np.full(n - half, -1.0)]),
        "closing_trend": np.concatenate([np.zeros(half), np.full(n - half, 1.5)]),
        "miss_distance": np.concatenate([np.full(half, 4.0), np.full(n - half, 0.4)]),
        "label": (ttc_vals < 2.2).astype(int),
    })


def test_m1_to_m2_temporal_gru_and_onnx_registry_scorer_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1 -> M2: Train/save TemporalRiskModel + export TabularRiskMLP ONNX -> registry + smoke + MLScorer parity."""
    models_root = tmp_path / "models"
    risk_dir = models_root / "risk"
    risk_dir.mkdir(parents=True)
    db_path = tmp_path / "m1_m2_registry.sqlite"
    monkeypatch.setenv("TCA_DB_PATH", str(db_path))
    monkeypatch.setattr(registry, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(registry, "MODELS_ROOT", models_root.resolve())

    train_df = pd.concat(
        [_make_correlated_pair_df("train_a", n=90, seed=1), _make_correlated_pair_df("train_b", n=90, seed=2)],
        ignore_index=True,
    )
    val_df = _make_correlated_pair_df("val_a", n=60, seed=3)

    # 1. M1 TemporalRiskModel training & saving
    temporal_pt = risk_dir / "temporal_risk.pt"
    train_res = train_temporal_risk_model(
        train_df,
        val_df,
        feature_cols=list(EXTENDED_FEATURES),
        label_col="label",
        seq_len=6,
        epochs=14,
        checkpoint_every=7,
        resume=False,
        hidden_dim=24,
        num_layers=1,
        dropout=0.0,
        lr=8e-3,
        seed=11,
        artifact_dir=tmp_path / "m1_artifacts",
        deploy_path=temporal_pt,
    )
    assert temporal_pt.is_file()
    assert train_res["metadata_path"].is_file()
    temporal_sha = _sha256_file(temporal_pt)

    # 2. M2 Registry registration + smoke_test_risk_model + activation
    reg_temporal = registry.register_model(
        temporal_pt,
        model_type="risk",
        version="m1_temporal_v1",
        expected_sha256=temporal_sha,
        run_smoke=True,
        activate=True,
        db_path=db_path,
    )
    assert reg_temporal["is_active"] is True
    ok_smoke, smoke_info = registry.smoke_test_risk_model(temporal_pt, temporal_sha)
    assert ok_smoke is True, f"Temporal smoke test failed: {smoke_info}"
    assert smoke_info["backend"] == "temporal_gru"
    assert smoke_info["danger_score"] > smoke_info["safe_score"]

    # 3. Load via MLScorer ("active" and direct path) and verify causal sequence scoring
    active_scorer = MLScorer.load("active")
    assert active_scorer.model_format == "temporal_gru"
    assert active_scorer.backend == "temporal_gru"

    test_seq = _make_correlated_pair_df("test_seq", n=30, seed=9)
    scores_full = active_scorer.score(test_seq)
    assert scores_full.shape == (len(test_seq),)
    assert np.all(np.isfinite(scores_full))
    assert np.all((scores_full >= 0.0) & (scores_full <= 100.0))
    assert float(scores_full[-1]) > float(scores_full[0])

    # Causal invariance: altering future rows must not change earlier row scores
    test_seq_mut = test_seq.copy()
    test_seq_mut.loc[15:, "closing_speed"] = 25.0
    test_seq_mut.loc[15:, "ttc_capped"] = 0.1
    scores_mut = active_scorer.score(test_seq_mut)
    assert np.allclose(scores_full[:15], scores_mut[:15], atol=1e-5)

    # 4. M1 TabularRiskMLP -> M2 ONNX export -> registry -> MLScorer.load() parity
    mlp_pt = risk_dir / "mlp_gpu.pt"
    pt_scorer = MLScorer(backend="pytorch_mlp", feature_cols=list(EXTENDED_FEATURES))
    pt_scorer.fit(train_df)
    pt_scorer.calibrate(val_df)
    pt_scorer.save(mlp_pt, write_metadata=True)
    mlp_sha = _sha256_file(mlp_pt)
    registry.register_model(mlp_pt, model_type="risk", expected_sha256=mlp_sha, db_path=db_path)

    onnx_path = risk_dir / "mlp_gpu.onnx"
    export_res = export_risk_mlp_onnx(
        mlp_pt,
        onnx_path,
        expected_sha256=mlp_sha,
        register=True,
    )
    assert onnx_path.is_file()
    assert export_res["parity_max_abs_diff"] <= 1e-5
    assert export_res["registry_entry"] is not None

    onnx_sha = export_res["artifact_sha256"]
    ok_onnx, onnx_smoke = registry.smoke_test_risk_model(onnx_path, onnx_sha)
    assert ok_onnx is True, f"ONNX smoke test failed: {onnx_smoke}"
    assert onnx_smoke["danger_score"] > onnx_smoke["safe_score"]

    onnx_scorer = MLScorer.load(onnx_path, expected_sha256=onnx_sha)
    assert onnx_scorer.model_format == "onnx"
    pt_scores = pt_scorer.score(test_seq)
    onnx_scores = onnx_scorer.score(test_seq)
    assert np.allclose(pt_scores, onnx_scores, atol=1e-2)


def _write_synthetic_dashcam_video(path: Path, *, num_frames: int = 30, fps: float = 20.0) -> Path:
    w, h = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened(), f"Failed to open VideoWriter at {path}"
    try:
        for idx in range(num_frames):
            frame = np.full((h, w, 3), 40, dtype=np.uint8)
            cx = 140 + (idx % 10) * 2
            cv2.rectangle(frame, (cx, 90), (cx + 40, 170), (20, 180, 240), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


class _DashcamHazardDetectorStub:
    """Deterministic dashcam detector stub exercising real M3 DirectionalGuidanceEngine & TTSScheduler."""

    def __init__(self, *, device: str = "cpu", **_kwargs: Any) -> None:
        self.device_spec = {"device": device, "half": ("cuda" in device)}
        self.homography = np.eye(3, dtype=np.float64)
        self.ego_speed_kmh = 46.8  # 13.0 m/s
        self.ego_motion = "measured"
        self.camera_mode = "moving"
        self._user_homography = True
        self._scale_locked = True
        self.world_origin = (0.0, 0.0)
        self._last_ego = (0.0, 0.0, 13.0)
        self.fps = 20.0
        self.ml_error = None
        self.latest_tracks: list[dict[str, Any]] = []
        self._calls = 0

    def process_frame(self, frame: np.ndarray, timestamp: float | None = None, **_kw: Any):
        self._calls += 1
        # Stationary world-frame pedestrian ahead from 9.5m -> 6.5m while ego moves at 13.0 m/s (+y) so
        # DirectionalGuidanceEngine derives closing speed from ego_state & emits critical alert in both modes.
        dist = max(6.5, 9.5 - 0.15 * min(self._calls, 10))
        self.latest_tracks = [
            {
                "id": 101,
                "cls": "person",
                "conf": 0.94,
                "x": 0.15,
                "y": dist,
                "vx": 0.0,
                "vy": 0.0,
                "speed": 0.0,
                "speed_kmh": 0.0,
                "distance_m": dist,
                "measurement_validity": "valid",
                "risk": 88.0,
                "level": "high",
                "box": [140, 90, 180, 170],
            },
            {
                "id": 202,
                "cls": "car",
                "conf": 0.89,
                "x": -3.2,
                "y": 14.0,
                "vx": 0.6,
                "vy": 5.0,
                "speed": 5.04,
                "speed_kmh": 18.1,
                "distance_m": 14.36,
                "measurement_validity": "valid",
                "risk": 42.0,
                "level": "medium",
                "box": [40, 100, 100, 160],
            },
        ]
        conflicts = [
            {
                "id_a": 0,
                "id_b": 101,
                "risk": 88.0,
                "level": "high",
                "ttc": round(dist / 13.0, 2),
                "distance": round(dist, 2),
                "delta_v_kmh": 46.8,
                "vru_involved": True,
                "confidence": 0.94,
                "uncertainty_m": 0.3,
            }
        ]
        return frame, conflicts


def test_m2_to_m3_camera_session_remote_gpu_and_circuit_breaker_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M2 -> M3: RemoteInferenceServer + Client -> CameraSession guidance/TTS -> shutdown trips fallback_local."""
    db_path = tmp_path / "m2_m3_session.sqlite"
    monkeypatch.setenv("TCA_DB_PATH", str(db_path))

    video_path = _write_synthetic_dashcam_video(tmp_path / "dashcam.mp4", num_frames=30, fps=20.0)

    engine = RemoteInferenceEngine(
        detector_factory=lambda **kw: _DashcamHazardDetectorStub(device="cuda:0", **kw),
        max_concurrent_streams=2,
        include_annotated_jpeg=True,
    )
    server, _ = create_remote_inference_server(
        host="127.0.0.1",
        port=0,
        api_token=TEST_REMOTE_TOKEN,
        engine=engine,
    )
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    server_stopped = False

    def _stop_server() -> None:
        nonlocal server_stopped
        if not server_stopped:
            server_stopped = True
            server.shutdown()
            server.server_close()
            srv_thread.join(timeout=2.0)

    client = RemoteInferenceClient(
        f"http://127.0.0.1:{port}",
        api_token=TEST_REMOTE_TOKEN,
        timeout_s=0.6,
        max_inflight=2,
        failure_threshold=2,
        recovery_timeout_s=30.0,
    )
    local_factory_calls = 0

    def _local_fallback_factory(**kw: Any) -> _DashcamHazardDetectorStub:
        nonlocal local_factory_calls
        local_factory_calls += 1
        return _DashcamHazardDetectorStub(device="cpu", **kw)

    session = CameraSession(
        "dashcam_m2_m3",
        source=str(video_path),
        source_type="file",
        mode="fast",
        loop_file=True,
        detector_factory=_local_fallback_factory,
        remote_client=client,
        tts_preset="Balanced",
        tts_enabled=True,
        persist=False,
    )

    try:
        session.start()

        # Phase 1: Remote GPU inference drives M3 directional alerts, guidance, and TTS events
        remote_snap: dict[str, Any] | None = None
        remote_tts_seen: list[dict[str, Any]] = []
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            snap = session.snapshot()
            if snap.get("tts_events"):
                remote_tts_seen.extend(snap["tts_events"])
            if (
                snap.get("inference_backend") == "remote_gpu"
                and int(snap.get("frame", 0)) >= 2
                and len(snap.get("directional_alerts") or []) >= 1
                and remote_tts_seen
            ):
                remote_snap = snap
                break
            time.sleep(0.05)

        assert remote_snap is not None, f"Timed out waiting for remote_gpu snapshot; last={session.snapshot()}"
        assert remote_snap["inference_backend"] == "remote_gpu"
        assert remote_snap["remote_circuit_state"] == "closed"
        assert remote_snap["guidance"]["highest_severity"] in ("urgent", "critical")
        assert remote_snap["guidance"]["action"] in ("slow_down", "brake_now")
        assert len(remote_snap["directional_alerts"]) >= 1
        assert len(remote_tts_seen) >= 1
        assert local_factory_calls == 0

        # Phase 2: Stop remote server -> circuit breaker trips to open & CameraSession falls back locally
        _stop_server()

        fallback_snap: dict[str, Any] | None = None
        fallback_tts_seen: list[dict[str, Any]] = []
        frame_at_shutdown = int(remote_snap["frame"])
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            snap = session.snapshot()
            if snap.get("inference_backend") == "fallback_local":
                if snap.get("tts_events"):
                    fallback_tts_seen.extend(snap["tts_events"])
                if (
                    snap.get("remote_circuit_state") == "open"
                    and int(snap.get("frame", 0)) > frame_at_shutdown
                    and len(snap.get("directional_alerts") or []) >= 1
                    and (fallback_tts_seen or int((snap.get("tts_stats") or {}).get("spoken_count", 0)) >= 1)
                ):
                    fallback_snap = snap
                    break
            time.sleep(0.05)

        assert fallback_snap is not None, f"Timed out waiting for fallback_local; last={session.snapshot()}"
        assert fallback_snap["state"] != "failed"
        assert fallback_snap["inference_backend"] == "fallback_local"
        assert fallback_snap["remote_circuit_state"] == "open"
        assert local_factory_calls == 1
        assert fallback_snap["guidance"]["highest_severity"] in ("urgent", "critical")
        assert len(fallback_snap["directional_alerts"]) >= 1
        assert len(fallback_tts_seen) >= 1 or fallback_snap["tts_stats"]["spoken_count"] >= 1
    finally:
        session.stop()
        client.close()
        _stop_server()


def test_m1_corpus_adapters_and_m4_fast_ops_polars_pipeline(tmp_path: Path) -> None:
    """M1 + M4: corpus_adapters -> build_pairs/ttc_obb_2d/add_features/add_future_label + polars_accel."""
    # 1. M1 corpus adapters: build converging AV2 + Waymo trajectories
    steps = np.arange(35)
    av2_raw = pd.DataFrame({
        "scenario_id": ["xing_01"] * 70,
        "city": ["austin"] * 70,
        "track_id": ["veh_1"] * 35 + ["ped_2"] * 35,
        "timestep": np.concatenate([steps, steps]),
        "position_x": np.concatenate([steps * 1.1, 32.0 - steps * 0.15]),
        "position_y": np.concatenate([np.zeros(35), 4.0 - steps * 0.12]),
        "object_type": ["vehicle"] * 35 + ["pedestrian"] * 35,
    })
    av2_traj, av2_sid = adapt_av2_scenario(av2_raw)
    assert list(av2_traj.columns) == TRAJ_COLUMNS
    validate_trajectories(av2_traj)

    w_steps = np.arange(30)
    waymo_raw = pd.DataFrame({
        "run_segment": ["hw_09"] * 60,
        "object_id": ["car_a"] * 30 + ["cyc_b"] * 30,
        "timestamp_micros": np.concatenate([w_steps * 100_000, w_steps * 100_000]),
        "center_x": np.concatenate([w_steps * 1.4, 34.0 + w_steps * 0.2]),
        "center_y": np.concatenate([np.zeros(30), np.full(30, 0.3)]),
        "object_type": ["car"] * 30 + ["cyclist"] * 30,
    })
    waymo_traj, waymo_sid = adapt_waymo_motion(waymo_raw)
    assert list(waymo_traj.columns) == TRAJ_COLUMNS
    validate_trajectories(waymo_traj)

    tr_s, va_s, te_s = assign_corpus_disjoint_splits([av2_sid, waymo_sid], val_frac=0.5, test_frac=0.0)
    assert len(set(tr_s) & set(va_s)) == 0
    assert set(tr_s) | set(va_s) | set(te_s) == {av2_sid, waymo_sid}

    traj_all = pd.concat([av2_traj, waymo_traj], ignore_index=True)

    # 2. M4 fast_ops-wired build_pairs & ttc_obb_2d verification
    pair_df = pairs.build_pairs(traj_all, max_dist=50.0, radius=2.5)
    assert not pair_df.empty
    assert {"scene_id", "pair_id", "frame", "t", "distance", "ttc", "ttc_2d", "ttc_obb", "mttc", "drac"} <= set(
        pair_df.columns
    )

    # Direct ttc_obb_2d call matches fast_ops-computed ttc_obb column on adapted trajectories
    la_vec, wa_vec = fast_ops.map_class_dimensions(pair_df["cls_a"].to_numpy())
    lb_vec, wb_vec = fast_ops.map_class_dimensions(pair_df["cls_b"].to_numpy())
    dvx = pair_df["vx_b"].to_numpy() - pair_df["vx_a"].to_numpy()
    dvy = pair_df["vy_b"].to_numpy() - pair_df["vy_a"].to_numpy()
    recomputed_obb = ttc.ttc_obb_2d(
        pair_df["dx"].to_numpy(),
        pair_df["dy"].to_numpy(),
        dvx,
        dvy,
        pair_df["heading_a"].to_numpy(),
        pair_df["heading_b"].to_numpy(),
        len_a=la_vec,
        wid_a=wa_vec,
        len_b=lb_vec,
        wid_b=wb_vec,
    )
    stored_obb = pair_df["ttc_obb"].to_numpy()
    assert np.array_equal(np.isinf(recomputed_obb), np.isinf(stored_obb))
    fin_mask = np.isfinite(stored_obb)
    if np.any(fin_mask):
        assert np.allclose(recomputed_obb[fin_mask], stored_obb[fin_mask], atol=1e-6)

    # 3. M4 add_features + polars_accel extended feature parity & finite outputs
    feat_df = add_features(pair_df, zone_mode="kinematic_proxy")
    pl_feat_df = polars_accel.ensure_extended_features_polars(pair_df, EXTENDED_FEATURES, copy=True)
    ref_feat_df = ensure_feature_columns(pair_df, EXTENDED_FEATURES, copy=True)

    assert set(EXTENDED_FEATURES) <= set(feat_df.columns)
    assert set(EXTENDED_FEATURES) <= set(pl_feat_df.columns)
    for col in EXTENDED_FEATURES:
        arr_feat = feat_df[col].to_numpy(dtype=np.float64)
        arr_pl = pl_feat_df[col].to_numpy(dtype=np.float64)
        arr_ref = ref_feat_df[col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(arr_feat)), f"Non-finite values in add_features[{col}]"
        assert np.all(np.isfinite(arr_pl)), f"Non-finite values in polars_accel[{col}]"
        assert np.allclose(arr_pl, arr_ref, atol=1e-6), f"Polars vs NumPy parity mismatch on {col}"

    # Verify VRU flag propagated from M1 corpus adapter classes
    assert (feat_df.loc[feat_df["scene_id"] == av2_sid, "vru_involved"] == 1).all()
    assert (feat_df.loc[feat_df["scene_id"] == waymo_sid, "vru_involved"] == 1).all()

    # 4. M4 add_future_label + Polars Parquet corpus cache/scan/summary
    labeled_df = add_future_label(feat_df, horizon_s=2.0, hz=10.0, ttc_threshold=1.5)
    assert {"future_min_ttc", "label"} <= set(labeled_df.columns)
    assert set(labeled_df["label"].unique()).issubset({0, 1})
    assert int(labeled_df["label"].sum()) > 0

    scene_parquets: list[Path] = []
    for sid, grp in labeled_df.groupby("scene_id", sort=True):
        pq = tmp_path / f"{sid}.parquet"
        grp.to_parquet(pq, index=False)
        scene_parquets.append(pq)

    cached_pq = polars_accel.cache_feature_corpus(scene_parquets, tmp_path / "cached_corpus.parquet")
    assert cached_pq.is_file()
    summary = polars_accel.summarize_scenes_corpus(cached_pq)
    assert set(summary["scene_id"]) == {av2_sid, waymo_sid}
    assert int(summary["row_count"].sum()) == len(labeled_df)
    assert int(summary["positive_count"].sum()) == int(labeled_df["label"].sum())

    filtered = polars_accel.scan_and_filter_corpus(
        cached_pq,
        scene_ids=[av2_sid],
        columns=["scene_id", "frame", "ttc", "label", *EXTENDED_FEATURES],
    )
    assert not filtered.empty
    assert set(filtered["scene_id"].unique()) == {av2_sid}
    assert json.loads(json.dumps({"ok": True, "rows": len(filtered)}))["rows"] == len(filtered)
