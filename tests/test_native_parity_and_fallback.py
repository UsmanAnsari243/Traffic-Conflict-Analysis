"""Parity (<= 1e-6 vs pure-Python references) and forced-ImportError fallback tests for M4."""
from __future__ import annotations

import builtins
import importlib
import sys
import types

import numpy as np
import pandas as pd

from traffic_conflict.compute import polars_accel
from traffic_conflict.metrics import fast_ops, pairs, ttc
from traffic_conflict.risk import features


def _sample_vectors(n: int = 400, seed: int = 2026) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    dx = rng.uniform(-25.0, 25.0, n)
    dy = rng.uniform(-12.0, 12.0, n)
    dvx = rng.uniform(-14.0, 14.0, n)
    dvy = rng.uniform(-6.0, 6.0, n)
    # Inject overlap, zero-velocity, and far-pass edge cases
    dx[:4] = [0.5, 1.8, 0.0, 12.0]
    dy[:4] = [0.2, 0.0, 0.0, 4.0]
    dvx[:4] = [0.0, 2.0, -5.0, 0.0]
    dvy[:4] = [0.0, 0.0, 0.0, 0.0]
    ha = rng.uniform(-np.pi, np.pi, n)
    hb = rng.uniform(-np.pi, np.pi, n)
    dist = np.hypot(dx, dy)
    closing = -(dx * dvx + dy * dvy) / np.maximum(dist, 0.1)
    rel_acc = rng.uniform(-4.0, 4.0, n)
    rel_acc[:3] = [0.0, 1e-5, -2.5]
    miss = rng.uniform(0.0, 7.0, n)
    tc = rng.uniform(0.0, 6.0, n)
    sig = rng.uniform(0.1, 3.0, n)
    sep = rng.random(n) < 0.1
    return {
        "dx": dx,
        "dy": dy,
        "dvx": dvx,
        "dvy": dvy,
        "ha": ha,
        "hb": hb,
        "dist": dist,
        "closing": closing,
        "rel_acc": rel_acc,
        "miss": miss,
        "tc": tc,
        "sig": sig,
        "sep": sep,
    }


def _assert_close_with_inf(actual: np.ndarray, ref: list[float] | np.ndarray, tol: float = 1e-6) -> None:
    act = np.asarray(actual, dtype=np.float64)
    exp = np.asarray(ref, dtype=np.float64)
    assert np.array_equal(np.isinf(act), np.isinf(exp)), "inf mask mismatch"
    fin = np.isfinite(act)
    if np.any(fin):
        max_diff = float(np.max(np.abs(act[fin] - exp[fin])))
        assert max_diff <= tol, f"max diff {max_diff} > {tol}"


def test_ssm_kernels_match_pure_python_references_within_1e_6():
    v = _sample_vectors(500)
    la = np.full(500, 4.5)
    wa = np.full(500, 1.8)
    lb = np.full(500, 7.5)
    wb = np.full(500, 2.2)

    t2d = ttc.ttc_2d(v["dx"], v["dy"], v["dvx"], v["dvy"], radius=2.5)
    t2d_ref = fast_ops.ref_ttc_2d(v["dx"], v["dy"], v["dvx"], v["dvy"], radius=2.5)
    _assert_close_with_inf(t2d, t2d_ref, tol=1e-6)

    obb = ttc.ttc_obb_2d(
        v["dx"], v["dy"], v["dvx"], v["dvy"], v["ha"], v["hb"],
        len_a=la, wid_a=wa, len_b=lb, wid_b=wb,
        dist_sigma_m=v["sig"], carriageway_separated=v["sep"],
    )
    obb_ref = fast_ops.ref_ttc_obb_2d(
        v["dx"], v["dy"], v["dvx"], v["dvy"], v["ha"], v["hb"],
        len_a=la, wid_a=wa, len_b=lb, wid_b=wb,
        dist_sigma_m=v["sig"], carriageway_separated=v["sep"],
    )
    _assert_close_with_inf(obb, obb_ref, tol=1e-6)

    mttc = ttc.mttc_2d(
        v["dist"], v["closing"], v["rel_acc"], t2d, v["miss"],
        radius=2.5, dist_sigma_m=v["sig"], carriageway_separated=v["sep"],
    )
    mttc_ref = fast_ops.ref_mttc_2d(
        v["dist"], v["closing"], v["rel_acc"], t2d, v["miss"],
        radius=2.5, dist_sigma_m=v["sig"], carriageway_separated=v["sep"],
    )
    _assert_close_with_inf(mttc, mttc_ref, tol=1e-6)

    drac = ttc.drac_2d(v["dist"], v["closing"], t2d, v["miss"], radius=2.5)
    drac_ref = fast_ops.ref_drac_2d(v["dist"], v["closing"], t2d, v["miss"], radius=2.5)
    _assert_close_with_inf(drac, drac_ref, tol=1e-6)

    psd = ttc.psd_2d_array(v["dist"], v["closing"], radius=2.5)
    psd_ref = fast_ops.ref_psd_2d(v["dist"], v["closing"], radius=2.5)
    _assert_close_with_inf(psd, psd_ref, tol=1e-6)

    prob = ttc.collision_probability_2d(t2d, v["miss"], v["tc"], v["closing"], radius=2.5)
    prob_ref = fast_ops.ref_collision_probability_2d(t2d, v["miss"], v["tc"], v["closing"], radius=2.5)
    _assert_close_with_inf(prob, prob_ref, tol=1e-6)


def test_future_min_ttc_matches_pure_python_reference():
    rng = np.random.default_rng(99)
    m = 600
    gid = np.repeat(np.arange(12, dtype=np.int32), 50)
    t_arr = np.tile(np.arange(50, dtype=np.float64) * 0.1, 12)
    ttc_arr = rng.uniform(0.2, 12.0, m)
    ttc_arr[rng.random(m) < 0.2] = np.inf

    actual = fast_ops.future_min_ttc_arrays(gid, t_arr, ttc_arr, n_steps=20, horizon_s=2.0)
    expected = fast_ops.ref_future_min_ttc(gid, t_arr, ttc_arr, n_steps=20, horizon_s=2.0)
    _assert_close_with_inf(actual, expected, tol=1e-6)


def test_future_min_ttc_mixed_nan_and_inf_matches_reference():
    gid = np.array([0, 0, 0, 1, 1], dtype=np.int32)
    t_arr = np.array([0.0, 0.1, 0.2, 0.0, 0.1], dtype=np.float64)
    ttc_arr = np.array([5.0, np.nan, 1.2, 3.0, np.inf], dtype=np.float64)

    actual = fast_ops.future_min_ttc_arrays(gid, t_arr, ttc_arr, n_steps=2, horizon_s=0.5)
    expected = fast_ops.ref_future_min_ttc(gid, t_arr, ttc_arr, n_steps=2, horizon_s=0.5)
    _assert_close_with_inf(actual, expected, tol=1e-6)
    assert not np.any(np.isnan(actual))

    rng = np.random.default_rng(123)
    m = 300
    gid_r = np.repeat(np.arange(10, dtype=np.int32), 30)
    t_r = np.tile(np.arange(30, dtype=np.float64) * 0.1, 10)
    ttc_r = rng.uniform(0.3, 10.0, m)
    mask = rng.random(m)
    ttc_r[mask < 0.15] = np.nan
    ttc_r[(mask >= 0.15) & (mask < 0.30)] = np.inf

    actual_r = fast_ops.future_min_ttc_arrays(gid_r, t_r, ttc_r, n_steps=15, horizon_s=1.5)
    expected_r = fast_ops.ref_future_min_ttc(gid_r, t_r, ttc_r, n_steps=15, horizon_s=1.5)
    _assert_close_with_inf(actual_r, expected_r, tol=1e-6)
    assert not np.any(np.isnan(actual_r))


def test_build_pairs_and_features_empty_and_single_frame_parity():
    empty_traj = pd.DataFrame(
        columns=["scene_id", "frame", "t", "track_id", "x", "y", "vx", "vy", "speed", "accel", "heading", "cls"]
    )
    empty_pairs = pairs.build_pairs(empty_traj)
    assert len(empty_pairs) == 0
    assert {"ttc", "ttc_obb", "mttc", "drac", "pair_id", "density"} <= set(empty_pairs.columns)

    # Single-frame unsorted track_id input must sort cleanly and match sorted input
    df_unsorted = pd.DataFrame(
        [
            {"scene_id": "s", "frame": 0, "t": 0.0, "track_id": 5, "cls": "car", "x": 10.0, "y": 0.0,
             "vx": 5.0, "vy": 0.0, "speed": 5.0, "accel": 0.0, "heading": 0.0},
            {"scene_id": "s", "frame": 0, "t": 0.0, "track_id": 2, "cls": "person", "x": 0.0, "y": 0.2,
             "vx": 12.0, "vy": 0.0, "speed": 12.0, "accel": -1.0, "heading": 0.0},
        ]
    )
    df_sorted = df_unsorted.sort_values("track_id").reset_index(drop=True)
    p1 = pairs.build_pairs(df_unsorted)
    p2 = pairs.build_pairs(df_sorted)
    assert len(p1) == 1 and len(p2) == 1
    assert p1.iloc[0]["pair_id"] == "2_5"
    assert np.isclose(p1.iloc[0]["ttc_obb"], p2.iloc[0]["ttc_obb"], atol=1e-9)

    f1 = features.add_features(p1)
    assert set(features.EXTENDED_FEATURES) <= set(f1.columns)
    assert float(f1.iloc[0]["dttc_dt"]) == 0.0
    assert int(f1.iloc[0]["vru_involved"]) == 1


def test_forced_import_error_tca_native_fallback_and_mock_dispatch(monkeypatch):
    real_import = builtins.__import__

    def _block_native(name, *args, **kwargs):
        if name == "tca_native":
            raise ImportError("forced missing tca_native for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "tca_native", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_native)
    reloaded = importlib.reload(fast_ops)
    try:
        assert reloaded.NATIVE_AVAILABLE is False
        assert reloaded.has_native_extension() is False
        out = reloaded.ttc_2d_vec([20.0, 10.0], [0.0, 0.0], [-10.0, 0.0], [0.0, 0.0], radius=2.5)
        assert np.allclose(out[:1], [1.75], atol=1e-6)
        assert np.isinf(out[1])

        # Verify optional tca_native dispatch hook when a native module is present
        called = {"ttc": False}
        fake_mod = types.ModuleType("tca_native")

        def _fake_ttc(dx, dy, dvx, dvy, rad):
            called["ttc"] = True
            return np.full(len(dx), 42.0, dtype=np.float64)

        fake_mod.ttc_2d = _fake_ttc  # type: ignore[attr-defined]
        monkeypatch.setattr(reloaded, "tca_native", fake_mod)
        assert reloaded.has_native_extension() is True
        dispatched = reloaded.ttc_2d_vec([20.0], [0.0], [-10.0], [0.0], radius=2.5)
        assert called["ttc"] is True
        assert np.allclose(dispatched, [42.0])
    finally:
        monkeypatch.undo()
        importlib.reload(fast_ops)


def test_polars_accel_parity_and_duckdb_polars_forced_fallback(tmp_path, monkeypatch):
    # Build two scene feature parquets
    rng = np.random.default_rng(17)
    paths = []
    raw_dfs = []
    for s_idx in range(2):
        sid = f"sc_{s_idx}"
        n = 40
        df = pd.DataFrame(
            {
                "scene_id": sid,
                "pair_id": ["1_2"] * 20 + ["3_4"] * 20,
                "frame": np.tile(np.arange(20), 2),
                "t": np.tile(np.arange(20) * 0.1, 2),
                "ttc": rng.uniform(0.5, 9.0, n),
                "ttc_obb": rng.uniform(0.5, 9.0, n),
                "distance": rng.uniform(2.0, 25.0, n),
                "closing_speed": rng.uniform(-2.0, 8.0, n),
                "lat": rng.normal(0.0, 1.5, n),
                "speed_a": rng.uniform(2.0, 12.0, n),
                "speed_b": rng.uniform(2.0, 12.0, n),
                "accel_a": rng.uniform(-2.0, 1.0, n),
                "accel_b": rng.uniform(-1.0, 1.0, n),
                "cls_a": ["car"] * n,
                "cls_b": ["person" if s_idx == 0 else "car"] * n,
                "heading_diff": rng.uniform(0.0, 40.0, n),
                "lateral_closing": rng.uniform(0.0, 1.0, n),
                "max_decel": rng.uniform(0.0, 2.0, n),
                "density": np.full(n, 2),
                "label": rng.integers(0, 2, n),
            }
        )
        p = tmp_path / f"{sid}.parquet"
        df.to_parquet(p, index=False)
        paths.append(p)
        raw_dfs.append(df)

    # 1. Polars path (also tests duckdb absent / prefer_duckdb=True fallback)
    scanned_pl = polars_accel.scan_and_filter_corpus(
        paths, scene_ids=["sc_0"], min_closing_speed=1.0, prefer_duckdb=True
    )
    summary_pl = polars_accel.summarize_scenes_corpus(paths, prefer_duckdb=True)
    cached_pl = polars_accel.cache_feature_corpus(paths, tmp_path / "cache_pl.parquet")
    assert cached_pl.is_file()

    # 2. Extended feature parity: Polars vs features.ensure_feature_columns
    combined = pd.concat(raw_dfs, ignore_index=True)
    feat_ref = features.ensure_feature_columns(combined, features.EXTENDED_FEATURES, copy=True)
    feat_pl = polars_accel.ensure_extended_features_polars(combined, features.EXTENDED_FEATURES, copy=True)
    for col in features.EXTENDED_FEATURES:
        assert np.allclose(
            feat_ref[col].to_numpy(dtype=np.float64),
            feat_pl[col].to_numpy(dtype=np.float64),
            atol=1e-6,
            equal_nan=True,
        ), f"feature mismatch on {col}"

    # 3. Forced ImportError / absent polars & duckdb -> clean pandas fallback
    real_import = builtins.__import__

    def _block_col_engines(name, *args, **kwargs):
        if name in ("polars", "duckdb"):
            raise ImportError(f"forced missing {name} for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "polars", raising=False)
    monkeypatch.delitem(sys.modules, "duckdb", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_col_engines)
    reloaded = importlib.reload(polars_accel)
    try:
        caps = reloaded.accel_capabilities()
        assert caps["polars_available"] is False
        assert caps["duckdb_available"] is False
        assert caps["active_backend"] == "pandas"

        scanned_pd = reloaded.scan_and_filter_corpus(
            paths, scene_ids=["sc_0"], min_closing_speed=1.0, prefer_duckdb=True
        )
        summary_pd = reloaded.summarize_scenes_corpus(paths, prefer_duckdb=True)
        cached_pd = reloaded.cache_feature_corpus(paths, tmp_path / "cache_pd.parquet")
        assert cached_pd.is_file()

        assert len(scanned_pl) == len(scanned_pd)
        assert np.allclose(
            scanned_pl.sort_values(["scene_id", "pair_id", "frame"])["ttc"].to_numpy(),
            scanned_pd.sort_values(["scene_id", "pair_id", "frame"])["ttc"].to_numpy(),
            atol=1e-6,
        )
        assert list(summary_pl["scene_id"]) == list(summary_pd["scene_id"])
        assert np.allclose(summary_pl["row_count"], summary_pd["row_count"])
        assert np.allclose(summary_pl["min_ttc"], summary_pd["min_ttc"], atol=1e-6)
        assert np.allclose(summary_pl["mean_distance"], summary_pd["mean_distance"], atol=1e-6)

        feat_fb = reloaded.ensure_extended_features_polars(combined, features.EXTENDED_FEATURES, copy=True)
        for col in features.EXTENDED_FEATURES:
            assert np.allclose(
                feat_ref[col].to_numpy(dtype=np.float64),
                feat_fb[col].to_numpy(dtype=np.float64),
                atol=1e-6,
                equal_nan=True,
            )
    finally:
        monkeypatch.undo()
        importlib.reload(polars_accel)


def test_polars_extended_features_nan_propagation_parity():
    df = pd.DataFrame(
        {
            "scene_id": ["s0"] * 6,
            "pair_id": ["1_2"] * 6,
            "frame": np.arange(6),
            "t": np.arange(6) * 0.1,
            "ttc": [2.0, np.nan, 4.0, 12.0, np.inf, 1.5],
            "ttc_obb": [2.2, 3.0, np.nan, 11.0, np.inf, 1.2],
            "distance": [10.0, 12.0, 8.0, 15.0, 20.0, 6.0],
            "closing_speed": [2.0, 1.0, 3.0, -0.5, 4.0, 5.0],
            "lat": [0.5, -1.2, np.nan, 0.0, 2.0, -0.3],
            "speed_a": [10.0, 8.0, np.nan, 5.0, 7.0, 9.0],
            "speed_b": [6.0, np.nan, 4.0, 9.0, 3.0, np.nan],
            "accel_a": [-1.0, 0.5, np.nan, -2.0, 0.0, 1.0],
            "accel_b": [0.2, np.nan, -1.5, -0.5, 0.3, np.nan],
            "cls_a": ["car"] * 6,
            "cls_b": ["person", "car", "bicycle", "car", "car", "motorcycle"],
            "heading_diff": [5.0, 10.0, 20.0, 30.0, 40.0, 50.0],
            "lateral_closing": [0.1, 0.2, 0.0, 0.3, 0.4, 0.5],
            "max_decel": [1.0, 0.0, 1.5, 2.0, 0.0, 0.0],
            "density": [2] * 6,
        }
    )

    feat_ref = features.ensure_feature_columns(df, features.EXTENDED_FEATURES, copy=True)
    feat_pl = polars_accel.ensure_extended_features_polars(df, features.EXTENDED_FEATURES, copy=True)

    for col in ("speed_max", "accel_min", "ttc_capped", "ttc_obb_capped", "abs_lat", "drac", "psd"):
        ref_arr = feat_ref[col].to_numpy(dtype=np.float64)
        pl_arr = feat_pl[col].to_numpy(dtype=np.float64)
        assert np.array_equal(np.isnan(pl_arr), np.isnan(ref_arr)), f"NaN mask mismatch on {col}"
        assert np.allclose(pl_arr, ref_arr, atol=1e-6, equal_nan=True), f"value mismatch on {col}"

    # Explicitly verify NaN propagation in speed_b and accel_b
    assert np.array_equal(np.isnan(feat_pl["speed_max"].to_numpy()), np.array([False, True, True, False, False, True]))
    assert np.array_equal(np.isnan(feat_pl["accel_min"].to_numpy()), np.array([False, True, True, False, False, True]))
