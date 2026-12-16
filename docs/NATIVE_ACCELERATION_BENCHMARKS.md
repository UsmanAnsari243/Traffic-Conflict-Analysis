# Native & Tier-1 Acceleration Benchmarks (Milestone M4 — R4)

## 1. Environment & Toolchain Inventory

Measured on the local development host:
- **OS / CPU**: Windows 11 (`12th Gen Intel(R) Core(TM) i7-1255U`, 10 cores / 12 threads, 7.75 GB RAM)
- **Primary Runtime**: Python `3.11.18` (`.venv-py311`)
- **Tier-1 Pre-Built Native Engines**:
  - `numpy 2.4.6` (C/SIMD vectorized array kernels in `src/traffic_conflict/metrics/fast_ops.py`)
  - `polars 2.2.0` (Rust-backed Arrow streaming query engine in `src/traffic_conflict/compute/polars_accel.py`)
  - `onnxruntime 1.32.0`, `ultralytics 8.4.223`, `lap 0.5.14`
- **Optional Toolchains (Verified Absent on This Host)**:
  - `rustc`: `False`
  - `cargo`: `False`
  - `maturin`: `False`
  - `tca_native` (optional PyO3 extension): `None` (clean `ImportError` fallback active)
  - `duckdb`: `None` (clean Polars/pandas fallback active)

---

## 2. Profiling-First Findings (`scripts/profile_hotpaths.py`)

### 2.1 Baseline Bottleneck Diagnosis (Before Optimization)
Running `scripts/profile_hotpaths.py` prior to wiring `fast_ops.py` revealed:
- **Real staged trajectory CSV** (`data/processed/trajectories/after_intervention_s1.csv`, 15,000 rows -> 7,557 pair rows):
  - `live_postproc_150f_s`: **8.28094 s** (`97.6%` of pipeline, **55.2 ms/frame**)
  - `build_pairs_s`: **0.17820 s**
  - `add_features_s`: **0.02010 s**
  - `add_future_label_s`: **0.00889 s**
- **Synthetic multi-scene workload** (`6 scenes x 150 frames x 30 vehicles = 27,000 rows` -> 94,984 pair rows):
  - `live_postproc_150f_s`: **16.76267 s** (`94.7%` of pipeline)
  - `build_pairs_s`: **0.68241 s**
  - `add_features_s`: **0.15635 s**
  - `add_future_label_s`: **0.10471 s**
- **cProfile Root Causes**:
  1. Per-column pandas `Series` arithmetic and 25+ incremental `df[col] = ...` mutations inside `metrics/pairs.py:build_pairs` and `risk/features.py:add_features` (`construction.py:sanitize_array`, `series.py:__init__`, `generic.py:__finalize__`, `base.py:_arith_method`).
  2. Pandas 3.x `ArrowStringArray` / `StringArray` boxing and iteration (`string_arrow.py:_from_sequence`, `array.py:__iter__`) in `cls` dimension lookup, `vru_involved`, `groupby(["scene_id", "frame"]).transform("size")`, and `pair_id` string concatenation.
  3. Redundant trigonometric, `hypot`, and array-negation passes across the two frames of `ttc_obb_2d`.

### 2.2 After Tier-1 Optimization (`fast_ops.py` + `polars_accel.py`)
After refactoring `metrics/ttc.py`, `metrics/pairs.py`, and `risk/features.py` to dispatch contiguous NumPy array kernels through `src/traffic_conflict/metrics/fast_ops.py` (with single-shot DataFrame assembly and `pd.factorize` class lookup):
- **Real staged trajectory CSV** (`after_intervention_s1.csv`, 15,000 rows):
  - `live_postproc_150f_s`: **0.51647 s** (`3.44 ms/frame`) — **16.0x faster** than baseline (`8.28 s -> 0.52 s`)
  - `build_pairs_s`: **0.08149 s** — **2.19x faster** (`0.178 s -> 0.081 s`)
- **Synthetic 27,000-row workload**:
  - `live_postproc_150f_s`: **4.11502 s** — **4.07x faster** than baseline (`16.76 s -> 4.12 s`)
  - `build_pairs_s`: **0.34489 s** — **1.98x faster** (`0.682 s -> 0.345 s`)

---

## 3. Reproducible Before-vs-After Benchmarks (`scripts/benchmark_native.py`)

Measured with `.venv-py311\Scripts\python.exe scripts/benchmark_native.py --n-vec 50000 --repeats 3` (median of 3 runs after 1 warmup):

| Benchmark | Before (Engine) | Before (ms) | After (Engine) | After (ms) | Speedup |
|---|---|---:|---|---:|---:|
| `ttc_2d` (50,000 pairs) | Pure-Python loop | 30.56 | `fast_ops` (NumPy) | 1.95 | **15.67x** |
| `ttc_obb_2d` (50,000 pairs) | Pure-Python loop | 211.34 | `fast_ops` (NumPy) | 19.37 | **10.91x** |
| `mttc_2d` (50,000 pairs) | Pure-Python loop | 26.07 | `fast_ops` (NumPy) | 2.51 | **10.38x** |
| `drac_2d` (50,000 pairs) | Pure-Python loop | 13.51 | `fast_ops` (NumPy) | 0.26 | **52.46x** |
| `psd_2d` (50,000 pairs) | Pure-Python loop | 44.38 | `fast_ops` (NumPy) | 0.31 | **143.81x** |
| `collision_prob` (50,000 pairs) | Pure-Python loop | 38.28 | `fast_ops` (NumPy) | 1.33 | **28.73x** |
| `future_min_ttc` (50,000 rows) | Pure-Python loop | 148.28 | `fast_ops` (NumPy) | 4.24 | **34.94x** |
| `corpus scan+filter` (28,426 rows) | `pandas.read_parquet` | 72.17 | `polars_accel` (Polars) | 6.71 | **10.75x** |
| `corpus scene summary` (28,426 rows) | `pandas.groupby` | 80.40 | `polars_accel` (Polars) | 7.78 | **10.34x** |
| `corpus streaming cache` (28,426 rows) | — | — | `polars_accel` (`sink_parquet`) | 10.86 | — |
| `extended features` (28,426 pairs) | `features.add_features` | 62.33 | `polars_accel` (Polars) | 61.18 | **1.02x** |

Live 150-frame `build_pairs + add_features` (20 objects/frame): **1257.56 ms** (**8.38 ms/frame**).

---

## 4. Conditional Rust (`rust/tca_native`) Gate Decision

Per SPEC §5, a `PyO3`/`maturin` Rust crate (`rust/tca_native/`) is built and enabled **only when both**:
1. `rustc` + `maturin` are installed in the build environment, **and**
2. Profiling demonstrates a remaining numeric hotspot consuming `>= 15%` of CPU stage time with a projected `>= 2.0x` speedup over vectorized NumPy/Polars.

**Gate Verdict: NOT TRIGGERED (Tier-1 NumPy + Polars Sufficient)**
- **Toolchain check**: `rustc`, `cargo`, and `maturin` are not installed on this Windows host (`rust_build_eligible = False`).
- **Hotspot check**: After moving pairwise geometry and SSM math into contiguous NumPy (`fast_ops.py`) and Parquet corpus scans/aggregations into Polars (`polars_accel.py`), the largest remaining numeric kernel (`ttc_obb_2d_vec`) accounts for only **`4.1%`** of `cProfile` time on real trajectory data (`19.37 ms` for 50,000 pairs), well below the `15%` threshold. Live per-frame post-processing already runs in `3.44–8.38 ms/frame`, meeting real-time FPS budgets without custom compiled Rust extensions.
- **Forward compatibility**: `src/traffic_conflict/metrics/fast_ops.py` retains clean `try: import tca_native ... except ImportError:` dispatch hooks for `ttc_2d`, `ttc_obb_2d`, `drac_2d`, `psd_2d`, and `future_min_ttc` so an optional compiled wheel can be plugged in on Linux/Colab hosts without changing any public Python interfaces.

---

## 5. Reproduction Commands

```powershell
.venv-py311\Scripts\python.exe scripts/profile_hotpaths.py --real-csv data/processed/trajectories/after_intervention_s1.csv
.venv-py311\Scripts\python.exe scripts/profile_hotpaths.py --scenes 6 --frames 150 --vehicles 30
.venv-py311\Scripts\python.exe scripts/benchmark_native.py --n-vec 50000 --repeats 3
.venv-py311\Scripts\python.exe -m pytest tests/test_native_parity_and_fallback.py -q -p no:cacheprovider
```
