"""Polars streaming/vectorized corpus & feature acceleration with optional DuckDB and pandas fallback.

Tier-1 acceleration engine for multi-hundred-GB Parquet corpus scans, scene-level
aggregations, feature caching, and extended feature materialization.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..metrics.fast_ops import compute_pair_slopes_arrays, is_vru_mask, psd_2d_vec
from ..metrics.ttc import COMFORTABLE_DECEL_MPS2

try:
    import polars as pl  # type: ignore[import-not-found]
except ImportError:
    pl = None  # type: ignore[assignment]

try:
    import duckdb  # type: ignore[import-not-found]
except ImportError:
    duckdb = None  # type: ignore[assignment]

POLARS_AVAILABLE: bool = pl is not None
DUCKDB_AVAILABLE: bool = duckdb is not None


def accel_capabilities() -> dict[str, Any]:
    """Return available columnar/SQL acceleration backends and active default engine."""
    has_pl = pl is not None
    has_ddb = duckdb is not None
    return {
        "polars_available": has_pl,
        "polars_version": getattr(pl, "__version__", None) if has_pl else None,
        "duckdb_available": has_ddb,
        "duckdb_version": getattr(duckdb, "__version__", None) if has_ddb else None,
        "active_backend": "polars" if has_pl else "pandas",
    }


def _normalize_parquet_paths(parquet_paths: str | Path | Sequence[str | Path]) -> list[str]:
    if isinstance(parquet_paths, (str, Path)):
        p = Path(parquet_paths)
        if p.is_dir():
            return sorted(str(x) for x in p.glob("*.parquet") if x.is_file())
        return [str(p)]
    out: list[str] = []
    for item in parquet_paths:
        p = Path(item)
        if p.is_dir():
            out.extend(sorted(str(x) for x in p.glob("*.parquet") if x.is_file()))
        elif p.is_file():
            out.append(str(p))
    return out


def _collect_lazy(lf: Any, *, streaming: bool = True) -> Any:
    if streaming:
        try:
            return lf.collect(engine="streaming")
        except TypeError:
            try:
                return lf.collect(streaming=True)
            except TypeError:
                return lf.collect()
    return lf.collect()


def scan_and_filter_corpus(
    parquet_paths: str | Path | Sequence[str | Path],
    *,
    columns: Sequence[str] | None = None,
    scene_ids: Sequence[str] | None = None,
    min_closing_speed: float | None = None,
    max_ttc: float | None = None,
    streaming: bool = True,
    prefer_duckdb: bool = False,
) -> pd.DataFrame:
    """Scan Parquet files with projection/predicate pushdown via DuckDB -> Polars -> pandas."""
    paths = _normalize_parquet_paths(parquet_paths)
    if not paths:
        return pd.DataFrame(columns=list(columns) if columns else [])

    if prefer_duckdb and duckdb is not None:
        return _scan_with_duckdb(
            paths,
            columns=columns,
            scene_ids=scene_ids,
            min_closing_speed=min_closing_speed,
            max_ttc=max_ttc,
        )

    if pl is not None:
        lf = pl.scan_parquet(paths)
        schema_names = set(lf.collect_schema().names())
        if scene_ids is not None and "scene_id" in schema_names:
            lf = lf.filter(pl.col("scene_id").is_in([str(s) for s in scene_ids]))
        if min_closing_speed is not None and "closing_speed" in schema_names:
            lf = lf.filter(pl.col("closing_speed") >= float(min_closing_speed))
        if max_ttc is not None and "ttc" in schema_names:
            lf = lf.filter(pl.col("ttc") <= float(max_ttc))
        if columns is not None:
            keep = [c for c in columns if c in schema_names]
            if keep:
                lf = lf.select(keep)
        return _collect_lazy(lf, streaming=streaming).to_pandas()

    return _scan_with_pandas(
        paths,
        columns=columns,
        scene_ids=scene_ids,
        min_closing_speed=min_closing_speed,
        max_ttc=max_ttc,
    )


def _scan_with_duckdb(
    paths: list[str],
    *,
    columns: Sequence[str] | None,
    scene_ids: Sequence[str] | None,
    min_closing_speed: float | None,
    max_ttc: float | None,
) -> pd.DataFrame:
    assert duckdb is not None
    con = duckdb.connect(database=":memory:")
    try:
        cols_sql = ", ".join(f'"{c}"' for c in columns) if columns else "*"
        clauses: list[str] = []
        params: list[Any] = [paths]
        if scene_ids is not None:
            placeholders = ", ".join("?" for _ in scene_ids)
            clauses.append(f"scene_id IN ({placeholders})")
            params.extend(str(s) for s in scene_ids)
        if min_closing_speed is not None:
            clauses.append("closing_speed >= ?")
            params.append(float(min_closing_speed))
        if max_ttc is not None:
            clauses.append("ttc <= ?")
            params.append(float(max_ttc))
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT {cols_sql} FROM read_parquet(?){where_sql}"
        return con.execute(sql, params).df()
    finally:
        con.close()


def _scan_with_pandas(
    paths: list[str],
    *,
    columns: Sequence[str] | None,
    scene_ids: Sequence[str] | None,
    min_closing_speed: float | None,
    max_ttc: float | None,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    scene_set = {str(s) for s in scene_ids} if scene_ids is not None else None
    col_list = list(columns) if columns is not None else None
    for p in paths:
        df = pd.read_parquet(p, columns=col_list)
        if scene_set is not None and "scene_id" in df.columns:
            df = df[df["scene_id"].astype(str).isin(scene_set)]
        if min_closing_speed is not None and "closing_speed" in df.columns:
            df = df[df["closing_speed"] >= float(min_closing_speed)]
        if max_ttc is not None and "ttc" in df.columns:
            df = df[df["ttc"] <= float(max_ttc)]
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=col_list or [])
    return pd.concat(frames, ignore_index=True)


def summarize_scenes_corpus(
    parquet_paths: str | Path | Sequence[str | Path],
    *,
    streaming: bool = True,
    prefer_duckdb: bool = False,
) -> pd.DataFrame:
    """Aggregate per-scene corpus statistics using DuckDB (optional) -> Polars -> pandas."""
    paths = _normalize_parquet_paths(parquet_paths)
    empty_cols = ["scene_id", "row_count", "frame_count", "positive_count", "min_ttc", "mean_distance"]
    if not paths:
        return pd.DataFrame(columns=empty_cols)

    if prefer_duckdb and duckdb is not None:
        con = duckdb.connect(database=":memory:")
        try:
            sql = """
                SELECT
                    CAST(scene_id AS VARCHAR) AS scene_id,
                    COUNT(*)::BIGINT AS row_count,
                    COUNT(DISTINCT frame)::BIGINT AS frame_count,
                    COALESCE(SUM(CAST(label AS BIGINT)), 0)::BIGINT AS positive_count,
                    MIN(ttc) AS min_ttc,
                    AVG(distance) AS mean_distance
                FROM read_parquet(?)
                GROUP BY scene_id
                ORDER BY scene_id
            """
            return con.execute(sql, [paths]).df()
        finally:
            con.close()

    if pl is not None:
        lf = pl.scan_parquet(paths)
        schema_names = set(lf.collect_schema().names())
        aggs = [pl.len().cast(pl.Int64).alias("row_count")]
        if "frame" in schema_names:
            aggs.append(pl.col("frame").n_unique().cast(pl.Int64).alias("frame_count"))
        else:
            aggs.append(pl.lit(0, dtype=pl.Int64).alias("frame_count"))
        if "label" in schema_names:
            aggs.append(pl.col("label").cast(pl.Int64).sum().fill_null(0).alias("positive_count"))
        else:
            aggs.append(pl.lit(0, dtype=pl.Int64).alias("positive_count"))
        if "ttc" in schema_names:
            aggs.append(pl.col("ttc").min().cast(pl.Float64).alias("min_ttc"))
        else:
            aggs.append(pl.lit(np.inf, dtype=pl.Float64).alias("min_ttc"))
        if "distance" in schema_names:
            aggs.append(pl.col("distance").mean().cast(pl.Float64).alias("mean_distance"))
        else:
            aggs.append(pl.lit(0.0, dtype=pl.Float64).alias("mean_distance"))

        if "scene_id" in schema_names:
            out = lf.group_by("scene_id").agg(aggs).sort("scene_id")
            return _collect_lazy(out, streaming=streaming).to_pandas()
        return _collect_lazy(lf.select([pl.lit("unknown").alias("scene_id"), *aggs]), streaming=streaming).to_pandas()

    # Pandas fallback
    parts = [pd.read_parquet(p) for p in paths]
    full = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if full.empty or "scene_id" not in full.columns:
        return pd.DataFrame(columns=empty_cols)
    rows: list[dict[str, Any]] = []
    for sid, grp in full.groupby("scene_id", sort=True):
        rows.append(
            {
                "scene_id": str(sid),
                "row_count": len(grp),
                "frame_count": int(grp["frame"].nunique()) if "frame" in grp.columns else 0,
                "positive_count": int(grp["label"].sum()) if "label" in grp.columns else 0,
                "min_ttc": float(grp["ttc"].min()) if "ttc" in grp.columns else np.inf,
                "mean_distance": float(grp["distance"].mean()) if "distance" in grp.columns else 0.0,
            }
        )
    return pd.DataFrame(rows)


def cache_feature_corpus(
    parquet_paths: str | Path | Sequence[str | Path],
    out_parquet: str | Path,
    *,
    columns: Sequence[str] | None = None,
    sort_by: Sequence[str] | None = None,
    cast_float32: bool = True,
    streaming: bool = True,
) -> Path:
    """Combine and cache scene feature Parquet files into a single streaming-written Parquet artifact."""
    out_path = Path(out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paths = _normalize_parquet_paths(parquet_paths)
    if not paths:
        pd.DataFrame(columns=list(columns) if columns else []).to_parquet(out_path, index=False)
        return out_path

    if pl is not None:
        lf = pl.scan_parquet(paths)
        schema = lf.collect_schema()
        schema_names = set(schema.names())
        if columns is not None:
            keep = [c for c in columns if c in schema_names]
            if keep:
                lf = lf.select(keep)
                schema = lf.collect_schema()
        if cast_float32:
            f64_cols = [c for c, dt in schema.items() if dt == pl.Float64]
            if f64_cols:
                lf = lf.with_columns([pl.col(c).cast(pl.Float32) for c in f64_cols])
        if sort_by:
            sort_cols = [c for c in sort_by if c in set(lf.collect_schema().names())]
            if sort_cols:
                lf = lf.sort(sort_cols)
        if streaming and hasattr(lf, "sink_parquet"):
            try:
                lf.sink_parquet(str(out_path))
                return out_path
            except (RuntimeError, OSError, TypeError):
                # Some Polars query plans/engines cannot stream-sink directly; fall back to collect+write.
                pass
        _collect_lazy(lf, streaming=streaming).write_parquet(str(out_path))
        return out_path

    # Pandas fallback
    df = _scan_with_pandas(
        paths,
        columns=columns,
        scene_ids=None,
        min_closing_speed=None,
        max_ttc=None,
    )
    if sort_by and not df.empty:
        sort_cols = [c for c in sort_by if c in df.columns]
        if sort_cols:
            df = df.sort_values(sort_cols, kind="mergesort")
    if cast_float32 and not df.empty:
        for c in df.select_dtypes("float64").columns:
            df[c] = df[c].astype("float32")
    df.to_parquet(out_path, index=False)
    return out_path


def ensure_extended_features_polars(
    df: pd.DataFrame,
    cols: Sequence[str] | None = None,
    *,
    copy: bool = True,
) -> pd.DataFrame:
    """Compute missing extended feature columns via Polars expressions (or pandas/NumPy fallback)."""
    from ..risk.features import EXTENDED_FEATURES, ensure_feature_columns

    target = list(cols) if cols is not None else list(EXTENDED_FEATURES)
    if set(target) <= set(df.columns):
        return df

    if pl is None or df.empty:
        return ensure_feature_columns(df, target, copy=copy)

    # Polars accelerates vectorized columnar expressions while delegating exact slope/PSD math
    # to shared fast_ops kernels to guarantee <= 1e-6 parity with features.py.
    existing = set(df.columns)
    exprs: list[Any] = []
    if "ttc_capped" not in existing and "ttc_capped" in target:
        if "ttc" in existing:
            exprs.append(pl.col("ttc").clip(upper_bound=10.0).alias("ttc_capped"))
        else:
            exprs.append(pl.lit(10.0).alias("ttc_capped"))
    if "abs_lat" not in existing and "abs_lat" in target:
        if "lat" in existing:
            exprs.append(pl.col("lat").abs().alias("abs_lat"))
        else:
            exprs.append(pl.lit(0.0).alias("abs_lat"))
    if "speed_max" not in existing and "speed_max" in target:
        if {"speed_a", "speed_b"} <= existing:
            sa = pl.col("speed_a").cast(pl.Float64)
            sb = pl.col("speed_b").cast(pl.Float64)
            exprs.append(
                pl.when(sa.is_null() | sb.is_null() | sa.is_nan() | sb.is_nan())
                .then(pl.lit(float("nan"), dtype=pl.Float64))
                .otherwise(pl.max_horizontal(sa, sb))
                .alias("speed_max")
            )
        else:
            exprs.append(pl.lit(0.0).alias("speed_max"))
    if "in_zone" not in existing and "in_zone" in target:
        exprs.append(pl.lit(0).alias("in_zone"))
    if "ttc_obb_capped" not in existing and "ttc_obb_capped" in target:
        if "ttc_obb" in existing:
            exprs.append(pl.col("ttc_obb").clip(upper_bound=10.0).alias("ttc_obb_capped"))
        elif "ttc_capped" in existing:
            exprs.append(pl.col("ttc_capped").alias("ttc_obb_capped"))
        elif "ttc" in existing:
            exprs.append(pl.col("ttc").clip(upper_bound=10.0).alias("ttc_obb_capped"))
        else:
            exprs.append(pl.lit(10.0).alias("ttc_obb_capped"))
    if "accel_min" not in existing and "accel_min" in target:
        if {"accel_a", "accel_b"} <= existing:
            aa = pl.col("accel_a").cast(pl.Float64)
            ab = pl.col("accel_b").cast(pl.Float64)
            exprs.append(
                pl.when(aa.is_null() | ab.is_null() | aa.is_nan() | ab.is_nan())
                .then(pl.lit(float("nan"), dtype=pl.Float64))
                .otherwise(pl.min_horizontal(aa, ab))
                .alias("accel_min")
            )
        elif "max_decel" in existing:
            exprs.append((-pl.col("max_decel")).alias("accel_min"))
        else:
            exprs.append(pl.lit(0.0).alias("accel_min"))

    out = df.copy() if copy else df
    if exprs:
        pl_df = pl.from_pandas(out)
        pl_df = pl_df.with_columns(exprs)
        added = pl_df.select([e.meta.output_name() for e in exprs]).to_pandas()
        for col in added.columns:
            out[col] = added[col].to_numpy()

    # Remaining kernels (drac, psd, vru_involved, dttc_dt, closing_trend) share exact fast_ops math
    need_slopes = ("dttc_dt" not in out.columns and "dttc_dt" in target) or (
        "closing_trend" not in out.columns and "closing_trend" in target
    )
    if "drac" not in out.columns and "drac" in target:
        if {"closing_speed", "distance"} <= set(out.columns):
            rad = out["collision_radius"].to_numpy(dtype=np.float64) if "collision_radius" in out.columns else 2.5
            closing = out["closing_speed"].to_numpy(dtype=np.float64)
            d_eff = np.maximum(out["distance"].to_numpy(dtype=np.float64) - rad, 0.25)
            out["drac"] = np.where(closing > 0.2, (np.maximum(closing, 0.0) ** 2) / (2.0 * d_eff), 0.0)
        else:
            out["drac"] = 0.0
    if "psd" not in out.columns and "psd" in target:
        if {"closing_speed", "distance"} <= set(out.columns):
            rad = out["collision_radius"].to_numpy(dtype=np.float64) if "collision_radius" in out.columns else 2.5
            out["psd"] = psd_2d_vec(
                out["distance"].to_numpy(dtype=np.float64),
                out["closing_speed"].to_numpy(dtype=np.float64),
                radius=rad,
                decel_mps2=COMFORTABLE_DECEL_MPS2,
            )
        else:
            out["psd"] = 99.0
    if "vru_involved" not in out.columns and "vru_involved" in target:
        if {"cls_a", "cls_b"} <= set(out.columns):
            out["vru_involved"] = is_vru_mask(out["cls_a"].to_numpy(), out["cls_b"].to_numpy())
        else:
            out["vru_involved"] = 0
    elif "vru_involved" in out.columns:
        out["vru_involved"] = out["vru_involved"].astype(int)

    if need_slopes:
        if len(out) > 1 and {"scene_id", "pair_id"} <= set(out.columns) and ("t" in out.columns or "frame" in out.columns):
            t_vals = (
                out["t"].to_numpy(dtype=np.float64)
                if "t" in out.columns
                else out["frame"].to_numpy(dtype=np.float64) * 0.1
            )
            ttc_cap = out["ttc_capped"].to_numpy(dtype=np.float64) if "ttc_capped" in out.columns else None
            cs = out["closing_speed"].to_numpy(dtype=np.float64) if "closing_speed" in out.columns else None
            dttc_dt, closing_trend = compute_pair_slopes_arrays(
                out["scene_id"].to_numpy(),
                out["pair_id"].to_numpy(),
                t_vals,
                ttc_cap,
                cs,
            )
        else:
            dttc_dt = np.zeros(len(out), dtype=np.float64)
            closing_trend = np.zeros(len(out), dtype=np.float64)
        if "dttc_dt" not in out.columns:
            out["dttc_dt"] = dttc_dt
        if "closing_trend" not in out.columns:
            out["closing_trend"] = closing_trend

    for col in target:
        if col not in out.columns:
            out[col] = 0.0
    return out
