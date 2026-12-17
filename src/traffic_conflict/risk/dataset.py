"""Per-scene feature tables on disk (small, float32), so training never needs every scene in memory at once."""
import pandas as pd

from ..metrics.pairs import build_pairs
from ..utils.config import default_path
from .features import (
    EXTENDED_FEATURES,
    add_features,
    add_future_label,
    ensure_feature_columns,
)
from .ground_truth import add_ssm_label

FEATURE_DIR = default_path("features", "data/processed/features/scenes")
META = ["scene_id", "pair_id", "track_id_a", "track_id_b", "frame", "t", "ttc", "future_min_ttc",
        "label", "label_ssm", "lane_change"]


def build_scene_features(traj: pd.DataFrame, zone=None, gt: pd.DataFrame | None = None) -> pd.DataFrame:
    """Trajectories of one scene -> one labelled row per vehicle pair per 0.1 s (only what models need)."""
    pairs = build_pairs(traj)
    feats = add_features(pairs, zone)
    del pairs
    labeled = add_future_label(feats)
    del feats
    f = add_ssm_label(labeled, gt)
    del labeled
    if "lane_change" not in f:
        f["lane_change"] = 0.0
    f = f[META + EXTENDED_FEATURES].copy()
    for col in f.select_dtypes("float64").columns:
        f[col] = f[col].astype("float32")
    return f


def save_scene(scene: str, f: pd.DataFrame):
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    f.to_parquet(FEATURE_DIR / f"{scene}.parquet", index=False)


def load_features(scenes: list[str], feature_dir=None) -> pd.DataFrame:
    from pathlib import Path
    root = Path(feature_dir) if feature_dir is not None else FEATURE_DIR
    # filled file by file: after a concat an old file's missing columns exist but are empty, and would stay so
    parts = [ensure_feature_columns(pd.read_parquet(root / f"{s}.parquet"), EXTENDED_FEATURES, copy=False)
             for s in scenes if (root / f"{s}.parquet").exists()]
    if not parts:
        raise FileNotFoundError(f"no feature files for {scenes[:3]}... in {FEATURE_DIR}; run scripts/build_dataset.py")
    return pd.concat(parts, ignore_index=True)
