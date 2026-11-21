"""Per-scene feature tables on disk (small, float32), so training never needs every scene in memory at once."""
import pandas as pd

from ..metrics.pairs import build_pairs
from ..utils.config import ROOT
from .features import FEATURES, add_features, add_future_label
from .ground_truth import add_ssm_label

FEATURE_DIR = ROOT / "data" / "processed" / "features" / "scenes"
META = ["scene_id", "pair_id", "track_id_a", "track_id_b", "frame", "t", "ttc", "future_min_ttc",
        "label", "label_ssm", "lane_change"]


def build_scene_features(traj: pd.DataFrame, zone=None, gt: pd.DataFrame | None = None) -> pd.DataFrame:
    """Trajectories of one scene -> one labelled row per vehicle pair per 0.1 s (only what models need)."""
    f = add_future_label(add_features(build_pairs(traj), zone))
    f = add_ssm_label(f, gt)
    if "lane_change" not in f:
        f["lane_change"] = 0.0
    f = f[META + FEATURES].copy()
    num = f.select_dtypes("float64").columns
    f[num] = f[num].astype("float32")
    return f


def save_scene(scene: str, f: pd.DataFrame):
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    f.to_parquet(FEATURE_DIR / f"{scene}.parquet", index=False)


def load_features(scenes: list[str]) -> pd.DataFrame:
    parts = [pd.read_parquet(FEATURE_DIR / f"{s}.parquet") for s in scenes if (FEATURE_DIR / f"{s}.parquet").exists()]
    if not parts:
        raise FileNotFoundError(f"no feature files for {scenes[:3]}... in {FEATURE_DIR}; run scripts/build_dataset.py")
    return pd.concat(parts, ignore_index=True)
