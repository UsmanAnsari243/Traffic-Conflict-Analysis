"""Flags a conflict when TTC or PET falls below the thresholds in configs/risk.yaml."""
import pandas as pd


def ttc_baseline(pairs: pd.DataFrame, ttc_threshold_s: float = 1.5) -> pd.Series:
    """Per pair-timestep prediction: 1 when the current TTC is already below the threshold."""
    return (pairs["ttc"] < ttc_threshold_s).astype(int)


def ttc_pet_event_baseline(events: pd.DataFrame, ttc_threshold_s: float = 1.5,
                           pet_threshold_s: float = 1.0) -> pd.Series:
    """Per event: conflict when min TTC or PET is below its threshold (needs a 'pet' column)."""
    pet = events["pet"] if "pet" in events else float("inf")
    return ((events["min_ttc"] < ttc_threshold_s) | (pet < pet_threshold_s)).astype(int)
