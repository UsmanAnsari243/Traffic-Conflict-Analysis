"""The tail statistics: checked against data whose true distribution is known."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import genpareto

from traffic_conflict.risk.evt import evt_safety_summary, fit_tail

EXPOSURE = 3600.0


def _pairs(ttc, t=None, a=1, b=None, scene="s", drac=0.0):
    n = len(ttc)
    return pd.DataFrame({"scene_id": scene, "t": np.arange(n) * 10.0 if t is None else t,
                         "track_id_a": a, "track_id_b": np.arange(n) + 2 if b is None else b,
                         "ttc_2d": ttc, "drac": drac, "closing_speed": 5.0, "distance": 10.0})


def _ttc_from_known_tail(n=400, seed=1):
    # exceedance over the 3.5 s threshold drawn from GPD(shape -0.2, scale 1.0): endpoint 5 s
    exc = genpareto.rvs(-0.2, scale=1.0, size=4 * n, random_state=np.random.default_rng(seed))
    return 3.5 - exc[exc < 3.5][:n]


def test_the_crash_probability_of_a_known_tail_is_recovered():
    out = evt_safety_summary(_pairs(_ttc_from_known_tail()), duration_s=4000.0)
    truth = float(genpareto.sf(3.5, -0.2, scale=1.0) )          # P(TTC < 0) per exceedance = 0.00243
    assert out["evt_method"] == "pot_gpd"
    assert out["ttc_tail"]["shape"] == pytest.approx(-0.2, abs=0.08)
    assert out["ttc_tail"]["scale"] == pytest.approx(1.0, abs=0.12)
    assert out["crash_prob_gpd"] < 8 * truth
    assert out["ks_p_value"] >= 0.05


def test_without_a_fit_there_is_no_crash_probability():
    pairs = _pairs([0.0, 0.0])                                   # two overlapping boxes and nothing else
    out = evt_safety_summary(pairs, duration_s=20.0)
    assert out["crash_prob_gpd"] is None and out["severe_tail_rate_per_hr"] is None
    assert out["evt_method"] == "not_estimable" and "fewer than 8" in out["evt_warning"]


def test_exposure_is_the_length_of_the_video_not_of_the_interactions():
    pairs = _pairs(_ttc_from_known_tail(40))
    short, long = (evt_safety_summary(pairs, duration_s=d) for d in (600.0, 6000.0))
    assert short["severe_tail_rate_per_hr"] == pytest.approx(10 * long["severe_tail_rate_per_hr"], rel=0.02)


def test_one_pair_with_ten_separate_excursions_gives_ten_exceedances():
    t = np.arange(600) * 0.1
    ttc = np.full(600, 8.0)                                     # seen throughout, above the threshold
    for k in range(10):
        ttc[60 * k:60 * k + 5] = 1.0 + 0.2 * k
    out = evt_safety_summary(_pairs(ttc, t=t, b=2), duration_s=60.0)
    assert out["gpd_samples"] == 10


def test_the_same_ids_in_two_scenes_are_two_pairs():
    both = pd.concat([_pairs([1.0], b=2, scene="x"), _pairs([1.0], b=2, scene="y")], ignore_index=True)
    assert evt_safety_summary(both, duration_s=60.0)["gpd_samples"] == 2


def test_a_shape_that_cannot_be_estimated_reliably_is_refused():
    tail = fit_tail(np.linspace(0.1, 3.0, 40))                  # evenly spread: the likelihood runs to shape -1
    assert tail["reason"] and "shape" in tail["reason"]
