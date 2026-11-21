import numpy as np
import pandas as pd

from traffic_conflict.counterfactual.interventions import delay, slow_down
from traffic_conflict.explainability.explainer import RiskExplainer
from traffic_conflict.risk.features import FEATURES
from traffic_conflict.risk.scorer import MLScorer


def _traj(speed=10.0, n=50):
    t = np.arange(n) * 0.1
    return pd.DataFrame({"scene_id": "s", "frame": np.arange(n), "t": t, "track_id": 1,
                         "x": speed * t, "y": 0.0, "vx": speed, "vy": 0.0, "speed": speed,
                         "accel": 0.0, "heading": 0.0})


def test_slow_down_keeps_path_and_scales_speed():
    out = slow_down(_traj(), track_id=1, t0=1.0, factor=0.5)
    late = out[out.t >= 1.0]
    assert np.allclose(late.speed, 5.0) and np.allclose(late.y, 0.0)
    assert np.isclose(out.loc[out.t.round(1) == 3.0, "x"].item(), 20.0)   # 10 m + 0.5 * 2 s * 10 m/s


def test_delay_lags_the_vehicle_by_the_delay_without_an_instant_stop():
    out = delay(_traj(n=120), track_id=1, t0=1.0, seconds=1.0, ramp=4.0).set_index(_traj(n=120).t.round(1))
    # once the ease-off is over, it is exactly 1 s behind where it originally was (10 m at 10 m/s)
    assert np.isclose(out.loc[8.0, "x"], 10.0 * 8.0 - 10.0, atol=0.2)
    assert np.isclose(out.loc[9.0, "speed"], 10.0, atol=0.2)            # original speed restored
    assert out.speed.min() > 4.0 and out.accel.abs().max() < 4.0         # gentle: never stops, never harsh braking


def test_explainer_names_ttc_for_ttc_driven_risk():
    rng = np.random.default_rng(0)
    f = pd.DataFrame(rng.uniform(0, 10, (400, len(FEATURES))), columns=FEATURES)
    f["label"] = (f.ttc_capped < 2).astype(int)
    scorer = MLScorer().fit(f)
    ev = f[f.label == 1].head(3).copy()
    ev["event_id"] = ["e1", "e2", "e3"]
    ev["risk_peak"], ev["risk_level"], ev["conflict_type"] = 90.0, "high", "rear_end"
    out = RiskExplainer(scorer.model).explain(ev)
    assert (out.primary_factor == "ttc_capped").all()
    assert out.summary.str.startswith("High risk 90% (rear end): short time-to-collision").all()
