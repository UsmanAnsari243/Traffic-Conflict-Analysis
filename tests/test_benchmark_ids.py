"""N-A2-6: a dataset's track 0 is not the host vehicle."""

import pandas as pd
import pytest

from traffic_conflict.trajectory.benchmark_adapter import (
    adapt_ind_highd,
    adapt_interaction,
)


@pytest.mark.parametrize("adapt, frame_col", [(adapt_ind_highd, "frame"), (adapt_interaction, "frame_id")])
def test_a_benchmark_track_numbered_zero_is_not_the_host_vehicle(adapt, frame_col):
    rows = [{frame_col: f, "trackId": tid, "xCenter": f * 0.4, "yCenter": 3.0 * tid, "x": f * 0.4, "y": 3.0 * tid}
            for tid in (0, 1) for f in range(50)]
    df = pd.DataFrame(rows)
    df = df.drop(columns=["x", "y"]) if adapt is adapt_ind_highd else df.drop(columns=["xCenter", "yCenter"])
    out = adapt(df)
    assert sorted(out.track_id.unique()) == [1, 2]
