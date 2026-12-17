import numpy as np
import pandas as pd

from fusion.geo import gps_gaps
from fusion.simulate import simulate


def test_detects_a_tunnel_and_ignores_regular_fixes():
    t = np.r_[np.arange(0, 10), np.arange(25, 30)].astype(float)
    gps = pd.DataFrame({"t": t, "lat": 0.0, "lon": 0.0})
    gaps = gps_gaps(gps)
    assert len(gaps) == 1
    assert gaps.iloc[0].tolist() == [9.0, 25.0, 16.0]


def test_simulated_survey_has_no_gap():
    sv = simulate(length_m=2_000, n_defects=20, seed=0)
    assert gps_gaps(sv.gps).empty
