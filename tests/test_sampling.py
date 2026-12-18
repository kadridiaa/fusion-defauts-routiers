import numpy as np
import pandas as pd
import pytest

from fusion.simulate import FS, simulate
from fusion.vibration import sampling_report


def test_counts_dropped_samples():
    t = np.arange(0, 1000) / FS                    # 10 s à 100 Hz
    t = np.delete(t, np.r_[100:110, 500])          # 10 + 1 échantillons perdus
    r = sampling_report(pd.DataFrame({"t": t}))
    assert r["fs_estimee"] == pytest.approx(FS)
    assert r["echantillons_perdus"] == 11
    assert r["part_perdue"] == pytest.approx(11 / 1000)


def test_simulated_survey_is_complete():
    sv = simulate(length_m=2_000, n_defects=20, seed=0)
    r = sampling_report(sv.accel)
    assert r["echantillons_perdus"] == 0
    assert r["fs_estimee"] == pytest.approx(FS, rel=1e-6)


def test_needs_two_samples():
    with pytest.raises(ValueError):
        sampling_report(pd.DataFrame({"t": [0.0]}))
