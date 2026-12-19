import numpy as np
import pandas as pd
import pytest

from fusion.geo import gps_jumps
from fusion.simulate import ORIGIN, simulate


def _track(x_m):
    """Fixes à 1 Hz le long d'un axe est-ouest, positions données en mètres."""
    lon = ORIGIN[1] + np.asarray(x_m, dtype=float) / (111_320 * np.cos(np.radians(ORIGIN[0])))
    return pd.DataFrame({"t": np.arange(len(x_m), dtype=float), "lat": ORIGIN[0], "lon": lon})


def test_flags_a_single_jump():
    x = [0, 14, 28, 120, 134, 148]  # ~50 km/h, puis un saut de 92 m en 1 s
    jumps = gps_jumps(_track(x))
    assert jumps["t"].tolist() == [3.0]
    assert jumps["distance_m"].iloc[0] == pytest.approx(92, abs=0.5)
    assert jumps["vitesse_kmh"].iloc[0] == pytest.approx(92 * 3.6, rel=0.01)


def test_regular_driving_and_simulated_survey_have_no_jump():
    assert gps_jumps(_track(np.arange(0, 300, 25))).empty  # 90 km/h
    sv = simulate(length_m=2_000, n_defects=20, seed=0)
    assert gps_jumps(sv.gps, max_speed_kmh=250).empty


def test_bad_threshold():
    with pytest.raises(ValueError):
        gps_jumps(_track([0, 1]), max_speed_kmh=0)
