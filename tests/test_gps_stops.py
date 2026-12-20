import numpy as np
import pandas as pd
import pytest

from fusion.geo import gps_stops
from fusion.simulate import ORIGIN, simulate


def _track(x_m):
    lon = ORIGIN[1] + np.asarray(x_m, dtype=float) / (111_320 * np.cos(np.radians(ORIGIN[0])))
    return pd.DataFrame({"t": np.arange(len(x_m), dtype=float), "lat": ORIGIN[0], "lon": lon})


def test_finds_a_red_light_stop():
    # 50 km/h pendant 5 s, arrêt de 10 s (positions quasi identiques), puis on repart
    x = list(np.arange(0, 70, 14)) + [70 + 0.1 * i for i in range(11)] + list(np.arange(85, 160, 14))
    stops = gps_stops(_track(x))
    assert len(stops) == 1
    assert stops["t_debut"].iloc[0] == 5.0
    assert stops["duree_s"].iloc[0] == pytest.approx(10.0)


def test_short_slowdown_is_not_a_stop():
    x = [0, 14, 28, 28.2, 28.4, 42, 56]
    assert gps_stops(_track(x)).empty
    assert len(gps_stops(_track(x), min_duration_s=2)) == 1


def test_simulated_survey_never_stops():
    sv = simulate(length_m=2_000, n_defects=20, seed=0)
    assert gps_stops(sv.gps).empty


def test_bad_arguments():
    with pytest.raises(ValueError):
        gps_stops(_track([0, 1]), max_speed_kmh=0)
    with pytest.raises(ValueError):
        gps_stops(_track([0, 1]), min_duration_s=-1)
