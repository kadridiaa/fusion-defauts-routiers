import numpy as np
import pandas as pd

from fusion.geo import RouteMatcher
from fusion.simulate import ORIGIN


def _straight_route(n=200):
    # Route rectiligne vers le nord, un point par mètre.
    s = np.arange(n, dtype=float)
    return pd.DataFrame({"s": s, "x": np.zeros(n), "y": s})


def test_offset_zero_on_route_and_ten_metres_beside():
    m = RouteMatcher(_straight_route())
    lat = ORIGIN[0] + np.array([50.0, 100.0]) / 111_320
    lon_on = np.full(2, ORIGIN[1])
    assert np.allclose(m.offset_m(lat, lon_on), 0, atol=1e-6)
    lon_off = ORIGIN[1] + 10 / (111_320 * np.cos(np.radians(ORIGIN[0])))
    assert np.allclose(m.offset_m(lat, np.full(2, lon_off)), 10, atol=0.01)
