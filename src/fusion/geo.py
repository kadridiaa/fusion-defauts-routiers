"""Recalage cartographique (map-matching) : position GPS bruitée -> abscisse curviligne sur la route."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .simulate import ORIGIN


def latlon_to_xy(lat, lon):
    y = (np.asarray(lat) - ORIGIN[0]) * 111_320
    x = (np.asarray(lon) - ORIGIN[1]) * 111_320 * np.cos(np.radians(ORIGIN[0]))
    return x, y


class RouteMatcher:
    def __init__(self, route: pd.DataFrame):
        self.route = route
        self.tree = cKDTree(np.c_[route.x, route.y])

    def to_s(self, lat, lon, s_hint=None, window: float = 60.0) -> np.ndarray:
        """Abscisse du point de route le plus proche. Avec s_hint (position attendue d'après le temps),
        on ne cherche que dans une fenêtre autour : la route peut repasser près d'elle-même."""
        x, y = latlon_to_xy(lat, lon)
        if s_hint is None:
            return self.route.s.values[self.tree.query(np.c_[x, y])[1]]
        out = np.empty(len(x))
        rx, ry, rs = self.route.x.values, self.route.y.values, self.route.s.values
        for i, (xi, yi, h) in enumerate(zip(x, y, s_hint)):
            a, b = int(max(h - window, 0)), int(min(h + window, len(rs) - 1)) + 1
            out[i] = rs[a + np.argmin((rx[a:b] - xi) ** 2 + (ry[a:b] - yi) ** 2)]
        return out

    def offset_m(self, lat, lon) -> np.ndarray:
        """Distance en mètres entre chaque position et la route.

        Sert de contrôle qualité du GPS : un fix à plus de 20-30 m de la route
        signale un multi-trajet ou une perte de signal plutôt qu'un vrai écart."""
        x, y = latlon_to_xy(lat, lon)
        return self.tree.query(np.c_[x, y])[0]


def time_to_s(t_query, gps: pd.DataFrame, matcher: RouteMatcher) -> np.ndarray:
    """Position sur la route à des instants donnés, à partir du seul GPS (1 Hz, bruité).

    Les fixes GPS sont recalés sur la route puis lissés (la position ne peut qu'avancer),
    et interpolés aux instants voulus."""
    s_fix = matcher.to_s(gps.lat, gps.lon)
    s_fix = np.maximum.accumulate(pd.Series(s_fix).rolling(5, center=True, min_periods=1).median().to_numpy())
    return np.interp(t_query, gps.t.values, s_fix)


def gps_gaps(gps: pd.DataFrame, max_dt: float = 2.0) -> pd.DataFrame:
    """Coupures du GPS : intervalles où deux fixes successifs sont espacés de plus de `max_dt` s.

    Le GPS est attendu à 1 Hz ; pendant une coupure (tunnel, perte de signal), la
    position sur la route est interpolée et les défauts détectés y sont moins bien
    localisés. Renvoie une ligne par coupure : début, fin et durée en secondes."""
    t = np.sort(gps["t"].to_numpy(dtype=float))
    dt = np.diff(t)
    i = np.flatnonzero(dt > max_dt)
    return pd.DataFrame({"t_debut": t[i], "t_fin": t[i + 1], "duree_s": dt[i]})
