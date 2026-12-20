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


def gps_jumps(gps: pd.DataFrame, max_speed_kmh: float = 150.0) -> pd.DataFrame:
    """Sauts du GPS : fixes qui impliquent une vitesse impossible pour le véhicule
    depuis le fix précédent (plus de `max_speed_kmh`).

    Un saut (multi-trajet en ville, réacquisition après un tunnel) déplace d'un coup
    la position de plusieurs dizaines de mètres et fausserait la localisation des
    défauts si on le gardait. Renvoie, pour chaque saut, l'instant, la distance
    parcourue depuis le fix précédent (m) et la vitesse implicite (km/h)."""
    if max_speed_kmh <= 0:
        raise ValueError("max_speed_kmh doit être positif")
    g = gps.sort_values("t")
    t = g["t"].to_numpy(dtype=float)
    x, y = latlon_to_xy(g["lat"].to_numpy(), g["lon"].to_numpy())
    dist = np.hypot(np.diff(x), np.diff(y))
    dt = np.diff(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(dt > 0, dist / dt * 3.6, np.inf)
    i = np.flatnonzero(speed > max_speed_kmh)
    return pd.DataFrame({"t": t[i + 1], "distance_m": dist[i], "vitesse_kmh": speed[i]})


def gps_stops(gps: pd.DataFrame, max_speed_kmh: float = 3.0, min_duration_s: float = 5.0) -> pd.DataFrame:
    """Arrêts du véhicule (feu rouge, bouchon) : périodes d'au moins `min_duration_s` s
    où la vitesse entre fixes successifs reste sous `max_speed_kmh`.

    À l'arrêt, l'accéléromètre ne mesure plus la chaussée mais le moteur et les
    portières : les événements vibratoires détectés pendant ces périodes sont à
    écarter. Renvoie une ligne par arrêt : début, fin, durée (s) et position moyenne."""
    if max_speed_kmh <= 0 or min_duration_s <= 0:
        raise ValueError("max_speed_kmh et min_duration_s doivent être positifs")
    g = gps.sort_values("t")
    t = g["t"].to_numpy(dtype=float)
    lat, lon = g["lat"].to_numpy(), g["lon"].to_numpy()
    cols = ["t_debut", "t_fin", "duree_s", "lat", "lon"]
    if len(t) < 2:
        return pd.DataFrame(columns=cols)
    x, y = latlon_to_xy(lat, lon)
    speed = np.hypot(np.diff(x), np.diff(y)) / np.maximum(np.diff(t), 1e-9) * 3.6
    slow = np.r_[False, speed < max_speed_kmh, False]
    edges = np.flatnonzero(np.diff(slow.astype(int)))
    rows = []
    for a, b in zip(edges[::2], edges[1::2]):  # intervalles lents [a, b] entre fixes a et b
        if t[b] - t[a] >= min_duration_s:
            rows.append((t[a], t[b], t[b] - t[a], lat[a:b + 1].mean(), lon[a:b + 1].mean()))
    return pd.DataFrame(rows, columns=cols)


def drop_events_during_stops(events: pd.DataFrame, stops: pd.DataFrame, margin_s: float = 1.0) -> pd.DataFrame:
    """Retire les événements vibratoires détectés pendant un arrêt du véhicule.

    `stops` vient de `gps_stops`. On élargit chaque arrêt de `margin_s` secondes de chaque
    côté, car le freinage et le redémarrage secouent aussi l'accéléromètre sans que la
    chaussée y soit pour quelque chose. Les événements sont identifiés par leur instant `t`."""
    if margin_s < 0:
        raise ValueError("margin_s doit être positif ou nul")
    if events.empty or stops.empty:
        return events.copy()
    t = events["t"].to_numpy(dtype=float)
    start = stops["t_debut"].to_numpy(dtype=float) - margin_s
    end = stops["t_fin"].to_numpy(dtype=float) + margin_s
    inside = ((t[:, None] >= start[None, :]) & (t[:, None] <= end[None, :])).any(axis=1)
    return events.loc[~inside].copy()
