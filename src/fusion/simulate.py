"""Simulation réaliste d'une tournée de relevé : route, défauts, vibrations, GPS et détections image.

- Route : un tracé de ~30 km autour de Cannes, échantillonné au mètre (abscisse curviligne s).
- Défauts : type, gravité (1 à 3), position, et s'ils sont sur la trajectoire des roues.
- Vibrations : accéléromètre vertical à 100 Hz = rugosité de la chaussée + moteur + réponse
  de la suspension à chaque défaut franchi (deux impacts, essieu avant puis arrière).
- GPS : 1 Hz, bruit de quelques mètres.
- Images : sorties d'un détecteur type YOLO (classe, confiance, gravité estimée), avec
  défauts manqués, confusions et faux positifs (ombres, rapiéçages).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt

FS = 100            # Hz, fréquence de l'accéléromètre
WHEELBASE = 2.6     # m, empattement
ORIGIN = (43.5528, 7.0174)  # Cannes
TYPES = ["nid_de_poule", "fissure", "affaissement", "plaque_egout", "ralentisseur", "joint"]
TYPE_SHARE = [0.28, 0.24, 0.14, 0.14, 0.10, 0.10]
HIT_PROBA = {"nid_de_poule": 0.7, "fissure": 1.0, "affaissement": 0.95, "plaque_egout": 0.5,
             "ralentisseur": 1.0, "joint": 1.0}
# Probabilité que le détecteur image voie le défaut (de jour, chaussée sèche).
SEEN_PROBA = {"nid_de_poule": 0.8, "fissure": 0.65, "affaissement": 0.35, "plaque_egout": 0.85,
              "ralentisseur": 0.9, "joint": 0.5}
# Confusions typiques du détecteur image (ligne = vrai, valeur = classes confondues).
CONFUSION = {"nid_de_poule": ["affaissement", "plaque_egout"], "fissure": ["joint"],
             "affaissement": ["nid_de_poule"], "joint": ["fissure"], "plaque_egout": ["nid_de_poule"],
             "ralentisseur": []}


@dataclass
class Survey:
    route: pd.DataFrame        # s, x, y, lat, lon
    defects: pd.DataFrame      # defect_id, s, lat, lon, type, gravite, sur_trajectoire
    accel: pd.DataFrame        # t, az, vitesse, s_vrai
    gps: pd.DataFrame          # t, lat, lon
    images: pd.DataFrame       # t, lat, lon, classe, confiance, gravite_estimee, defect_id (-1 = faux positif)


def xy_to_latlon(x, y):
    lat = ORIGIN[0] + y / 111_320
    lon = ORIGIN[1] + x / (111_320 * np.cos(np.radians(ORIGIN[0])))
    return lat, lon


def make_route(length_m: int, rng) -> pd.DataFrame:
    s = np.arange(length_m, dtype=float)
    curvature = np.convolve(rng.normal(0, 0.004, length_m), np.ones(150) / 150, mode="same")
    heading = np.cumsum(curvature) + rng.uniform(0, 2 * np.pi)
    x, y = np.cumsum(np.cos(heading)), np.cumsum(np.sin(heading))
    lat, lon = xy_to_latlon(x, y)
    return pd.DataFrame({"s": s, "x": x, "y": y, "lat": lat, "lon": lon})


def defect_pulse(kind: str, sev: int, v: float, rng) -> np.ndarray:
    """Réponse verticale (m/s²) à un défaut franchi à la vitesse v, pour une roue."""
    t = np.arange(0, 1.2, 1 / FS)
    k = v / 12
    if kind == "nid_de_poule":
        return -1.6 * sev * k * np.exp(-t / 0.06) * np.sin(2 * np.pi * 12 * t + 0.4)
    if kind == "fissure":
        return 0.35 * sev * k * np.exp(-t / 0.03) * np.sin(2 * np.pi * 22 * t)
    if kind == "plaque_egout":
        return 0.9 * k * np.exp(-t / 0.05) * np.sin(2 * np.pi * 14 * t)
    if kind == "joint":
        return 0.5 * k * np.exp(-t / 0.035) * np.sin(2 * np.pi * 18 * t)
    if kind == "affaissement":
        return -0.45 * sev * np.exp(-t / 0.5) * np.sin(2 * np.pi * 1.4 * t)
    if kind == "ralentisseur":
        return 1.8 * np.exp(-t / 0.35) * np.sin(2 * np.pi * 2.0 * t)
    raise ValueError(kind)


def simulate(length_m: int = 30_000, n_defects: int = 650, seed: int = 0) -> Survey:
    rng = np.random.default_rng(seed)
    route = make_route(length_m, rng)

    # Défauts, espacés d'au moins 25 m pour qu'un événement corresponde à un défaut.
    pos = np.sort(rng.choice(np.arange(100, length_m - 100, 25), n_defects, replace=False)
                  + rng.uniform(0, 10, n_defects))
    kind = rng.choice(TYPES, n_defects, p=TYPE_SHARE)
    sev = np.where(np.isin(kind, ["nid_de_poule", "fissure", "affaissement"]),
                   rng.choice([1, 2, 3], n_defects, p=[0.45, 0.35, 0.20]), 1)
    hit = rng.random(n_defects) < np.array([HIT_PROBA[k] for k in kind])
    idx = pos.astype(int)
    defects = pd.DataFrame({"defect_id": np.arange(n_defects), "s": pos, "lat": route.lat.values[idx],
                            "lon": route.lon.values[idx], "type": kind, "gravite": sev, "sur_trajectoire": hit})

    # Profil de vitesse (m/s) : 8 à 16 m/s, ralentissement avant les ralentisseurs.
    v_of_s = np.clip(12 + np.convolve(rng.normal(0, 1.2, length_m), np.ones(400) / 40, mode="same"), 7, 16)
    for p in pos[kind == "ralentisseur"]:
        a, b = int(max(p - 60, 0)), int(min(p + 30, length_m))
        v_of_s[a:b] = np.minimum(v_of_s[a:b], 5.0)
    t_of_s = np.concatenate([[0], np.cumsum(1 / v_of_s[:-1])])
    t = np.arange(0, t_of_s[-1], 1 / FS)
    s_t = np.interp(t, t_of_s, route.s.values)
    v_t = np.interp(s_t, route.s.values, v_of_s)

    # Accélération verticale : rugosité filtrée (augmente avec la vitesse) + moteur + défauts.
    rough = sosfilt(butter(4, [4, 35], btype="band", fs=FS, output="sos"), rng.normal(0, 1, len(t)))
    az = 0.12 * rough * (v_t / 12) + 0.05 * np.sin(2 * np.pi * (28 + v_t) * t)
    # Quelques portions de chaussée dégradée (rugosité forte) : source classique de fausses alarmes.
    for c in rng.choice(len(t), 12, replace=False):
        w = slice(c, min(c + rng.integers(150, 400), len(t)))
        az[w] += 0.35 * rough[w]
    for p, kd, sv, h in zip(pos, kind, sev, hit):
        if not h:
            continue
        i0 = int(np.searchsorted(s_t, p))
        v = v_t[min(i0, len(t) - 1)]
        pulse = defect_pulse(kd, sv, v, rng) * rng.uniform(0.85, 1.15)
        for delay in (0.0, WHEELBASE / v):  # essieu avant puis arrière
            j = i0 + int(delay * FS)
            n = min(len(pulse), len(t) - j)
            if n > 0:
                az[j:j + n] += pulse[:n] * (1 if delay == 0 else 0.8)
    az += rng.normal(0, 0.02, len(t))
    accel = pd.DataFrame({"t": t, "az": az, "vitesse": v_t, "s_vrai": s_t})

    # GPS à 1 Hz, bruit ~4 m.
    tg = np.arange(0, t[-1], 1.0)
    sg = np.interp(tg, t, s_t).astype(int)
    lat_n, lon_n = xy_to_latlon(route.x.values[sg] + rng.normal(0, 4, len(tg)),
                                route.y.values[sg] + rng.normal(0, 4, len(tg)))
    gps = pd.DataFrame({"t": tg, "lat": lat_n, "lon": lon_n})

    images = simulate_images(route, defects, t, s_t, rng)
    return Survey(route, defects, accel, gps, images)


def simulate_images(route, defects, t, s_t, rng) -> pd.DataFrame:
    """Détecteur image à 2 images/s : chaque défaut est visible de 25 à 6 m devant le véhicule."""
    frames_t = np.arange(0, t[-1], 0.5)
    frames_s = np.interp(frames_t, t, s_t)
    # Conditions difficiles (pluie, contre-jour) sur ~20 % du trajet : détecteur dégradé.
    bad = np.zeros(len(route), bool)
    for c in rng.choice(len(route), 6, replace=False):
        bad[c:c + rng.integers(800, 1500)] = True
    rows = []
    for d in defects.itertuples():
        quality = 0.55 if bad[int(d.s)] else 1.0
        if rng.random() > SEEN_PROBA[d.type] * quality:
            continue
        cls = d.type if rng.random() > 0.18 or not CONFUSION[d.type] else rng.choice(CONFUSION[d.type])
        for ft, fs in zip(frames_t, frames_s):
            dist = d.s - fs
            if 6 <= dist <= 25 and rng.random() < 0.8:
                est = int(np.clip(round(d.gravite + rng.normal(0, 0.8 if d.type == "nid_de_poule" else 0.6)), 1, 3))
                # Position estimée : position caméra + distance projetée (erreur ~10 %).
                s_est = fs + dist * rng.normal(1, 0.1)
                rows.append((ft, s_est, cls, float(np.clip(rng.normal(0.75, 0.12) * quality, 0.2, 0.99)),
                             est, d.defect_id))
    # Faux positifs : ombres, rapiéçages, marquages (≈ 4 par km).
    for _ in range(int(len(route) / 1000 * 4)):
        fs = rng.uniform(0, route.s.iloc[-1])
        ft = float(np.interp(fs, s_t, t))
        for k in range(rng.integers(1, 3)):
            rows.append((ft + 0.5 * k, fs + rng.normal(0, 2), rng.choice(["nid_de_poule", "fissure", "affaissement"]),
                         float(np.clip(rng.normal(0.45, 0.12), 0.2, 0.9)), int(rng.integers(1, 3)), -1))
    img = pd.DataFrame(rows, columns=["t", "s_est", "classe", "confiance", "gravite_estimee", "defect_id"])
    idx = np.clip(img.s_est.round().astype(int), 0, len(route) - 1)
    noise = rng.normal(0, 4, (len(img), 2))
    img["lat"], img["lon"] = xy_to_latlon(route.x.values[idx] + noise[:, 0], route.y.values[idx] + noise[:, 1])
    return img.drop(columns="s_est").sort_values("t").reset_index(drop=True)
