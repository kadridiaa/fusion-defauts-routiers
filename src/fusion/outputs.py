"""Livrables : carte interactive des défauts (Folium) et figures du rapport."""

from __future__ import annotations

import json
from pathlib import Path

import folium
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .simulate import FS  # noqa: E402

COLORS = {"nid_de_poule": "#d62828", "fissure": "#f77f00", "affaissement": "#7b2cbf", "plaque_egout": "#457b9d",
          "ralentisseur": "#2a9d8f", "joint": "#6c757d"}


def defect_map(res: dict, out: Path) -> Path:
    sv, pred = res["survey"], res["pred_test"]
    route = sv.route.iloc[::20]
    m = folium.Map(location=[route.lat.mean(), route.lon.mean()], zoom_start=13, tiles=None)
    # Tracé simulé : pas de fond de carte réel, pour ne pas le faire passer pour une vraie route.
    m.get_root().html.add_child(folium.Element(
        '<div style="position:fixed;top:10px;left:60px;z-index:999;background:#fff;padding:6px 10px;'
        'font:13px sans-serif;border-radius:6px">Tracé simulé – défauts prédits sur la zone de test '
        '(couleur = type, taille = gravité, pâle = erreur)</div>'))
    folium.PolyLine(list(zip(route.lat, route.lon)), color="#333", weight=3, opacity=0.6).add_to(m)
    split = sv.route.iloc[int(len(sv.route) * 0.6)]
    folium.Marker([split.lat, split.lon], tooltip="Début de la zone de test").add_to(m)
    pts = pred[pred.prediction != "aucun"]
    s_idx = np.clip(pts.s_est.round().astype(int), 0, len(sv.route) - 1)
    for (_, p), i in zip(pts.iterrows(), s_idx):
        r = sv.route.iloc[i]
        ok = p.prediction == p.vrai_type
        sources = " + ".join(s for s, f in [("image", p.a_image), ("vibrations", p.a_vibration)] if f)
        folium.CircleMarker(
            [r.lat, r.lon], radius=4 + 2 * (p.img_gravite if p.a_image else 1), color=COLORS[p.prediction],
            fill=True, fill_opacity=0.85 if ok else 0.3,
            tooltip=f"{p.prediction.replace('_', ' ')} (sources : {sources}){'' if ok else ' – erreur : ' + p.vrai_type}",
        ).add_to(m)
    lat = sv.route.lat.values[s_idx]
    lon = sv.route.lon.values[s_idx]
    m.fit_bounds([[lat.min(), lon.min()], [lat.max(), lon.max()]])
    out.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out))
    return out


def defects_geojson(res: dict, out: Path) -> Path:
    """Défauts prédits au format GeoJSON (WGS84), à ouvrir dans un SIG comme QGIS."""
    route, pred = res["survey"].route, res["pred_test"]
    pts = pred[pred.prediction != "aucun"]
    s_idx = np.clip(pts.s_est.round().astype(int), 0, len(route) - 1)
    features = []
    for (_, p), i in zip(pts.iterrows(), s_idx):
        r = route.iloc[i]
        features.append({
            "type": "Feature",
            # GeoJSON impose l'ordre longitude, latitude.
            "geometry": {"type": "Point", "coordinates": [round(float(r.lon), 6), round(float(r.lat), 6)]},
            "properties": {"type_defaut": str(p.prediction), "position_m": round(float(p.s_est), 1),
                           "vu_image": bool(p.a_image), "vu_vibration": bool(p.a_vibration)},
        })
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False),
                   encoding="utf-8")
    return out


def signal_figure(res: dict, out: Path) -> Path:
    """Exemples de signatures vibratoires par type de défaut."""
    sv = res["survey"]
    az, s = sv.accel.az.to_numpy(), sv.accel.s_vrai.to_numpy()
    fig, axes = plt.subplots(2, 3, figsize=(11, 5), sharey=True)
    for ax, kind in zip(axes.flat, COLORS):
        d = sv.defects[(sv.defects.type == kind) & sv.defects.sur_trajectoire].iloc[0]
        i = int(np.searchsorted(s, d.s))
        t = (np.arange(-50, 150)) / FS
        ax.plot(t, az[i - 50:i + 150], color=COLORS[kind], lw=1)
        ax.set_title(kind.replace("_", " ") + (f" (gravité {d.gravite})" if d.gravite > 1 else ""), fontsize=10)
        ax.set_xlabel("s")
    axes[0, 0].set_ylabel("accélération verticale (m/s²)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
