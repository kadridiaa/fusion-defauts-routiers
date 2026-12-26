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


def segment_priorities(defects, route_len: float, seg_m: float = 1000.0, weights=None):
    """Classe les tronçons de la route par priorité d'entretien.

    `defects` : une ligne par défaut détecté, avec la position `s` (m) et le `type`,
    et éventuellement `gravite` (1–3, 1 par défaut). Le score d'un tronçon est la somme
    poids(type) × gravité, ramenée au kilomètre. Les équipements (plaque d'égout,
    ralentisseur, joint) ne comptent pas par défaut.
    """
    import pandas as pd

    w = {"nid_de_poule": 3.0, "affaissement": 2.0, "fissure": 1.0} if weights is None else weights
    n_seg = max(1, int(np.ceil(route_len / seg_m)))
    d = defects.copy()
    d["troncon"] = np.clip((d["s"] // seg_m).astype(int), 0, n_seg - 1)
    grav = d["gravite"].fillna(1) if "gravite" in d else 1.0
    d["points"] = d["type"].map(w).fillna(0.0) * grav
    agg = d.groupby("troncon").agg(defauts=("points", lambda p: int((p > 0).sum())), score=("points", "sum"))
    out = agg.reindex(range(n_seg), fill_value=0)
    lengths = np.minimum(seg_m, route_len - out.index.to_numpy() * seg_m)
    out["score_par_km"] = out["score"] / (lengths / 1000.0)
    out.insert(0, "debut_m", out.index.to_numpy() * seg_m)
    return out.sort_values(["score_par_km", "debut_m"], ascending=[False, True]).reset_index(drop=True)


def merge_repeated_detections(defects, radius_m: float = 5.0):
    """Regroupe les détections d'un même défaut vu plusieurs fois (passages répétés sur la
    même route, ou deux alertes rapprochées). Deux détections du même `type` sont réunies
    si elles se suivent à moins de `radius_m` mètres le long de la route (abscisse `s`).
    Chaque groupe donne une ligne : position moyenne, gravité maximale (si la colonne
    existe) et nombre de détections, ce qui évite de compter deux fois un nid-de-poule
    dans `segment_priorities`."""
    import pandas as pd

    if radius_m < 0:
        raise ValueError("radius_m doit être positif")
    if len(defects) == 0:
        return defects.assign(detections=pd.Series(dtype=int)).reset_index(drop=True)
    d = defects.sort_values(["type", "s"], kind="stable").reset_index(drop=True)
    new_group = (d["type"] != d["type"].shift()) | (d["s"].diff() > radius_m)
    d["groupe"] = new_group.cumsum()
    agg = {"type": ("type", "first"), "s": ("s", "mean"), "detections": ("s", "size")}
    if "gravite" in d:
        agg["gravite"] = ("gravite", "max")
    out = d.groupby("groupe").agg(**agg)
    return out.sort_values("s", kind="stable").reset_index(drop=True)


def _greedy_pairs(det, ref, tol_m: float) -> list[tuple[int, int]]:
    """Paires (i détection, j référence) à moins de `tol_m` m, des plus proches aux plus éloignées,
    chaque point servant au plus une fois."""
    pairs = sorted((abs(a - b), i, j) for i, a in enumerate(det) for j, b in enumerate(ref) if abs(a - b) <= tol_m)
    used_d, used_r, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_d and j not in used_r:
            used_d.add(i)
            used_r.add(j)
            out.append((i, j))
    return out


def match_to_inventory(detected, inventory, tol_m: float = 5.0):
    """Compare les défauts détectés à un relevé terrain (inventaire de référence).

    Une détection est un vrai positif si un défaut du même `type` de l'inventaire se trouve
    à moins de `tol_m` mètres (abscisse `s`) et n'a pas déjà été apparié. L'appariement est
    glouton, des paires les plus proches aux plus éloignées, donc chaque défaut réel compte
    une seule fois. Renvoie un tableau par type : vrais positifs, fausses alertes, défauts
    manqués, précision, rappel et erreur de position moyenne (m) des paires trouvées.
    """
    import pandas as pd

    if tol_m < 0:
        raise ValueError("tol_m doit être positif")
    rows = []
    for t in sorted(set(detected["type"]) | set(inventory["type"])):
        det = detected.loc[detected["type"] == t, "s"].to_numpy(dtype=float)
        ref = inventory.loc[inventory["type"] == t, "s"].to_numpy(dtype=float)
        errs = [abs(det[i] - ref[j]) for i, j in _greedy_pairs(det, ref, tol_m)]
        tp = len(errs)
        rows.append({"type": t, "vrais_positifs": tp, "fausses_alertes": len(det) - tp,
                     "manques": len(ref) - tp,
                     "precision": tp / len(det) if len(det) else float("nan"),
                     "rappel": tp / len(ref) if len(ref) else float("nan"),
                     "erreur_position_m": float(np.mean(errs)) if errs else float("nan")})
    return pd.DataFrame(rows, columns=["type", "vrais_positifs", "fausses_alertes", "manques", "precision",
                                       "rappel", "erreur_position_m"])


def survey_changes(old, new, tol_m: float = 5.0):
    """Compare deux relevés successifs de la même route pour suivre l'évolution des défauts.

    Les défauts des deux relevés sont appariés par `type` et par position (abscisse `s`, à moins
    de `tol_m` mètres), des paires les plus proches aux plus éloignées, comme dans
    `match_to_inventory`. Chaque défaut reçoit un statut :
    - « nouveau » : présent dans `new` seulement ;
    - « disparu » : présent dans `old` seulement (réparé, ou manqué au second passage) ;
    - « aggravé » / « amélioré » / « stable » : présent dans les deux, selon la colonne `gravite`
      si elle existe (sinon « stable »).
    Renvoie un tableau trié par position : type, s_avant, s_apres, gravite_avant, gravite_apres, statut.
    """
    import pandas as pd

    if tol_m < 0:
        raise ValueError("tol_m doit être positif")
    has_g = "gravite" in old and "gravite" in new
    rows = []
    for t in sorted(set(old["type"]) | set(new["type"])):
        o = old[old["type"] == t].reset_index(drop=True)
        n = new[new["type"] == t].reset_index(drop=True)
        pairs = sorted((abs(a - b), i, j) for i, a in enumerate(o["s"]) for j, b in enumerate(n["s"])
                       if abs(a - b) <= tol_m)
        used_o, used_n = set(), set()
        for _, i, j in pairs:
            if i in used_o or j in used_n:
                continue
            used_o.add(i)
            used_n.add(j)
            ga = o.at[i, "gravite"] if has_g else np.nan
            gb = n.at[j, "gravite"] if has_g else np.nan
            statut = "stable" if not has_g or ga == gb else ("aggravé" if gb > ga else "amélioré")
            rows.append((t, o.at[i, "s"], n.at[j, "s"], ga, gb, statut))
        for i in set(range(len(o))) - used_o:
            rows.append((t, o.at[i, "s"], np.nan, o.at[i, "gravite"] if has_g else np.nan, np.nan, "disparu"))
        for j in set(range(len(n))) - used_n:
            rows.append((t, np.nan, n.at[j, "s"], np.nan, n.at[j, "gravite"] if has_g else np.nan, "nouveau"))
    cols = ["type", "s_avant", "s_apres", "gravite_avant", "gravite_apres", "statut"]
    out = pd.DataFrame(rows, columns=cols)
    pos = out["s_apres"].fillna(out["s_avant"])
    return out.assign(_pos=pos).sort_values(["_pos", "type"], kind="stable").drop(columns="_pos").reset_index(drop=True)


def recall_by_speed(detected, inventory, bins=(0, 30, 50, 70, 90, 130), tol_m: float = 5.0):
    """Rappel par tranche de vitesse du véhicule au passage sur chaque défaut réel.

    `inventory` doit contenir `s`, `type` et `vitesse_kmh` (vitesse au passage). Les détections
    sont appariées aux défauts réels comme dans `match_to_inventory` (même type, à moins de
    `tol_m` m, paires les plus proches d'abord). On compte ensuite, par tranche de vitesse
    [b_i, b_i+1[, les défauts réels trouvés et manqués : une baisse du rappel aux vitesses élevées
    signale que la fenêtre vibratoire ou la cadence des images ne suffit plus.
    Les vitesses hors des bornes sont ignorées.
    """
    import pandas as pd

    if tol_m < 0:
        raise ValueError("tol_m doit être positif")
    if len(bins) < 2 or any(b2 <= b1 for b1, b2 in zip(bins, bins[1:])):
        raise ValueError("bins doit être strictement croissant (au moins deux bornes)")
    found = np.zeros(len(inventory), dtype=bool)
    ref_all = inventory.reset_index(drop=True)
    for t in set(ref_all["type"]):
        det = detected.loc[detected["type"] == t, "s"].to_numpy(dtype=float)
        idx = np.flatnonzero(ref_all["type"].to_numpy() == t)
        ref = ref_all.loc[idx, "s"].to_numpy(dtype=float)
        pairs = sorted((abs(a - b), i, j) for i, a in enumerate(det) for j, b in enumerate(ref) if abs(a - b) <= tol_m)
        used_d, used_r = set(), set()
        for _, i, j in pairs:
            if i not in used_d and j not in used_r:
                used_d.add(i)
                used_r.add(j)
                found[idx[j]] = True
    band = pd.cut(ref_all["vitesse_kmh"], bins=list(bins), right=False)
    rows = []
    for iv in band.cat.categories:
        m = (band == iv).to_numpy()
        n, k = int(m.sum()), int(found[m].sum())
        rows.append({"tranche_kmh": f"{iv.left:g}-{iv.right:g}", "defauts": n, "trouves": k, "manques": n - k,
                     "rappel": k / n if n else float("nan")})
    return pd.DataFrame(rows, columns=["tranche_kmh", "defauts", "trouves", "manques", "rappel"])


def position_bias(detected, inventory, tol_m: float = 5.0) -> dict:
    """Décalage systématique des détections par rapport au relevé terrain.

    `match_to_inventory` donne une erreur de position moyenne en valeur absolue ; ici on garde
    le signe (détection - référence, en mètres d'abscisse) pour voir si les défauts sont
    toujours placés trop loin ou trop tôt, ce qui trahit un retard entre capteur et GPS.
    Si `detected` a une colonne `vitesse_kmh`, le retard estimé (s) est la médiane de
    décalage / vitesse sur les paires roulant à plus de 5 km/h. Corriger les positions de
    `-biais_median_m` (ou décaler l'horloge du capteur du retard) recentre les détections.
    """
    if tol_m < 0:
        raise ValueError("tol_m doit être positif")
    signed, delays = [], []
    for t in sorted(set(detected["type"]) & set(inventory["type"])):
        d = detected[detected["type"] == t]
        det = d["s"].to_numpy(dtype=float)
        ref = inventory.loc[inventory["type"] == t, "s"].to_numpy(dtype=float)
        for i, j in _greedy_pairs(det, ref, tol_m):
            e = det[i] - ref[j]
            signed.append(e)
            if "vitesse_kmh" in d and d["vitesse_kmh"].iloc[i] > 5:
                delays.append(e / (d["vitesse_kmh"].iloc[i] / 3.6))
    if not signed:
        nan = float("nan")
        return {"paires": 0, "biais_median_m": nan, "biais_moyen_m": nan, "erreur_abs_p90_m": nan, "retard_estime_s": nan}
    e = np.asarray(signed)
    return {"paires": len(e), "biais_median_m": float(np.median(e)), "biais_moyen_m": float(e.mean()),
            "erreur_abs_p90_m": float(np.percentile(np.abs(e), 90)),
            "retard_estime_s": float(np.median(delays)) if delays else float("nan")}
