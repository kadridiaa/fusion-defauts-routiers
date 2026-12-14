"""Fusion des deux sources : appariement image <-> vibration le long de la route, puis
classification du type et de la gravité à partir des informations combinées.

Découpage d'évaluation : les 60 premiers % du trajet servent à l'apprentissage, les 40 %
suivants au test (pas de défaut commun entre les deux).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import vibration as vib
from .geo import RouteMatcher, time_to_s
from .simulate import FS, TYPES, Survey

CLASSES = TYPES + ["aucun"]
WITH_SEVERITY = ["nid_de_poule", "fissure", "affaissement"]
GATE_M = 10.0
TRAIN_SHARE = 0.6


def lgbm(**kw):
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=8,
                          class_weight="balanced", random_state=0, verbose=-1, **kw)


# ---------- 1. Candidats vibration ----------

def vibration_candidates(sv: Survey, matcher: RouteMatcher) -> pd.DataFrame:
    ev = vib.detect_events(sv.accel)
    f = vib.features(sv.accel, ev)
    lab = vib.label_events(ev, sv.accel, sv.defects)
    t_hit = sv.accel.t.values[ev.i_start + int(0.3 * FS)]
    out = pd.concat([ev.reset_index(drop=True), f.drop(columns="vitesse"), lab.add_prefix("vrai_")], axis=1)
    out["s_est"] = time_to_s(t_hit, sv.gps, matcher)
    return out


def vibration_probas(cands: pd.DataFrame, train: np.ndarray) -> np.ndarray:
    """Probabilités de classe vibratoire : hors échantillon (validation croisée) sur l'apprentissage,
    modèle entraîné sur tout l'apprentissage pour le test. Évite la fuite dans le modèle de fusion."""
    cols = feature_cols(cands)
    y = cands["vrai_type"].map(CLASSES.index).to_numpy()
    P = np.zeros((len(cands), len(CLASSES)))
    model = lgbm()
    present = np.unique(y[train])
    oof = cross_val_predict(model, cands.loc[train, cols], y[train],
                            cv=StratifiedKFold(4, shuffle=True, random_state=0), method="predict_proba")
    P[np.ix_(train, present)] = oof
    model.fit(cands.loc[train, cols], y[train])
    P[np.ix_(~train, model.classes_)] = model.predict_proba(cands.loc[~train, cols])
    return P


def feature_cols(c: pd.DataFrame) -> list[str]:
    return ["pic", "rms", "facteur_crete", "kurtosis", "pic_hf", "pic_sur_vitesse", "vitesse",
            "ecart_impacts_vs_empattement"] + [x for x in c.columns if x.startswith("energie_")]


# ---------- 2. Objets image ----------

def image_objects(sv: Survey, matcher: RouteMatcher, gap_m: float = 4.0) -> pd.DataFrame:
    """Regroupe les détections d'un même objet vu sur plusieurs images (proximité sur la route)."""
    img = sv.images.copy()
    img["s_est"] = matcher.to_s(img.lat, img.lon, s_hint=time_to_s(img.t.values, sv.gps, matcher) + 15)
    img = img.sort_values("s_est").reset_index(drop=True)
    img["obj"] = (img.s_est.diff().fillna(1e9) > gap_m).cumsum()
    rows = []
    for _, g in img.groupby("obj"):
        votes = g.groupby("classe").confiance.sum()
        rows.append({"s_est": g.s_est.mean(), "img_n": len(g), "img_conf": g.confiance.max(),
                     "img_gravite": g.gravite_estimee.mean(), "img_classe": votes.idxmax(),
                     **{f"img_p_{c}": votes.get(c, 0.0) / votes.sum() for c in TYPES},
                     "vrai_defect_id": g.defect_id.mode().iloc[0]})
    return pd.DataFrame(rows)


# ---------- 3. Appariement ----------

def match(vibc: pd.DataFrame, imgo: pd.DataFrame, gate: float = GATE_M) -> list[tuple[int | None, int | None]]:
    """Affectation optimale (algorithme hongrois) sur l'écart d'abscisse, avec seuil de distance."""
    d = np.abs(vibc.s_est.values[:, None] - imgo.s_est.values[None, :])
    cost = np.where(d <= gate, d, 1e6)
    r, c = linear_sum_assignment(cost)
    pairs = [(i, j) for i, j in zip(r, c) if cost[i, j] < 1e6]
    vi, ij = {i for i, _ in pairs}, {j for _, j in pairs}
    return pairs + [(i, None) for i in range(len(vibc)) if i not in vi] + [(None, j) for j in range(len(imgo)) if j not in ij]


def gate_sensitivity(vibc: pd.DataFrame, imgo: pd.DataFrame, gates=(2, 5, 10, 20, 40)) -> pd.DataFrame:
    """Effet du seuil de distance sur l'appariement : nombre de paires, part de paires justes, paires manquées.

    Une paire est juste si les deux sources désignent le même vrai défaut. Un seuil trop petit sépare
    un défaut en deux candidats, un seuil trop grand fusionne deux défauts voisins."""
    v, o = vibc.vrai_defect_id.to_numpy(), imgo.vrai_defect_id.to_numpy()
    possible = len((set(v) & set(o)) - {-1})
    rows = []
    for g in gates:
        pairs = [(i, j) for i, j in match(vibc, imgo, gate=g) if i is not None and j is not None]
        good = {int(v[i]) for i, j in pairs if v[i] >= 0 and v[i] == o[j]}
        n_good = sum(v[i] >= 0 and v[i] == o[j] for i, j in pairs)
        rows.append({"seuil_m": g, "paires": len(pairs),
                     "paires_justes": n_good / len(pairs) if pairs else np.nan,
                     "defauts_relies": len(good) / possible if possible else np.nan})
    return pd.DataFrame(rows).set_index("seuil_m")


# ---------- 4. Table de fusion ----------

def candidate_table(sv: Survey) -> pd.DataFrame:
    matcher = RouteMatcher(sv.route)
    vibc = vibration_candidates(sv, matcher)
    imgo = image_objects(sv, matcher)
    split = sv.route.s.iloc[-1] * TRAIN_SHARE
    vibP = vibration_probas(vibc, (vibc.s_est < split).to_numpy())
    img_cols = ["img_n", "img_conf", "img_gravite"] + [f"img_p_{c}" for c in TYPES]
    defects = sv.defects.set_index("defect_id")
    rows = []
    for i, j in match(vibc, imgo):
        r = {"a_vibration": i is not None, "a_image": j is not None}
        if i is not None:
            v = vibc.iloc[i]
            r.update({f"vib_p_{c}": vibP[i, k] for k, c in enumerate(CLASSES)})
            r.update({k: v[k] for k in ["pic_sur_vitesse", "pic_hf", "energie_0.5_3hz", "vitesse"]})
        if j is not None:
            r.update(imgo.iloc[j][img_cols + ["img_classe"]].to_dict())
        ids = [x for x in [vibc.vrai_defect_id.iloc[i] if i is not None else -1,
                           imgo.vrai_defect_id.iloc[j] if j is not None else -1] if x >= 0]
        did = int(ids[0]) if ids else -1
        r["s_est"] = np.mean([x for x in [vibc.s_est.iloc[i] if i is not None else None,
                                          imgo.s_est.iloc[j] if j is not None else None] if x is not None])
        r["vrai_defect_id"] = did
        r["vrai_type"] = defects.type[did] if did >= 0 else "aucun"
        r["vrai_gravite"] = int(defects.gravite[did]) if did >= 0 else 0
        rows.append(r)
    cand = pd.DataFrame(rows)
    cand["apprentissage"] = cand.s_est < split
    return cand


FUSION_COLS = (["a_vibration", "a_image", "img_n", "img_conf", "img_gravite", "pic_sur_vitesse", "pic_hf",
                "energie_0.5_3hz", "vitesse"] + [f"img_p_{c}" for c in TYPES] + [f"vib_p_{c}" for c in CLASSES])


def evaluate(cand: pd.DataFrame, defects: pd.DataFrame, route_len: float) -> dict:
    tr, te = cand[cand.apprentissage], cand[~cand.apprentissage]
    X = cand.reindex(columns=FUSION_COLS).astype(float)
    y = cand.vrai_type.map(CLASSES.index)

    type_model = lgbm().fit(X[cand.apprentissage], y[cand.apprentissage])
    fused = np.array(CLASSES)[type_model.classes_[type_model.predict_proba(X[~cand.apprentissage]).argmax(1)]]
    img_only = te.img_classe.fillna("aucun").where(te.a_image, "aucun").to_numpy()
    vib_cols = [f"vib_p_{c}" for c in CLASSES]
    vib_only = np.where(te.a_vibration, np.array(CLASSES)[te[vib_cols].fillna(0).to_numpy().argmax(1)], "aucun")

    def scores(pred):
        truth = te.vrai_type.to_numpy()
        test_defects = defects[defects.s >= route_len * TRAIN_SHARE]
        found = set(te.vrai_defect_id[(pred != "aucun") & (pred == truth)])
        flagged = pred != "aucun"
        return {"F1 macro (type)": f1_score(truth, pred, labels=TYPES, average="macro", zero_division=0),
                "Défauts trouvés et bien classés": len(found) / len(test_defects),
                "Précision des alertes": float((truth[flagged] != "aucun").mean()) if flagged.any() else 0.0}

    results = pd.DataFrame({"Image seule": scores(img_only), "Vibrations seules": scores(vib_only),
                            "Fusion (LightGBM)": scores(fused)}).T

    # Rappel par type : où la fusion aide, et où elle n'apporte rien.
    test_defects = defects[defects.s >= route_len * TRAIN_SHARE]
    truth = te.vrai_type.to_numpy()
    by_type = pd.DataFrame({"défauts": test_defects.type.value_counts().reindex(TYPES, fill_value=0)})
    for name, pred in [("Image seule", img_only), ("Vibrations seules", vib_only), ("Fusion", fused)]:
        found = set(te.vrai_defect_id[(pred != "aucun") & (pred == truth)])
        ok = test_defects.type[test_defects.defect_id.isin(found)].value_counts().reindex(TYPES, fill_value=0)
        by_type[name] = ok / by_type["défauts"].where(by_type["défauts"] > 0)

    # Gravité (types concernés, vrais défauts vus par l'image) : estimation image seule vs fusion.
    sev_mask = cand.vrai_type.isin(WITH_SEVERITY)
    sev_model = lgbm().fit(X[sev_mask & cand.apprentissage], cand.vrai_gravite[sev_mask & cand.apprentissage])
    m = sev_mask & ~cand.apprentissage
    both = m & cand.a_image & cand.a_vibration
    sev = {
        "Image seule (vus par les deux)": accuracy_score(cand.vrai_gravite[both], cand.img_gravite[both].round()),
        "Fusion (vus par les deux)": accuracy_score(cand.vrai_gravite[both], sev_model.predict(X[both])),
        "Fusion (tous)": accuracy_score(cand.vrai_gravite[m], sev_model.predict(X[m])),
    }
    importance = pd.Series(type_model.feature_importances_, index=FUSION_COLS).sort_values(ascending=False)
    return {"type": results, "par_type": by_type, "gravite": sev, "pred_test": te.assign(prediction=fused), "importance": importance,
            "type_model": type_model, "n_test": len(te)}
