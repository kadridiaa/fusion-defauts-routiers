"""Étude complète : simulation, comparaison des classifieurs vibratoires, fusion, carte."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import vibration as vib
from .fusion import (CLASSES, TRAIN_SHARE, candidate_table, evaluate, feature_cols, gate_sensitivity,
                     image_objects, lgbm, vibration_candidates)
from .geo import RouteMatcher
from .simulate import simulate


def compare_vibration_models(sv) -> pd.DataFrame:
    """Descripteurs + LightGBM vs CNN 1D sur le signal brut (mêmes événements, même découpage)."""
    c = vibration_candidates(sv, RouteMatcher(sv.route))
    train = (c.s_est < sv.route.s.iloc[-1] * TRAIN_SHARE).to_numpy()
    y = c.vrai_type.map(CLASSES.index).to_numpy()
    cols = feature_cols(c)
    gb = lgbm().fit(c.loc[train, cols], y[train])
    p_gb = gb.classes_[gb.predict_proba(c.loc[~train, cols]).argmax(1)]

    az = sv.accel.az.to_numpy()
    W = np.stack([vib.window(az, i) for i in c.i_start])
    predict = vib.train_cnn(W[train], c.vitesse.values[train], y[train], len(CLASSES))
    p_cnn = predict(W[~train], c.vitesse.values[~train]).argmax(1)

    labels = [CLASSES.index(t) for t in ["nid_de_poule", "fissure", "affaissement", "plaque_egout",
                                         "ralentisseur", "joint", "aucun"]]
    rows = {}
    for name, p in [("Descripteurs + LightGBM", p_gb), ("CNN 1D (PyTorch)", p_cnn)]:
        rows[name] = {"F1 macro": f1_score(y[~train], p, labels=labels, average="macro", zero_division=0),
                      "Exactitude": float((y[~train] == p).mean())}
    return pd.DataFrame(rows).T.assign(evenements_test=int((~train).sum()))


def run(seed: int = 0) -> dict:
    sv = simulate(seed=seed)
    cand = candidate_table(sv)
    res = evaluate(cand, sv.defects, sv.route.s.iloc[-1])
    res["vibration_models"] = compare_vibration_models(sv)
    matcher = RouteMatcher(sv.route)
    res["seuils"] = gate_sensitivity(vibration_candidates(sv, matcher), image_objects(sv, matcher))
    res["survey"] = sv
    res["candidates"] = cand
    return res
