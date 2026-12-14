import numpy as np
import pandas as pd

from fusion.fusion import gate_sensitivity


def test_gate_trades_missed_pairs_against_wrong_pairs():
    vib = pd.DataFrame({"s_est": [100.0, 200.0, 300.0], "vrai_defect_id": [1, 2, -1]})
    img = pd.DataFrame({"s_est": [101.0, 208.0, 330.0], "vrai_defect_id": [1, 2, 3]})
    r = gate_sensitivity(vib, img, gates=(5, 10, 40))
    assert r.paires.tolist() == [1, 2, 3]
    assert r.defauts_relies.tolist() == [0.5, 1.0, 1.0]
    assert r.paires_justes.tolist()[:2] == [1.0, 1.0] and r.loc[40, "paires_justes"] < 1


def test_no_pair_gives_nan_precision():
    vib = pd.DataFrame({"s_est": [0.0], "vrai_defect_id": [1]})
    img = pd.DataFrame({"s_est": [500.0], "vrai_defect_id": [1]})
    r = gate_sensitivity(vib, img, gates=(5,))
    assert r.loc[5, "paires"] == 0 and np.isnan(r.loc[5, "paires_justes"])
