import math

import pandas as pd
import pytest

from fusion.outputs import match_to_inventory


def test_counts_and_metrics_per_type():
    det = pd.DataFrame({"s": [100.0, 203.0, 500.0, 50.0], "type": ["nid_de_poule", "nid_de_poule", "nid_de_poule", "fissure"]})
    ref = pd.DataFrame({"s": [101.0, 200.0, 800.0, 52.0], "type": ["nid_de_poule", "nid_de_poule", "nid_de_poule", "fissure"]})
    m = match_to_inventory(det, ref, tol_m=5).set_index("type")
    p = m.loc["nid_de_poule"]
    assert (p.vrais_positifs, p.fausses_alertes, p.manques) == (2, 1, 1)
    assert p.precision == pytest.approx(2 / 3)
    assert p.rappel == pytest.approx(2 / 3)
    assert p.erreur_position_m == pytest.approx((1 + 3) / 2)
    assert m.loc["fissure"].rappel == 1.0


def test_one_real_defect_counts_once():
    det = pd.DataFrame({"s": [99.0, 101.0], "type": ["fissure", "fissure"]})
    ref = pd.DataFrame({"s": [100.0], "type": ["fissure"]})
    r = match_to_inventory(det, ref).iloc[0]
    assert (r.vrais_positifs, r.fausses_alertes, r.manques) == (1, 1, 0)


def test_greedy_prefers_closest_pairs():
    det = pd.DataFrame({"s": [10.0, 14.0], "type": ["fissure"] * 2})
    ref = pd.DataFrame({"s": [13.0, 7.0], "type": ["fissure"] * 2})
    r = match_to_inventory(det, ref, tol_m=5).iloc[0]
    assert r.vrais_positifs == 2
    assert r.erreur_position_m == pytest.approx((1 + 3) / 2)


def test_type_mismatch_and_empty_side():
    det = pd.DataFrame({"s": [10.0], "type": ["fissure"]})
    ref = pd.DataFrame({"s": [10.0], "type": ["affaissement"]})
    m = match_to_inventory(det, ref).set_index("type")
    assert m.loc["fissure"].fausses_alertes == 1 and math.isnan(m.loc["fissure"].rappel)
    assert m.loc["affaissement"].manques == 1 and math.isnan(m.loc["affaissement"].precision)
    with pytest.raises(ValueError):
        match_to_inventory(det, ref, tol_m=-1)
