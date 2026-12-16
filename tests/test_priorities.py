import pandas as pd
import pytest

from fusion.outputs import segment_priorities


def test_troncon_le_plus_degrade_en_tete_et_equipements_ignores():
    d = pd.DataFrame({"s": [100, 300, 1500, 1600, 2500],
                      "type": ["fissure", "plaque_egout", "nid_de_poule", "nid_de_poule", "ralentisseur"],
                      "gravite": [1, None, 2, 3, None]})
    p = segment_priorities(d, route_len=3000)
    assert p.debut_m.tolist() == [1000, 0, 2000]
    assert p.loc[0, "score"] == pytest.approx(15.0)
    assert p.loc[0, "defauts"] == 2
    assert p.loc[2, "score"] == 0


def test_dernier_troncon_court_ramene_au_km():
    d = pd.DataFrame({"s": [2100], "type": ["fissure"]})
    p = segment_priorities(d, route_len=2500)
    assert p.loc[0, "debut_m"] == 2000
    assert p.loc[0, "score_par_km"] == pytest.approx(2.0)
