import math

import pandas as pd
import pytest

from fusion.outputs import match_to_inventory, position_bias


def _inv():
    return pd.DataFrame({"type": ["nid_de_poule"] * 4 + ["fissure"] * 2,
                         "s": [100.0, 300.0, 500.0, 700.0, 200.0, 900.0]})


def test_constant_shift_is_recovered_with_sign():
    inv = _inv()
    det = inv.assign(s=inv.s + 2.0)            # détections toujours 2 m trop loin
    b = position_bias(det, inv)
    assert b["paires"] == 6
    assert b["biais_median_m"] == pytest.approx(2.0)
    assert b["biais_moyen_m"] == pytest.approx(2.0)
    early = position_bias(inv.assign(s=inv.s - 1.5), inv)
    assert early["biais_median_m"] == pytest.approx(-1.5)


def test_delay_estimated_from_speed():
    inv = _inv()
    # à 36 km/h (10 m/s), un retard de 0,3 s place le défaut 3 m trop loin
    det = inv.assign(s=inv.s + 3.0, vitesse_kmh=36.0)
    assert position_bias(det, inv)["retard_estime_s"] == pytest.approx(0.3)
    stopped = inv.assign(s=inv.s + 3.0, vitesse_kmh=0.0)
    assert math.isnan(position_bias(stopped, inv)["retard_estime_s"])


def test_pairs_respect_type_and_tolerance():
    inv = _inv()
    det = pd.DataFrame({"type": ["fissure", "nid_de_poule"], "s": [101.0, 320.0]})
    b = position_bias(det, inv, tol_m=5.0)     # fissure à 101 m : pas de fissure de référence proche
    assert b["paires"] == 0 and math.isnan(b["biais_median_m"])


def test_rejects_negative_tolerance():
    with pytest.raises(ValueError):
        position_bias(_inv(), _inv(), tol_m=-1)


def test_refactored_matching_still_counts_each_defect_once():
    inv = pd.DataFrame({"type": ["nid_de_poule"] * 2, "s": [100.0, 104.0]})
    det = pd.DataFrame({"type": ["nid_de_poule"] * 3, "s": [101.0, 102.0, 103.0]})
    t = match_to_inventory(det, inv, tol_m=5.0).iloc[0]
    assert (t.vrais_positifs, t.fausses_alertes, t.manques) == (2, 1, 0)
    assert t.erreur_position_m == pytest.approx(1.0)
