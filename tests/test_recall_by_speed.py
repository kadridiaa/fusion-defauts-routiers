import math

import pandas as pd
import pytest

from fusion.outputs import recall_by_speed


def test_recall_per_speed_band():
    ref = pd.DataFrame({"s": [100.0, 200.0, 300.0, 400.0], "type": ["fissure"] * 4,
                        "vitesse_kmh": [20.0, 25.0, 80.0, 85.0]})
    det = pd.DataFrame({"s": [101.0, 199.0, 302.0], "type": ["fissure"] * 3})
    r = recall_by_speed(det, ref, bins=(0, 50, 130)).set_index("tranche_kmh")
    assert (r.loc["0-50"].trouves, r.loc["0-50"].manques) == (2, 0)
    assert (r.loc["50-130"].trouves, r.loc["50-130"].manques) == (1, 1)
    assert r.loc["50-130"].rappel == pytest.approx(0.5)


def test_type_must_match_and_each_detection_counts_once():
    ref = pd.DataFrame({"s": [100.0, 102.0], "type": ["fissure", "nid_de_poule"], "vitesse_kmh": [40.0, 40.0]})
    det = pd.DataFrame({"s": [101.0], "type": ["fissure"]})
    r = recall_by_speed(det, ref, bins=(0, 50)).iloc[0]
    assert (r.defauts, r.trouves, r.manques) == (2, 1, 1)


def test_empty_band_gives_nan_and_bad_bins_raise():
    ref = pd.DataFrame({"s": [10.0], "type": ["joint"], "vitesse_kmh": [30.0]})
    r = recall_by_speed(ref[["s", "type"]], ref, bins=(0, 50, 90)).set_index("tranche_kmh")
    assert r.loc["0-50"].rappel == 1.0
    assert math.isnan(r.loc["50-90"].rappel)
    with pytest.raises(ValueError):
        recall_by_speed(ref, ref, bins=(50, 30))
