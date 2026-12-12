import warnings

import numpy as np
import pandas as pd
import pytest

from fusion import vibration as vib
from fusion.fusion import candidate_table, evaluate, match
from fusion.geo import RouteMatcher, time_to_s
from fusion.simulate import simulate

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def survey():
    return simulate(length_m=20_000, n_defects=420, seed=3)


def test_gps_map_matching_is_accurate(survey):
    m = RouteMatcher(survey.route)
    s_est = time_to_s(survey.gps.t.values, survey.gps, m)
    s_true = np.interp(survey.gps.t.values, survey.accel.t.values, survey.accel.s_vrai.values)
    assert np.median(np.abs(s_est - s_true)) < 5  # mètres


def test_vibration_detects_strong_defects(survey):
    ev = vib.detect_events(survey.accel)
    lab = vib.label_events(ev, survey.accel, survey.defects)
    hit = survey.defects[survey.defects.sur_trajectoire & survey.defects.type.isin(["nid_de_poule", "ralentisseur"])]
    assert hit.defect_id.isin(lab.defect_id).mean() > 0.9
    assert (lab.defect_id < 0).mean() < 0.25  # fausses alarmes contenues


def test_matching_respects_gate():
    a = pd.DataFrame({"s_est": [100.0, 500.0]})
    b = pd.DataFrame({"s_est": [104.0, 900.0]})
    pairs = match(a, b, gate=10)
    assert (0, 0) in pairs and (1, None) in pairs and (None, 1) in pairs


def test_fusion_beats_each_source(survey):
    res = evaluate(candidate_table(survey), survey.defects, survey.route.s.iloc[-1])
    f1 = res["type"]["F1 macro (type)"]
    assert f1["Fusion (LightGBM)"] > f1["Image seule"] and f1["Fusion (LightGBM)"] > f1["Vibrations seules"]
    by_type = res["par_type"]
    total = (by_type["Fusion"] * by_type["défauts"]).sum() / by_type["défauts"].sum()
    assert total == pytest.approx(res["type"].loc["Fusion (LightGBM)", "Défauts trouvés et bien classés"])
    assert res["gravite"]["Fusion (vus par les deux)"] > res["gravite"]["Image seule (vus par les deux)"]
