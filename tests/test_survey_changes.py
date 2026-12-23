import pandas as pd
import pytest

from fusion.outputs import survey_changes


def test_statuses_with_severity():
    old = pd.DataFrame({"type": ["nid", "nid", "fissure"], "s": [100.0, 500.0, 900.0], "gravite": [1, 2, 3]})
    new = pd.DataFrame({"type": ["nid", "nid", "fissure"], "s": [102.0, 1500.0, 898.0], "gravite": [3, 1, 2]})
    out = survey_changes(old, new, tol_m=5.0)
    st = dict(zip(zip(out["type"], out["s_avant"].fillna(-1)), out["statut"]))
    assert st[("nid", 100.0)] == "aggravé"
    assert st[("fissure", 900.0)] == "amélioré"
    assert st[("nid", 500.0)] == "disparu"
    assert st[("nid", -1)] == "nouveau"
    assert list(out["statut"]).count("nouveau") == 1


def test_type_must_match_and_tolerance():
    old = pd.DataFrame({"type": ["nid"], "s": [100.0]})
    new = pd.DataFrame({"type": ["fissure", "nid"], "s": [100.0, 120.0]})
    out = survey_changes(old, new, tol_m=5.0)
    assert sorted(out["statut"]) == ["disparu", "nouveau", "nouveau"]
    out2 = survey_changes(old, new, tol_m=25.0)
    assert sorted(out2["statut"]) == ["nouveau", "stable"]


def test_sorted_by_position_and_negative_tol():
    old = pd.DataFrame({"type": ["nid", "nid"], "s": [800.0, 10.0]})
    new = pd.DataFrame({"type": ["nid"], "s": [400.0]})
    out = survey_changes(old, new)
    pos = out["s_apres"].fillna(out["s_avant"]).tolist()
    assert pos == sorted(pos)
    with pytest.raises(ValueError):
        survey_changes(old, new, tol_m=-1)
