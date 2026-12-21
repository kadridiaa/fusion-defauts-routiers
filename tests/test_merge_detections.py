import pandas as pd
import pytest

from fusion.outputs import merge_repeated_detections, segment_priorities


def test_merges_close_detections_of_same_type():
    d = pd.DataFrame({"s": [100.0, 103.0, 104.0, 300.0, 102.0],
                      "type": ["nid_de_poule", "nid_de_poule", "nid_de_poule", "nid_de_poule", "fissure"],
                      "gravite": [1, 3, 2, 2, 1]})
    m = merge_repeated_detections(d, radius_m=5)
    assert len(m) == 3
    pothole = m[(m.type == "nid_de_poule") & (m.s < 200)].iloc[0]
    assert pothole.detections == 3
    assert pothole.gravite == 3
    assert pothole.s == pytest.approx((100 + 103 + 104) / 3)
    assert m[m.type == "fissure"].detections.item() == 1


def test_chain_uses_gap_between_neighbours():
    d = pd.DataFrame({"s": [0.0, 4.0, 8.0, 20.0], "type": ["fissure"] * 4})
    m = merge_repeated_detections(d, radius_m=5)
    assert m.detections.tolist() == [3, 1]
    assert "gravite" not in m


def test_avoids_double_counting_in_priorities():
    d = pd.DataFrame({"s": [10.0, 12.0], "type": ["nid_de_poule"] * 2, "gravite": [2, 2]})
    raw = segment_priorities(d, route_len=1000)
    merged = segment_priorities(merge_repeated_detections(d), route_len=1000)
    assert raw.score.iloc[0] == 12.0
    assert merged.score.iloc[0] == 6.0


def test_empty_and_bad_radius():
    empty = pd.DataFrame({"s": pd.Series(dtype=float), "type": pd.Series(dtype=str)})
    assert len(merge_repeated_detections(empty)) == 0
    with pytest.raises(ValueError):
        merge_repeated_detections(empty, radius_m=-1)
