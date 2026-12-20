import pandas as pd
import pytest

from fusion.geo import drop_events_during_stops


STOPS = pd.DataFrame({"t_debut": [10.0, 50.0], "t_fin": [20.0, 55.0], "duree_s": [10.0, 5.0],
                      "lat": [43.7, 43.7], "lon": [7.2, 7.2]})


def test_removes_events_inside_and_near_stops():
    events = pd.DataFrame({"t": [5.0, 9.5, 15.0, 21.0, 30.0, 52.0, 56.5], "i": range(7)})
    kept = drop_events_during_stops(events, STOPS, margin_s=1.0)
    assert kept["t"].tolist() == [5.0, 30.0, 56.5]
    assert kept["i"].tolist() == [0, 4, 6]  # les autres colonnes suivent


def test_zero_margin_keeps_events_just_outside():
    events = pd.DataFrame({"t": [9.5, 10.0, 20.0, 20.5]})
    assert drop_events_during_stops(events, STOPS, margin_s=0.0)["t"].tolist() == [9.5, 20.5]


def test_no_stops_keeps_everything():
    events = pd.DataFrame({"t": [1.0, 2.0]})
    empty = STOPS.iloc[0:0]
    assert drop_events_during_stops(events, empty).equals(events)


def test_negative_margin_rejected():
    with pytest.raises(ValueError):
        drop_events_during_stops(pd.DataFrame({"t": [1.0]}), STOPS, margin_s=-1)
