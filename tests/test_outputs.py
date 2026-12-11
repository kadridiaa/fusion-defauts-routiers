import json
from types import SimpleNamespace

import pandas as pd

from fusion.outputs import defects_geojson


def test_geojson_keeps_predicted_defects_with_lon_lat_order(tmp_path):
    route = pd.DataFrame({"lat": [43.70, 43.71, 43.72], "lon": [7.20, 7.21, 7.22]})
    pred = pd.DataFrame({"prediction": ["nid_de_poule", "aucun", "fissure"], "s_est": [1.2, 0.0, 99.0],
                         "a_image": [True, True, False], "a_vibration": [True, False, True]})
    path = defects_geojson({"survey": SimpleNamespace(route=route), "pred_test": pred}, tmp_path / "d.geojson")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["type"] == "FeatureCollection"
    assert [f["properties"]["type_defaut"] for f in data["features"]] == ["nid_de_poule", "fissure"]
    assert data["features"][0]["geometry"]["coordinates"] == [7.21, 43.71]
    # Une position au-delà de la route est ramenée au dernier point.
    assert data["features"][1]["geometry"]["coordinates"] == [7.22, 43.72]
