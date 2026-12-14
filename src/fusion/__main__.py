"""`python -m fusion` : lance l'étude complète et écrit les livrables dans outputs/."""

import warnings
from pathlib import Path

import pandas as pd

from .outputs import defect_map, defects_geojson, signal_figure
from .study import run

ROOT = Path(__file__).resolve().parents[2]


def main():
    warnings.filterwarnings("ignore")
    res = run()
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    defect_map(res, out / "carte_defauts.html")
    defects_geojson(res, out / "defauts.geojson")
    signal_figure(res, ROOT / "docs" / "signatures.png")
    res["pred_test"].to_csv(out / "defauts_predits_test.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 10):
        print("Type de défaut (zone de test)\n", res["type"].round(3), "\n")
        print("Part des défauts trouvés et bien classés, par type\n", res["par_type"].round(2), "\n")
        print("Appariement selon le seuil de distance\n", res["seuils"].round(2), "\n")
        print("Gravité :", {k: round(v, 3) for k, v in res["gravite"].items()}, "\n")
        print("Classifieurs vibratoires\n", res["vibration_models"].round(3))
    print(f"\nCarte : {out / 'carte_defauts.html'}")


main()
