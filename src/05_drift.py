"""Étape 5 : surveiller la dérive des données (Evidently).

Question : les titres d'une période récente ressemblent-ils à ceux de la période de
référence ? Si la distribution des scores de sentiment, des thèmes, de la longueur des
titres ou des éditeurs change, les indicateurs mensuels ne sont plus strictement
comparables dans le temps : c'est exactement ce que le MLOps appelle la dérive (drift).

Evidently compare chaque colonne entre la référence et la période courante avec un test
statistique (distance de Wasserstein pour les nombres, Jensen-Shannon pour les catégories)
et produit :
  - reports/drift.html          : le rapport détaillé, à ouvrir dans un navigateur
  - reports/drift_metrics.json  : les chiffres clés, suivis par DVC (et utilisés par la CI)

Réglages : params.yaml (section `drift`). Le script ne s'arrête PAS quand il y a dérive :
il la mesure et la signale (c'est un outil de surveillance, pas une règle de validation).
"""
import json
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from common import charger_params, suivi

IN = Path("data/headlines_sentiment.parquet")
OUT_HTML = Path("reports/drift.html")
OUT_JSON = Path("reports/drift_metrics.json")

NUMERIQUES = ["sentiment", "p_positive", "p_negative", "p_neutral", "longueur_titre"]
CATEGORIES = ["label", "sentiment_label", "publisher"]


def preparer(df: pd.DataFrame, debut: str, fin: str, definition: DataDefinition) -> Dataset:
    morceau = df[(df["date"] >= debut) & (df["date"] <= fin)][NUMERIQUES + CATEGORIES]
    return Dataset.from_pandas(morceau, data_definition=definition)


def main():
    p = charger_params()["drift"]
    df = pd.read_parquet(IN)
    df["longueur_titre"] = df["headline"].str.len()
    for c in NUMERIQUES:
        df[c] = df[c].astype("float64")
    for c in CATEGORIES:
        df[c] = df[c].fillna("inconnu").astype("object")

    definition = DataDefinition(numerical_columns=NUMERIQUES, categorical_columns=CATEGORIES)
    reference = preparer(df, *p["reference"], definition)
    courant = preparer(df, *p["courant"], definition)

    with suivi("05_drift", p) as mlflow:
        rapport = Report([DataDriftPreset(columns=NUMERIQUES + CATEGORIES,
                                          drift_share=p["seuil_part_colonnes"])])
        resultat = rapport.run(courant, reference)

        OUT_HTML.parent.mkdir(exist_ok=True)
        resultat.save_html(str(OUT_HTML))

        # --- chiffres clés extraits du rapport -----------------------------------
        par_colonne, resume = {}, {}
        for m in resultat.dict()["metrics"]:
            cfg = m["config"]
            if cfg["type"].endswith("DriftedColumnsCount"):
                resume = {"nb_colonnes_en_derive": int(m["value"]["count"]),
                          "part_colonnes_en_derive": round(m["value"]["share"], 4)}
            elif cfg["type"].endswith("ValueDrift"):
                distance, seuil = float(m["value"]), float(cfg["threshold"])
                par_colonne[cfg["column"]] = {"distance": round(distance, 4),
                                              "methode": cfg["method"],
                                              "seuil": seuil,
                                              "derive": bool(distance > seuil)}

        metriques = {
            "reference": p["reference"], "courant": p["courant"],
            "nb_titres_reference": int(((df["date"] >= p["reference"][0]) & (df["date"] <= p["reference"][1])).sum()),
            "nb_titres_courant": int(((df["date"] >= p["courant"][0]) & (df["date"] <= p["courant"][1])).sum()),
            **resume,
            "derive_globale": resume["part_colonnes_en_derive"] >= p["seuil_part_colonnes"],
            "colonnes": par_colonne,
        }
        OUT_JSON.write_text(json.dumps(metriques, indent=2, ensure_ascii=False), encoding="utf-8")

        mlflow.log_metrics({"colonnes_en_derive": resume["nb_colonnes_en_derive"],
                            "part_colonnes_en_derive": resume["part_colonnes_en_derive"],
                            **{f"distance_{c}": v["distance"] for c, v in par_colonne.items()}})
        mlflow.log_artifact(str(OUT_HTML))
        mlflow.log_artifact(str(OUT_JSON))

    print(f"Référence {p['reference'][0]} → {p['reference'][1]} : {metriques['nb_titres_reference']:,} titres")
    print(f"Courant   {p['courant'][0]} → {p['courant'][1]} : {metriques['nb_titres_courant']:,} titres\n")
    print(f"Colonnes en dérive : {resume['nb_colonnes_en_derive']} sur {len(par_colonne)} "
          f"({100 * resume['part_colonnes_en_derive']:.0f} %)"
          f"  ->  dérive globale : {'OUI' if metriques['derive_globale'] else 'non'}\n")
    for col, v in sorted(par_colonne.items(), key=lambda kv: -kv[1]["distance"]):
        print(f"  {'DÉRIVE' if v['derive'] else 'stable':7} {col:16} distance {v['distance']:.3f}  (seuil {v['seuil']})")
    print(f"\nRapport : {OUT_HTML}  |  Chiffres : {OUT_JSON}")


if __name__ == "__main__":
    main()
