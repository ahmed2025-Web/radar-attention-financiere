"""Étape 4 : combiner attention et sentiment en un signal.

Pour chaque thème et chaque mois on calcule :

- attention_pct : part du thème dans TOUS les titres du mois (en %)
- attention_z   : à quel point l'attention de ce mois est inhabituelle par rapport
                  aux 12 mois précédents (un z-score : +2 = deux écarts-types au-dessus)
- sentiment     : score moyen FinBERT des titres du thème ce mois-là (-1 à +1)
- signal        : attention_z x sentiment. Il est fort quand un thème attire soudain
                  beaucoup d'attention ET que le ton est marqué (positif ou négatif).

Un thème est dit "émergent" quand son attention dépasse nettement son niveau habituel
(attention_z >= seuil_emergent) sur un mois où il a un nombre minimal de titres.

IMPORTANT : le z-score n'utilise que le passé (fenêtre décalée d'un mois), pour ne
jamais "voir le futur". C'est la règle de base quand on construit un signal, et un test
automatique (tests/test_signal.py) le vérifie.

Réglages : params.yaml (section `signal`). Sortie validée par Pandera et suivie par MLflow.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common import charger_params, suivi
from schemas import valider_signal

IN = Path("data/headlines_sentiment.parquet")        # titres des thèmes retenus + sentiment
TOUS = Path("data/headlines_topics.parquet")         # tous les titres (pour les totaux mensuels)
OUT = Path("data/signal_monthly.parquet")


def calculer_signal(df: pd.DataFrame, total_mois: pd.DataFrame, p: dict) -> pd.DataFrame:
    """df : titres des thèmes retenus avec leur sentiment ; total_mois : titres par mois."""
    # grille complète thème x mois (un mois sans titre = attention nulle, pas "manquant")
    mois = pd.date_range(df["mois"].min(), df["mois"].max(), freq="MS")
    labels = sorted(df["label"].unique())
    grille = pd.MultiIndex.from_product([labels, mois], names=["label", "mois"]).to_frame(index=False)

    stats = (df.groupby(["label", "mois"])
               .agg(nb=("headline", "size"), sentiment=("sentiment", "mean"))
               .reset_index())
    s = grille.merge(stats, on=["label", "mois"], how="left").merge(total_mois, on="mois", how="left")
    s["nb"] = s["nb"].fillna(0)
    s["attention_pct"] = 100 * s["nb"] / s["total"]
    s = s.sort_values(["label", "mois"]).reset_index(drop=True)

    # z-score de l'attention sur les `fenetre` mois précédents (shift(1) = sans le mois courant)
    passe = s.groupby("label")["attention_pct"].shift(1)
    fen = dict(window=p["fenetre"], min_periods=p["min_historique"])
    moy = passe.groupby(s["label"]).rolling(**fen).mean().reset_index(level=0, drop=True)
    ecart = passe.groupby(s["label"]).rolling(**fen).std().reset_index(level=0, drop=True)
    s["attention_z"] = (s["attention_pct"] - moy) / ecart.replace(0, np.nan)

    # sentiment peu fiable quand il y a trop peu de titres
    s.loc[s["nb"] < p["min_titres"], "sentiment"] = np.nan
    s["signal"] = s["attention_z"] * s["sentiment"]
    # un vrai booléen : False (et non "manquant") quand il n'y a pas assez d'historique
    s["emergent"] = ((s["attention_z"] >= p["seuil_emergent"]) & (s["nb"] >= p["min_titres"])
                     ).fillna(False).astype(bool)
    return s


def main():
    p = charger_params()["signal"]
    df = pd.read_parquet(IN)
    total_mois = pd.read_parquet(TOUS).groupby("mois").size().rename("total").reset_index()

    with suivi("04_signal", p) as mlflow:
        s = calculer_signal(df, total_mois, p)
        valider_signal(s)                    # une donnée invalide arrête le pipeline ici
        s.to_parquet(OUT, index=False)

        mlflow.log_metrics({
            "nb_themes": s["label"].nunique(),
            "nb_mois": s["mois"].nunique(),
            "episodes_emergents": int(s["emergent"].sum()),
        })

        print(f"{s['label'].nunique()} thèmes x {s['mois'].nunique()} mois")
        print(f"Mois-thèmes 'émergents' détectés : {int(s['emergent'].sum())}\n")
        print("Les 10 plus forts épisodes d'émergence :")
        top = s[s["emergent"]].sort_values("attention_z", ascending=False).head(10)
        print(top[["mois", "label", "nb", "attention_z", "sentiment"]]
              .assign(mois=lambda x: x["mois"].dt.strftime("%Y-%m"))
              .to_string(index=False, max_colwidth=42, float_format=lambda x: f"{x:.2f}"))
        print(f"\nValidation Pandera : OK. Sauvegardé dans {OUT}")


if __name__ == "__main__":
    main()
