"""Étape 4 : combiner attention et sentiment en un signal.

Pour chaque thème et chaque mois on calcule :

- attention_pct : part du thème dans TOUS les titres du mois (en %)
- attention_z   : à quel point l'attention de ce mois est inhabituelle par rapport
                  aux 12 mois précédents (un z-score : +2 = deux écarts-types au-dessus)
- sentiment     : score moyen FinBERT des titres du thème ce mois-là (-1 à +1)
- signal        : attention_z x sentiment. Il est fort quand un thème attire soudain
                  beaucoup d'attention ET que le ton est marqué (positif ou négatif).

Un thème est dit "émergent" quand son attention dépasse nettement son niveau habituel
(attention_z >= SEUIL_EMERGENT) sur un mois où il a un nombre minimal de titres.

IMPORTANT : le z-score n'utilise que le passé (fenêtre décalée d'un mois), pour ne
jamais "voir le futur". C'est la règle de base quand on construit un signal.
"""
from pathlib import Path

import numpy as np
import pandas as pd

IN = Path("data/headlines_sentiment.parquet")        # titres des thèmes retenus + sentiment
TOUS = Path("data/headlines_topics.parquet")         # tous les titres (pour les totaux mensuels)
OUT = Path("data/signal_monthly.parquet")

FENETRE = 12            # mois d'historique pour la normalisation
MIN_HISTORIQUE = 6      # il faut au moins 6 mois d'historique pour calculer le z-score
MIN_TITRES = 15         # sous ce nombre de titres, le score du mois est trop bruité
SEUIL_EMERGENT = 2.0


def main():
    df = pd.read_parquet(IN)
    total_mois = pd.read_parquet(TOUS).groupby("mois").size().rename("total").reset_index()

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

    # z-score de l'attention sur les FENETRE mois précédents (shift(1) = sans le mois courant)
    passe = s.groupby("label")["attention_pct"].shift(1)
    moy = passe.groupby(s["label"]).rolling(FENETRE, min_periods=MIN_HISTORIQUE).mean().reset_index(level=0, drop=True)
    ecart = passe.groupby(s["label"]).rolling(FENETRE, min_periods=MIN_HISTORIQUE).std().reset_index(level=0, drop=True)
    s["attention_z"] = (s["attention_pct"] - moy) / ecart.replace(0, np.nan)

    # sentiment peu fiable quand il y a trop peu de titres
    s.loc[s["nb"] < MIN_TITRES, "sentiment"] = np.nan
    s["signal"] = s["attention_z"] * s["sentiment"]
    s["emergent"] = (s["attention_z"] >= SEUIL_EMERGENT) & (s["nb"] >= MIN_TITRES)

    s.to_parquet(OUT, index=False)

    print(f"{s['label'].nunique()} thèmes x {s['mois'].nunique()} mois")
    print(f"Mois-thèmes 'émergents' détectés : {int(s['emergent'].sum())}\n")
    print("Les 10 plus forts épisodes d'émergence :")
    top = s[s["emergent"]].sort_values("attention_z", ascending=False).head(10)
    print(top[["mois", "label", "nb", "attention_z", "sentiment"]]
          .assign(mois=lambda x: x["mois"].dt.strftime("%Y-%m"))
          .to_string(index=False, max_colwidth=42, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
