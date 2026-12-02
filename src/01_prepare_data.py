"""Étape 1 : préparer les données.

On télécharge des titres de presse financière (Hugging Face), on les nettoie,
puis on prend un échantillon équilibré dans le temps (le même nombre de titres
par mois au maximum), pour que les courbes d'attention ne reflètent pas
simplement le fait qu'il y a plus de données certains mois.

Réglages : params.yaml (section `prepare`). Sortie validée par Pandera et suivie par MLflow.
"""
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from common import charger_params, suivi
from schemas import valider_titres

# Titres "format" : ventes d'actions de dirigeants, résultats trimestriels, relèvements de
# notes, etc. Ils parlent d'UNE entreprise à un instant donné, pas d'un thème de fond, et
# ils dominent le jeu de données. On les retire pour que les thèmes soient des sujets.
FORMAT_REPETITIF = re.compile(
    r"\b(sells|buys|acquires|purchases|sold|bought)\b.*\bshares\b"
    r"|\b(buys|sells|reduces|trims|adds)\b[^,]*,"          # fonds qui listent leurs positions
    r"|earnings call|\bq[1-4]\b|\b[1-4]q\b|\bfy ?\d{2,4}\b|\d{4} (q[1-4]|results)"
    r"|52-week|tale of the tape|oversold|overbought|price target"
    r"|\bbeats?\b|\bmiss(es)?\b|\bupgrade[sd]?\b|\bdowngrade[sd]?\b|\bestimates?\b"
    r"|stocks? that|biggest movers|top movers|trade ideas|investment ideas|stock picks"
    r"|\bdividend\b|\bearnings (preview|report|surprise)\b|\b(buy|sell|hold) rating\b",
    re.IGNORECASE,
)

OUT = Path("data/headlines.parquet")


def nettoyer_titre(titre: str) -> str:
    """Enlève ce qui fait regrouper les titres par format ou par entreprise."""
    t = re.sub(r"\([^)]{1,25}\)", " ", titre)                     # (IDXX), (NYSE:BXP)
    t = re.sub(r"\s+[-–|]\s+(Analyst Blog|Zacks[^-]*|Investment Ideas|Seeking Alpha)$", "", t, flags=re.I)
    t = re.sub(r"\b\d[\d.,%$]*\b", " ", t)                        # chiffres, montants
    t = re.sub(r"[^\w\s'&-]", " ", t)                             # ponctuation
    return re.sub(r"\s+", " ", t).strip()


def main():
    p = charger_params()["prepare"]
    OUT.parent.mkdir(exist_ok=True)

    with suivi("01_prepare_data", p) as mlflow:
        print(f"Téléchargement de {p['dataset']} ...")
        ds = load_dataset(p["dataset"], split="train")
        df = ds.to_pandas()
        n_brut = len(df)
        print(f"  {n_brut:,} lignes brutes, colonnes : {list(df.columns)}")

        # --- nettoyage --------------------------------------------------------
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["headline"] = df["headline"].astype("string").str.strip()
        df = df.dropna(subset=["date", "headline"])

        # quelques dates valent 1970 (la "date zéro" des ordinateurs) : données invalides
        df = df[df["date"] >= p["date_min"]]

        # titres trop courts ou trop longs = souvent du bruit
        longueur = df["headline"].str.len()
        df = df[(longueur >= 25) & (longueur <= 220)]

        # un même titre est souvent publié pour plusieurs actions : on le garde une fois
        avant = len(df)
        df = df.drop_duplicates(subset=["headline"])
        n_doublons = avant - len(df)
        print(f"  {n_doublons:,} doublons supprimés, {len(df):,} titres restants")

        # on retire les titres au format répétitif (voir FORMAT_REPETITIF)
        avant = len(df)
        df = df[~df["headline"].str.contains(FORMAT_REPETITIF, na=False)]
        n_format = avant - len(df)
        print(f"  {n_format:,} titres au format répétitif retirés, {len(df):,} restants")

        # version nettoyée du titre, utilisée pour l'analyse (l'original reste pour l'affichage)
        df["headline_clean"] = df["headline"].map(nettoyer_titre)
        df = df[df["headline_clean"].str.len() >= 20]
        df = df.drop_duplicates(subset=["headline_clean"])

        # --- échantillon équilibré par mois ------------------------------------
        df["mois"] = df["date"].dt.to_period("M").dt.to_timestamp()
        # on mélange tout, puis on garde les max_par_mois premiers titres de chaque mois
        echantillon = (
            df.sample(frac=1, random_state=p["seed"])
            .groupby("mois")
            .head(p["max_par_mois"])
            .sort_values("date")
            .reset_index(drop=True)
        )

        echantillon = echantillon[["date", "mois", "headline", "headline_clean", "publisher", "stock"]]
        valider_titres(echantillon)          # une donnée invalide arrête le pipeline ici
        echantillon.to_parquet(OUT, index=False)

        mlflow.log_metrics({
            "titres_bruts": n_brut,
            "doublons_supprimes": n_doublons,
            "titres_format_repetitif_retires": n_format,
            "titres_echantillon": len(echantillon),
            "mois_couverts": echantillon["mois"].nunique(),
        })

        print(f"\nÉchantillon : {len(echantillon):,} titres, "
              f"de {echantillon['date'].min().date()} à {echantillon['date'].max().date()}")
        print(f"Nombre de mois couverts : {echantillon['mois'].nunique()}")
        print(f"Validation Pandera : OK. Sauvegardé dans {OUT}")


if __name__ == "__main__":
    main()
