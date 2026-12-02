"""Étape 3 : analyse de sentiment adaptée à la finance, avec FinBERT.

FinBERT est un modèle déjà entraîné sur des textes financiers. Pour chaque titre,
il donne trois probabilités : positif, négatif, neutre. On résume ça en un seul
score entre -1 (très négatif) et +1 (très positif) :

    score = P(positif) - P(négatif)

Réglages : params.yaml (section `sentiment`). Sortie validée par Pandera et suivie par MLflow.
"""
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import charger_params, suivi
from schemas import valider_sentiment

IN = Path("data/headlines_topics.parquet")
LABELS = Path("config/themes_labels.csv")
OUT = Path("data/headlines_sentiment.parquet")


def main():
    params = charger_params()["sentiment"]
    df = pd.read_parquet(IN)
    # on ne note que les titres des thèmes retenus après examen des thèmes
    labels = pd.read_csv(LABELS)
    df = df.merge(labels, on="theme", how="left")
    df = df[df["kind"] == "theme"].reset_index(drop=True)
    textes = df["headline"].tolist()      # titre original : FinBERT lit du texte naturel
    print(f"{len(textes):,} titres à analyser avec {params['modele']}")

    with suivi("03_sentiment", params) as mlflow:
        torch.set_num_threads(torch.get_num_threads())
        tokenizer = AutoTokenizer.from_pretrained(params["modele"])
        modele = AutoModelForSequenceClassification.from_pretrained(params["modele"]).eval()
        # l'ordre des classes est défini par le modèle (positive / negative / neutral)
        etiquettes = [modele.config.id2label[i].lower() for i in range(modele.config.num_labels)]
        print("Classes du modèle :", etiquettes)

        # on trie par longueur pour minimiser le "padding" (plus rapide sur CPU)
        ordre = sorted(range(len(textes)), key=lambda i: len(textes[i]))
        probas = [None] * len(textes)

        with torch.inference_mode():
            for debut in range(0, len(ordre), params["batch"]):
                idx = ordre[debut:debut + params["batch"]]
                lot = [textes[i] for i in idx]
                entree = tokenizer(lot, padding=True, truncation=True,
                                   max_length=params["max_tokens"], return_tensors="pt")
                proba = torch.softmax(modele(**entree).logits, dim=-1).numpy()
                for i, ligne in zip(idx, proba):
                    probas[i] = ligne
                if (debut // params["batch"]) % 100 == 0:
                    print(f"  {debut:>6,} / {len(ordre):,}", flush=True)

        p = pd.DataFrame(probas, columns=[f"p_{e}" for e in etiquettes])
        df = pd.concat([df.reset_index(drop=True), p], axis=1)
        df["sentiment"] = df["p_positive"] - df["p_negative"]
        # attention : ne pas nommer cette colonne "label", c'est le nom du thème
        df["sentiment_label"] = p.idxmax(axis=1).str.replace("p_", "", regex=False)

        valider_sentiment(df)                # une donnée invalide arrête le pipeline ici
        df.to_parquet(OUT, index=False)

        repartition = df["sentiment_label"].value_counts(normalize=True)
        mlflow.log_metrics({
            "titres_notes": len(df),
            "sentiment_moyen": float(df["sentiment"].mean()),
            **{f"part_{k}": round(float(v), 4) for k, v in repartition.items()},
        })

        print("\nRépartition des sentiments :")
        print(repartition.round(3).to_string())
        print(f"\nScore moyen : {df['sentiment'].mean():.3f}")
        print(f"Validation Pandera : OK. Sauvegardé dans {OUT}")


if __name__ == "__main__":
    main()
