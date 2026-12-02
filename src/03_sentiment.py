"""Étape 3 : analyse de sentiment adaptée à la finance, avec FinBERT.

FinBERT est un modèle déjà entraîné sur des textes financiers. Pour chaque titre,
il donne trois probabilités : positif, négatif, neutre. On résume ça en un seul
score entre -1 (très négatif) et +1 (très positif) :

    score = P(positif) - P(négatif)
"""
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

IN = Path("data/headlines_topics.parquet")
LABELS = Path("config/themes_labels.csv")
OUT = Path("data/headlines_sentiment.parquet")
MODELE = "ProsusAI/finbert"
BATCH = 64
MAX_TOKENS = 64          # les titres sont courts : 64 tokens suffisent largement


def main():
    df = pd.read_parquet(IN)
    # on ne note que les titres des thèmes retenus après relecture manuelle
    labels = pd.read_csv(LABELS)
    df = df.merge(labels, on="theme", how="left")
    df = df[df["kind"] == "theme"].reset_index(drop=True)
    textes = df["headline"].tolist()      # titre original : FinBERT lit du texte naturel
    print(f"{len(textes):,} titres à analyser avec {MODELE}")

    torch.set_num_threads(torch.get_num_threads())
    tokenizer = AutoTokenizer.from_pretrained(MODELE)
    modele = AutoModelForSequenceClassification.from_pretrained(MODELE).eval()
    # l'ordre des classes est défini par le modèle (positive / negative / neutral)
    etiquettes = [modele.config.id2label[i].lower() for i in range(modele.config.num_labels)]
    print("Classes du modèle :", etiquettes)

    # on trie par longueur pour minimiser le "padding" (plus rapide sur CPU)
    ordre = sorted(range(len(textes)), key=lambda i: len(textes[i]))
    probas = [None] * len(textes)

    with torch.inference_mode():
        for debut in range(0, len(ordre), BATCH):
            idx = ordre[debut:debut + BATCH]
            lot = [textes[i] for i in idx]
            entree = tokenizer(lot, padding=True, truncation=True,
                               max_length=MAX_TOKENS, return_tensors="pt")
            p = torch.softmax(modele(**entree).logits, dim=-1).numpy()
            for i, ligne in zip(idx, p):
                probas[i] = ligne
            if (debut // BATCH) % 100 == 0:
                print(f"  {debut:>6,} / {len(ordre):,}", flush=True)

    p = pd.DataFrame(probas, columns=[f"p_{e}" for e in etiquettes])
    df = pd.concat([df.reset_index(drop=True), p], axis=1)
    df["sentiment"] = df["p_positive"] - df["p_negative"]
    # attention : ne pas nommer cette colonne "label", c'est le nom du thème
    df["sentiment_label"] = p.idxmax(axis=1).str.replace("p_", "", regex=False)
    df.to_parquet(OUT, index=False)

    print("\nRépartition des sentiments :")
    print(df["sentiment_label"].value_counts(normalize=True).round(3).to_string())
    print(f"\nScore moyen : {df['sentiment'].mean():.3f}")
    print(f"Sauvegardé dans {OUT}")


if __name__ == "__main__":
    main()
