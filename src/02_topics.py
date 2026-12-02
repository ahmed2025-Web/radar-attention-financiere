"""Étape 2 : trouver les thèmes (topic modeling) et mesurer l'attention.

1. Chaque titre est transformé en un vecteur de nombres (embedding) qui représente
   son sens : deux titres qui parlent du même sujet ont des vecteurs proches.
2. BERTopic regroupe les vecteurs proches (UMAP pour réduire la dimension,
   HDBSCAN pour trouver les groupes) et décrit chaque groupe par ses mots-clés.
3. L'attention d'un thème = sa part des titres du mois (en %), ce qui permet de
   comparer les mois entre eux même si le nombre de titres varie.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from umap import UMAP

IN = Path("data/headlines.parquet")
EMB = Path("data/embeddings.npy")
OUT_TITRES = Path("data/headlines_topics.parquet")
OUT_THEMES = Path("data/topics_info.csv")
OUT_ATTENTION = Path("data/attention_monthly.parquet")

MODELE = "sentence-transformers/all-MiniLM-L6-v2"   # petit, rapide, bon en anglais
NB_THEMES_CIBLE = 40
SEED = 42


def calculer_embeddings(textes):
    if EMB.exists():
        emb = np.load(EMB)
        if len(emb) == len(textes):
            print(f"Embeddings déjà calculés ({emb.shape}), on les réutilise.")
            return emb
    print("Calcul des embeddings (quelques minutes sur CPU) ...")
    modele = SentenceTransformer(MODELE, device="cpu")
    emb = modele.encode(textes, batch_size=128, show_progress_bar=False,
                        normalize_embeddings=True)
    np.save(EMB, emb)
    return emb


def main():
    df = pd.read_parquet(IN)
    textes = df["headline_clean"].tolist()      # version nettoyée (sans codes boursiers...)
    print(f"{len(df):,} titres à analyser")

    emb = calculer_embeddings(textes)

    umap = UMAP(n_neighbors=30, n_components=5, min_dist=0.0,
                metric="cosine", random_state=SEED)
    hdbscan = HDBSCAN(min_cluster_size=60, min_samples=10, metric="euclidean",
                      cluster_selection_method="eom", prediction_data=False)
    # mots vides anglais + mots génériques de la presse financière, qui décrivent
    # tous les thèmes sans en caractériser aucun
    mots_generiques = {
        "stock", "stocks", "share", "shares", "market", "markets", "inc", "corp", "co",
        "company", "companies", "announces", "announce", "new", "says", "say", "report",
        "reports", "year", "week", "day", "today", "time", "just", "may", "will", "could",
        "ahead", "big", "best", "top", "good", "goes", "gets", "get", "make", "makes",
        "analyst", "blog", "wall", "street", "investors", "investor", "investing",
    }
    vectoriseur = CountVectorizer(
        stop_words=list(ENGLISH_STOP_WORDS | mots_generiques),
        ngram_range=(1, 2), min_df=15,
    )

    print("Recherche des thèmes (UMAP + HDBSCAN) ...")
    topic_model = BERTopic(
        embedding_model=None,            # embeddings déjà calculés
        umap_model=umap,
        hdbscan_model=hdbscan,
        vectorizer_model=vectoriseur,
        nr_topics=NB_THEMES_CIBLE,
        calculate_probabilities=False,
        verbose=False,
    )
    topics, _ = topic_model.fit_transform(textes, embeddings=emb)
    df["theme"] = topics

    # --- description des thèmes -------------------------------------------
    info = topic_model.get_topic_info()
    info["mots_cles"] = info["Topic"].apply(
        lambda t: ", ".join(m for m, _ in topic_model.get_topic(t)[:6]) if t != -1 else "non classé"
    )
    info = info.rename(columns={"Topic": "theme", "Count": "nb_titres"})
    info[["theme", "nb_titres", "mots_cles"]].to_csv(OUT_THEMES, index=False)

    # --- attention mensuelle : part de chaque thème dans les titres du mois --
    comptes = df.groupby(["mois", "theme"]).size().rename("nb").reset_index()
    total_mois = df.groupby("mois").size().rename("total").reset_index()
    attention = comptes.merge(total_mois, on="mois")
    attention["attention_pct"] = 100 * attention["nb"] / attention["total"]
    attention.to_parquet(OUT_ATTENTION, index=False)

    df.to_parquet(OUT_TITRES, index=False)

    nb_non_classes = int((df["theme"] == -1).sum())
    print(f"\n{info['theme'].nunique() - 1} thèmes trouvés, "
          f"{nb_non_classes:,} titres non classés ({100 * nb_non_classes / len(df):.0f} %)\n")
    print(info[info["theme"] != -1][["theme", "nb_titres", "mots_cles"]]
          .to_string(index=False, max_colwidth=70))


if __name__ == "__main__":
    main()
