"""Règles de validation des données (Pandera) pour chaque fichier du pipeline.

Chaque fonction `valider_*` renvoie le tableau s'il respecte toutes les règles, et lève
une erreur qui liste TOUTES les violations sinon. Appelées en fin d'étape et par la CI :
une donnée invalide arrête le pipeline avant l'étape suivante.
"""
import pandas as pd
from pandera.pandas import Check, Column, DataFrameSchema

PROBA = Check.in_range(0, 1)
SENTIMENTS = ["positive", "negative", "neutral"]

# --- étape 1 : titres préparés ------------------------------------------------------
SCHEMA_TITRES = DataFrameSchema(
    {
        "date": Column("datetime64[ns]", Check.ge(pd.Timestamp("2010-01-01"))),
        "mois": Column("datetime64[ns]"),
        "headline": Column(checks=Check.str_length(min_value=25, max_value=220)),
        "headline_clean": Column(checks=[Check.str_length(min_value=20),
                                         Check(lambda s: s.is_unique, error="doublons dans headline_clean")]),
        "publisher": Column(nullable=True),
        "stock": Column(nullable=True),
    },
    strict=False,
)

# --- étape 2 : titres + thème ---------------------------------------------------------
SCHEMA_THEMES = DataFrameSchema(
    {"theme": Column(int, Check.ge(-1))},     # -1 = titre non classé par HDBSCAN
    strict=False,
)

# --- étape 3 : titres + sentiment FinBERT -----------------------------------------------
SCHEMA_SENTIMENT = DataFrameSchema(
    {
        "headline": Column(checks=Check.str_length(min_value=1)),
        "theme": Column(int, Check.ge(0)),     # seuls les thèmes retenus sont notés
        "label": Column(checks=Check.str_length(min_value=1)),
        "kind": Column(checks=Check.isin(["theme"])),
        "p_positive": Column(float, PROBA, coerce=True),
        "p_negative": Column(float, PROBA, coerce=True),
        "p_neutral": Column(float, PROBA, coerce=True),
        "sentiment": Column(float, Check.in_range(-1, 1), coerce=True),
        "sentiment_label": Column(checks=Check.isin(SENTIMENTS)),
    },
    checks=Check(
        lambda df: ((df["p_positive"] + df["p_negative"] + df["p_neutral"]) - 1).abs() < 1e-3,
        error="les trois probabilités FinBERT doivent sommer à 1",
    ),
    strict=False,
)

# --- étape 4 : signal mensuel -----------------------------------------------------------
SCHEMA_SIGNAL = DataFrameSchema(
    {
        "label": Column(checks=Check.str_length(min_value=1)),
        "mois": Column("datetime64[ns]"),
        "nb": Column(checks=Check.ge(0)),
        "total": Column(checks=Check.gt(0)),
        "attention_pct": Column(float, Check.in_range(0, 100), coerce=True),
        "sentiment": Column(float, Check.in_range(-1, 1), nullable=True, coerce=True),
        "attention_z": Column(float, nullable=True, coerce=True),
        "signal": Column(float, nullable=True, coerce=True),
        "emergent": Column(bool, nullable=False),   # jamais manquant : False s'il n'y a pas assez d'historique
    },
    unique=["label", "mois"],      # une seule ligne par thème et par mois
    strict=False,
)


def _valider(schema, df):
    return schema.validate(df, lazy=True)


def valider_titres(df):
    return _valider(SCHEMA_TITRES, df)


def valider_themes(df):
    return _valider(SCHEMA_THEMES, df)


def valider_sentiment(df):
    return _valider(SCHEMA_SENTIMENT, df)


def valider_signal(df):
    return _valider(SCHEMA_SIGNAL, df)
