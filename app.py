"""Tableau de bord : radar d'attention financière.

Lancer avec :  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

BASE = Path(__file__).resolve().parent      # marche quel que soit le dossier de lancement
SIGNAL = BASE / "data" / "signal_monthly.parquet"
TITRES = BASE / "data" / "headlines_sentiment.parquet"

st.set_page_config(page_title="Radar d'attention financière", layout="wide")


@st.cache_data
def charger():
    return pd.read_parquet(SIGNAL), pd.read_parquet(TITRES)


if not SIGNAL.exists() or not TITRES.exists():
    st.error("Données manquantes : lance d'abord les scripts de src/ (voir le README).")
    st.stop()

signal, titres = charger()
tous_themes = sorted(signal["label"].unique())

st.title("Radar d'attention financière")
st.caption(
    "Quels thèmes occupent la presse financière, avec quel ton, et lesquels émergent ? "
    "Méthode : embeddings + BERTopic pour les thèmes, FinBERT pour le sentiment, "
    "z-score glissant (passé uniquement) pour l'attention inhabituelle."
)

# ---------------------------------------------------------------- filtres
with st.sidebar:
    st.header("Filtres")
    choix = st.multiselect("Thèmes", tous_themes, default=tous_themes[:5])
    debut, fin = st.select_slider(
        "Période",
        options=sorted(signal["mois"].unique()),
        value=(signal["mois"].min(), signal["mois"].max()),
        format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m"),
    )
    lissage = st.slider("Lissage (moyenne glissante, en mois)", 1, 6, 3)

if not choix:
    st.info("Choisis au moins un thème dans le menu de gauche.")
    st.stop()

s = signal[(signal["label"].isin(choix)) & (signal["mois"] >= debut) & (signal["mois"] <= fin)].copy()
for col in ["attention_pct", "sentiment"]:
    s[col + "_lisse"] = s.groupby("label")[col].transform(lambda x: x.rolling(lissage, min_periods=1).mean())

onglet1, onglet2, onglet3, onglet4 = st.tabs(
    ["Attention", "Sentiment", "Signal & émergence", "Titres"]
)

# ---------------------------------------------------------------- attention
with onglet1:
    st.subheader("Part de chaque thème dans les titres du mois")
    fig = px.line(s, x="mois", y="attention_pct_lisse", color="label",
                  labels={"attention_pct_lisse": "% des titres", "mois": "", "label": "Thème"})
    fig.update_layout(legend_orientation="h", legend_y=-0.25, height=480)
    st.plotly_chart(fig, width="stretch")
    st.caption("Part calculée sur tous les titres du mois (y compris ceux hors thème), "
               "ce qui rend les mois comparables entre eux.")

# ---------------------------------------------------------------- sentiment
with onglet2:
    st.subheader("Ton moyen des titres (−1 = négatif, +1 = positif)")
    fig = px.line(s, x="mois", y="sentiment_lisse", color="label",
                  labels={"sentiment_lisse": "Sentiment FinBERT", "mois": "", "label": "Thème"})
    fig.add_hline(y=0, line_dash="dot", line_color="gray")
    fig.update_layout(legend_orientation="h", legend_y=-0.25, height=480)
    st.plotly_chart(fig, width="stretch")
    st.caption("Mois ignorés quand un thème a moins de 15 titres (score trop bruité).")

# ---------------------------------------------------------------- signal
with onglet3:
    st.subheader("Attention inhabituelle (z-score) : tous thèmes")
    pivot = (signal[(signal["mois"] >= debut) & (signal["mois"] <= fin)]
             .pivot(index="label", columns="mois", values="attention_z"))
    pivot.columns = [c.strftime("%Y-%m") for c in pivot.columns]
    fig = px.imshow(pivot, aspect="auto", color_continuous_scale="RdBu_r",
                    zmin=-3, zmax=3, labels={"color": "z-score", "x": "", "y": ""})
    fig.update_layout(height=520)
    st.plotly_chart(fig, width="stretch")
    st.caption("Rouge = on en parle bien plus que d'habitude, bleu = bien moins. "
               "Le z-score ne compare qu'avec les 12 mois précédents (jamais le futur).")

    st.subheader("Épisodes d'émergence détectés (z ≥ 2)")
    emerg = (signal[signal["emergent"] & (signal["mois"] >= debut) & (signal["mois"] <= fin)]
             .sort_values("attention_z", ascending=False)
             [["mois", "label", "nb", "attention_pct", "attention_z", "sentiment", "signal"]]
             .assign(mois=lambda x: x["mois"].dt.strftime("%Y-%m")))
    st.dataframe(
        emerg.rename(columns={"label": "Thème", "nb": "Nb titres", "attention_pct": "Attention %",
                              "attention_z": "z-score", "sentiment": "Sentiment", "signal": "Signal",
                              "mois": "Mois"}),
        hide_index=True, width="stretch",
        column_config={"Attention %": st.column_config.NumberColumn(format="%.2f"),
                       "z-score": st.column_config.NumberColumn(format="%.2f"),
                       "Sentiment": st.column_config.NumberColumn(format="%.2f"),
                       "Signal": st.column_config.NumberColumn(format="%.2f")},
    )

# ---------------------------------------------------------------- titres
with onglet4:
    st.subheader("Lire les titres derrière les chiffres")
    c1, c2 = st.columns(2)
    theme = c1.selectbox("Thème", choix)
    mois_dispo = sorted(titres.loc[titres["label"] == theme, "mois"].unique())
    mois = c2.selectbox("Mois", mois_dispo[::-1], format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m"))
    ex = titres[(titres["label"] == theme) & (titres["mois"] == mois)]
    st.write(f"{len(ex)} titres ce mois-là, sentiment moyen {ex['sentiment'].mean():+.2f}")
    st.dataframe(
        ex.sort_values("sentiment")[["date", "headline", "sentiment"]]
        .rename(columns={"date": "Date", "headline": "Titre", "sentiment": "Sentiment"}),
        hide_index=True, width="stretch",
    )
