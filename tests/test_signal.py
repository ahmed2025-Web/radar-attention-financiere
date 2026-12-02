"""Tests du calcul du signal (src/04_signal.py) sur des données synthétiques."""
import numpy as np
import pandas as pd

PARAMS = {"fenetre": 12, "min_historique": 6, "min_titres": 5, "seuil_emergent": 2.0}


def fabriquer_donnees(nb_mois=30, bas=8, haut=13, graine=0):
    """Deux thèmes, `nb_mois` mois, entre `bas` et `haut - 1` titres par thème et par mois.

    Le nombre de titres VARIE d'un mois à l'autre : avec un nombre constant, l'écart-type
    serait nul et le z-score vide, ce qui rendrait les tests trompeurs.
    """
    rng = np.random.default_rng(graine)
    mois = pd.date_range("2015-01-01", periods=nb_mois, freq="MS")
    lignes = []
    for m in mois:
        for label in ["A", "B"]:
            for i in range(int(rng.integers(bas, haut))):
                lignes.append({"mois": m, "label": label, "headline": f"{label}-{m:%Y%m}-{i}",
                               "sentiment": rng.uniform(-1, 1)})
    df = pd.DataFrame(lignes)
    total = df.groupby("mois").size().rename("total").reset_index()
    return df, total


def calculer(module_signal, df):
    total = df.groupby("mois").size().rename("total").reset_index()
    return module_signal.calculer_signal(df, total, PARAMS)


def test_la_grille_couvre_tous_les_themes_et_tous_les_mois(module_signal):
    df, _ = fabriquer_donnees()
    s = calculer(module_signal, df)
    assert len(s) == 2 * 30
    assert not s.duplicated(["label", "mois"]).any()


def test_emergent_est_un_vrai_booleen_sans_valeur_manquante(module_signal):
    """Régression : `emergent` contenait des valeurs manquantes quand l'historique manquait."""
    df, _ = fabriquer_donnees()
    s = calculer(module_signal, df)
    assert s["emergent"].dtype == bool
    assert not s["emergent"].isna().any()
    # les premiers mois n'ont pas assez d'historique : pas de z-score, donc jamais "émergent"
    assert s["attention_z"].isna().any()
    assert not s.loc[s["attention_z"].isna(), "emergent"].any()


def test_un_pic_dattention_est_detecte_comme_emergent(module_signal):
    df, _ = fabriquer_donnees()
    dernier = df["mois"].max()
    # le dernier mois, le thème A reçoit beaucoup plus de titres que d'habitude
    pic = pd.DataFrame({"mois": dernier, "label": "A",
                        "headline": [f"pic-{i}" for i in range(60)], "sentiment": 0.5})
    s = calculer(module_signal, pd.concat([df, pic], ignore_index=True))
    ligne = s[(s["label"] == "A") & (s["mois"] == dernier)].iloc[0]
    assert ligne["emergent"], f"le pic aurait dû être détecté (z = {ligne['attention_z']:.2f})"


def test_le_signal_ne_voit_pas_le_futur(module_signal):
    """Règle de base : l'attention inhabituelle d'un mois ne dépend que des mois PASSÉS.

    On bouleverse les 3 derniers mois : les z-scores de tous les mois antérieurs
    doivent rester strictement identiques.
    """
    df, _ = fabriquer_donnees()
    avant = calculer(module_signal, df)

    derniers = sorted(df["mois"].unique())[-3:]
    ajout = pd.DataFrame({"mois": np.repeat(derniers, 40), "label": "A",
                          "headline": [f"futur-{i}" for i in range(3 * 40)], "sentiment": -0.9})
    apres = calculer(module_signal, pd.concat([df, ajout], ignore_index=True))

    limite = derniers[0]
    a = avant[avant["mois"] < limite].reset_index(drop=True)["attention_z"].to_numpy(float)
    b = apres[apres["mois"] < limite].reset_index(drop=True)["attention_z"].to_numpy(float)
    assert (~np.isnan(a)).sum() > 10, "le test ne compare pas de vrais nombres"
    assert np.allclose(a, b, equal_nan=True)


def test_le_sentiment_est_ignore_quand_il_y_a_trop_peu_de_titres(module_signal):
    df, _ = fabriquer_donnees(bas=2, haut=4)                # moins de 5 titres (min_titres)
    s = calculer(module_signal, df)
    assert s["sentiment"].isna().all()
    assert not s["emergent"].any()


def test_lattention_est_un_pourcentage(module_signal):
    df, _ = fabriquer_donnees()
    s = calculer(module_signal, df)
    assert s["attention_pct"].between(0, 100).all()
