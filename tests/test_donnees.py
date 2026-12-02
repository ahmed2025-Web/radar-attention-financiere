"""Tests sur les données versionnées dans le dépôt et sur la configuration."""
import json

import pandas as pd
import pandera.errors
import pytest
import schemas
from common import charger_params

FICHIERS_VERSIONNES = [
    ("data/headlines_sentiment.parquet", schemas.valider_sentiment),
    ("data/signal_monthly.parquet", schemas.valider_signal),
]


@pytest.mark.parametrize("chemin, valider", FICHIERS_VERSIONNES)
def test_les_donnees_du_depot_respectent_leurs_regles(racine, chemin, valider):
    """Ce sont les fichiers lus par la démo en ligne : ils doivent toujours être valides."""
    fichier = racine / chemin
    assert fichier.exists(), f"{chemin} manque : la démo ne pourrait pas démarrer"
    valider(pd.read_parquet(fichier))


def test_une_donnee_invalide_est_refusee():
    """Les règles Pandera doivent réellement bloquer : attention de 150 %, impossible."""
    ligne = {"label": "A", "mois": pd.Timestamp("2015-01-01"), "nb": 3, "total": 100,
             "attention_pct": 3.0, "sentiment": 0.1, "attention_z": 0.5, "signal": 0.05,
             "emergent": False}
    valide = pd.DataFrame([ligne])
    schemas.valider_signal(valide)                      # ne lève rien

    invalide = pd.DataFrame([{**ligne, "attention_pct": 150.0}])
    with pytest.raises(pandera.errors.SchemaErrors):
        schemas.valider_signal(invalide)


def test_un_booleen_emergent_manquant_est_refuse():
    """Le défaut trouvé au départ dans les données : `emergent` ne doit jamais être manquant."""
    ligne = {"label": "A", "mois": pd.Timestamp("2015-01-01"), "nb": 3, "total": 100,
             "attention_pct": 3.0, "sentiment": 0.1, "attention_z": 0.5, "signal": 0.05,
             "emergent": None}
    with pytest.raises(pandera.errors.SchemaErrors):
        schemas.valider_signal(pd.DataFrame([ligne]).astype({"emergent": "boolean"}))


def test_le_fichier_de_nommage_des_themes_est_coherent(racine):
    labels = pd.read_csv(racine / "config" / "themes_labels.csv")
    assert list(labels.columns) == ["theme", "label", "kind"]
    assert labels["theme"].is_unique, "un numéro de thème ne doit être nommé qu'une fois"
    assert set(labels["kind"]) <= {"theme", "format", "ambigu"}
    assert labels["label"].str.len().min() > 0


def test_les_parametres_couvrent_toutes_les_etapes():
    params = charger_params()
    assert {"prepare", "topics", "sentiment", "signal", "drift"} <= set(params)


def test_le_rapport_de_derive_est_exploitable(racine):
    fichier = racine / "reports" / "drift_metrics.json"
    assert fichier.exists(), "reports/drift_metrics.json manque (étape drift)"
    m = json.loads(fichier.read_text(encoding="utf-8"))
    assert 0 <= m["part_colonnes_en_derive"] <= 1
    assert m["nb_titres_reference"] > 0 and m["nb_titres_courant"] > 0
    assert set(m["colonnes"]) >= {"sentiment", "label", "publisher"}
