"""Test de fumée du tableau de bord : il se charge et réagit aux filtres sans erreur."""
from streamlit.testing.v1 import AppTest


def test_le_tableau_de_bord_se_charge_sans_erreur(racine):
    at = AppTest.from_file(str(racine / "app.py"), default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.label for t in at.tabs] == ["Attention", "Sentiment", "Signal & émergence", "Titres"]


def test_le_changement_de_theme_ne_casse_rien(racine):
    at = AppTest.from_file(str(racine / "app.py"), default_timeout=90).run()
    themes = at.multiselect[0].options
    at.multiselect[0].set_value(themes[:2]).run()
    assert not at.exception, [e.value for e in at.exception]
