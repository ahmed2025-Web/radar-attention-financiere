"""Outils communs aux étapes du pipeline : paramètres et suivi MLflow."""
from contextlib import contextmanager
from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parent.parent
FICHIER_PARAMS = RACINE / "params.yaml"
EXPERIENCE = "radar-attention-financiere"


def charger_params() -> dict:
    with open(FICHIER_PARAMS, encoding="utf-8") as f:
        return yaml.safe_load(f)


def aplatir(params: dict, prefixe: str = "") -> dict:
    """{'topics': {'seed': 42}} -> {'topics.seed': 42}, le format attendu par MLflow."""
    plat = {}
    for cle, valeur in params.items():
        nom = f"{prefixe}{cle}"
        if isinstance(valeur, dict):
            plat.update(aplatir(valeur, nom + "."))
        else:
            plat[nom] = valeur
    return plat


@contextmanager
def suivi(nom_etape: str, params_etape: dict):
    """Ouvre une exécution MLflow pour une étape du pipeline.

    Le suivi est stocké en local (base SQLite `mlflow.db`, ignorée par git). Pour le
    consulter : `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
    """
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{RACINE / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIENCE)
    with mlflow.start_run(run_name=nom_etape):
        mlflow.set_tag("etape", nom_etape)
        mlflow.log_params(aplatir(params_etape))
        yield mlflow
