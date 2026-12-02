"""Valide les fichiers de données versionnés dans le dépôt (utilisé par la CI).

    python src/validate_data.py

Code de sortie 0 si tout est valide, 1 sinon : la CI s'arrête alors avant de publier
quoi que ce soit. Affiche aussi un résumé de la dérive mesurée par Evidently (information,
sans effet sur le code de sortie : la dérive se surveille, elle ne bloque pas).
"""
import json
import sys
from pathlib import Path

import pandas as pd

from schemas import valider_sentiment, valider_signal

RACINE = Path(__file__).resolve().parent.parent
VERIFICATIONS = [
    ("data/headlines_sentiment.parquet", valider_sentiment),
    ("data/signal_monthly.parquet", valider_signal),
]


def main() -> int:
    echecs = 0
    for chemin, valider in VERIFICATIONS:
        fichier = RACINE / chemin
        try:
            df = pd.read_parquet(fichier)
            valider(df)
            print(f"OK      {chemin} ({len(df):,} lignes)")
        except Exception as erreur:        # noqa: BLE001 : on veut afficher puis échouer
            echecs += 1
            print(f"ÉCHEC   {chemin}\n{str(erreur)[:800]}")

    derive = RACINE / "reports" / "drift_metrics.json"
    if derive.exists():
        m = json.loads(derive.read_text(encoding="utf-8"))
        print(f"\nDérive (information) : {m['nb_colonnes_en_derive']} colonnes sur "
              f"{len(m['colonnes'])} entre {m['reference'][0][:4]}-{m['reference'][1][:4]} "
              f"et {m['courant'][0][:4]}-{m['courant'][1][:7]}")
    return 1 if echecs else 0


if __name__ == "__main__":
    sys.exit(main())
