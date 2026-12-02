# Radar d'attention financière

Projet personnel de NLP appliqué à la presse financière : **quels thèmes occupent l'actualité, avec quel ton, et lesquels émergent ?**

À partir de ~62 000 titres de presse financière anglophone (2010 à 2020), le pipeline :

1. regroupe les titres par **thème** (topic modeling) ;
2. mesure l'**attention** portée à chaque thème mois par mois ;
3. note le **sentiment** de chaque titre avec un modèle spécialisé en finance (FinBERT) ;
4. combine les deux en un **signal** et détecte les thèmes **émergents** ;
5. présente le tout dans un **tableau de bord** Streamlit.

> C'est une version miniature d'une chaîne d'analyse documentaire utilisée en gestion d'actifs. Je l'ai construite pour apprendre ; ce n'est pas un outil d'investissement.

**Démo en ligne : https://radar-attention-financiere.streamlit.app**

Le pipeline est reproductible, validé et surveillé avec des outils MLOps : voir la section [MLOps](#mlops-reproductibilité-validation-et-surveillance).

## Résultats

Sur 125 mois (février 2010 à juin 2020) et 19 thèmes retenus, le détecteur d'émergence (z-score de l'attention ≥ 2) relève 57 épisodes. Les plus marquants correspondent à des événements que l'on peut vérifier en lisant les titres :

| Mois | Thème | z-score | Ce que disent les titres |
|---|---|---|---|
| 2015-01 | Europe, Brexit & Grèce | 18,4 | « ECB warns incoming Greek government », craintes de « Grexit » |
| 2012-02 | Europe, Brexit & Grèce | 10,6 | « Stocks Turn Lower After Greek Bailout » |
| 2019-08 | Chine & commerce international | 5,3 | « How China Could Respond To The Latest Tariffs » |
| 2014-12 | Énergie (pétrole, gaz) | 5,6 | « Oil Stays Low », annonces d'investissement pour 2015 (lien avec la chute du pétrole plausible, moins net) |

Côté sentiment, le thème **Europe, Brexit & Grèce** est le plus négatif (score moyen −0,16) et **Biotech & santé** le plus positif (+0,24). Sur l'ensemble, FinBERT classe 63 % des titres comme neutres, 20 % positifs et 17 % négatifs.

## Pipeline

```
src/01_prepare_data.py   nettoyage, filtrage des titres au format répétitif, échantillon par mois
src/02_topics.py         embeddings (MiniLM) + BERTopic (UMAP + HDBSCAN), attention mensuelle
config/themes_labels.csv nommage des thèmes, exclusion des thèmes "format" ou ambigus
src/03_sentiment.py      sentiment FinBERT : score = P(positif) - P(négatif)
src/04_signal.py         z-score glissant de l'attention, signal = z-score x sentiment
src/05_drift.py          rapport de dérive (Evidently)
src/schemas.py           règles de validation des données (Pandera)
src/common.py            paramètres et suivi MLflow
params.yaml, dvc.yaml    réglages et description du pipeline reproductible (DVC)
tests/, .github/         tests automatiques et intégration continue
app.py                   tableau de bord Streamlit
```

**Données** : [`ashraq/financial-news`](https://huggingface.co/datasets/ashraq/financial-news) (Hugging Face), 1,8 million de titres avec date, éditeur et action concernée.

### Choix de méthode

- **Embeddings + BERTopic** plutôt que LDA : les titres sont courts, et les embeddings capturent le sens mieux que le simple comptage de mots.
- **FinBERT** plutôt qu'un modèle de sentiment généraliste : en finance, « les pertes se réduisent » est positif et « la dette augmente » est négatif, ce qu'un modèle entraîné sur des avis clients rate souvent.
- **Z-score calculé sur le passé uniquement** (fenêtre de 12 mois décalée d'un mois) : le score d'un mois n'utilise jamais d'information du futur. C'est la règle de base pour un signal.
- **Attention en part des titres du mois** (et non en nombre) pour que les mois restent comparables.

## Ma démarche, et ce qui n'a pas marché du premier coup

Le premier essai donnait 29 thèmes dont les plus gros étaient inutilisables : « buys, sells, shares » regroupait des ventes d'actions par des dirigeants, un autre groupe les résultats trimestriels. Le modèle regroupait les titres par **format**, pas par **sujet**, parce que le jeu de données est dominé par des titres automatiques sur des entreprises précises.

Corrections apportées :
- retrait des titres au format répétitif (ventes d'actions, résultats, relèvements de notes, positions de fonds) : environ 248 000 titres écartés ;
- nettoyage du texte avant calcul des embeddings (codes boursiers, chiffres, suffixes de site) ;
- liste de mots génériques exclue des mots-clés (« stock », « market », « shares »...) ;
- **examen des thèmes obtenus** (mots-clés et titres d'exemple) : 19 retenus et nommés, 7 écartés comme « formats », 11 comme ambigus (voir `config/themes_labels.csv`).

## Limites (à connaître avant de s'en servir)

- **43 % des titres ne sont dans aucun thème** (cas normal avec HDBSCAN sur ce type de données). Les thèmes retenus ne représentent qu'environ 19 000 titres sur 62 000.
- **Le nommage des thèmes est subjectif.** Il repose sur les mots-clés et sur des exemples de titres ; seuls quelques thèmes (Chine, immobilier, Europe, banques, énergie) ont été vérifiés en détail. Les autres noms reposent surtout sur les mots-clés.
- **Peu de titres par thème et par mois** (15 à 50 pour les épisodes d'émergence) : les z-scores extrêmes (jusqu'à 18) sont instables et ne doivent pas être pris au pied de la lettre. Un seuil sur l'écart-type ou davantage de données les stabiliserait.
- **L'échantillon est plafonné à 500 titres par mois**, tirés au hasard ; l'attention mesurée est une part de cet échantillon.
- **Le sentiment est calculé sur les titres seuls**, pas sur les articles complets. Environ 63 % sont jugés neutres, ce qui limite l'information portée par le score.
- **Le signal n'a pas été confronté à des rendements de marché.** Je n'ai vérifié que la cohérence avec des événements connus (tableau ci-dessus) ; rien ne montre qu'il aurait une valeur prédictive.
- **Biais du jeu de données** : presse anglophone surtout américaine, quelques éditeurs dominants (Seeking Alpha, Zacks, GuruFocus).

## Pistes d'amélioration

- Tester si l'attention ou le signal précèdent les mouvements d'indices sectoriels (c'est la vraie question).
- Comparer BERTopic à d'autres approches (LDA, classification zero-shot avec des thèmes définis à l'avance).
- Utiliser le texte des articles plutôt que les titres, et comparer plusieurs modèles de sentiment.
- Stabiliser les z-scores (plancher sur l'écart-type, fenêtre plus longue).

## MLOps : reproductibilité, validation et surveillance

Le pipeline applique des pratiques MLOps **à petite échelle**. Ce n'est pas un système en production : la démo en ligne lit des fichiers déjà calculés.

| Besoin | Outil | Ce qui est fait ici |
|---|---|---|
| Pipeline reproductible | DVC (`dvc.yaml`, `params.yaml`) | 5 étapes enchaînées ; `dvc repro` ne relance que ce qui a changé ; tous les réglages sont dans `params.yaml` |
| Versionner données et modèle | DVC | Les gros fichiers (embeddings, titres préparés, modèle BERTopic) sont dans le cache DVC ; les petits fichiers lus par la démo restent dans git |
| Valider les données | Pandera (`src/schemas.py`) | Des règles sur la sortie de chaque étape ; une donnée invalide arrête le pipeline. Elles ont révélé 25 valeurs manquantes dans la colonne `emergent`, corrigées |
| Suivre les exécutions | MLflow (`src/common.py`) | Chaque étape enregistre ses paramètres et ses métriques (nombre de thèmes, part de titres non classés, répartition FinBERT, épisodes émergents...) |
| Surveiller la dérive | Evidently (`src/05_drift.py`) | Compare 2010-2014 à 2018-2020 ; produit `reports/drift.html` et `reports/drift_metrics.json` |
| Éviter les régressions | pytest + GitHub Actions | 15 tests : calcul du signal, validité des données versionnées, démarrage du tableau de bord ; la CI vérifie aussi la définition du pipeline DVC |

### Reproductibilité vérifiée

Le pipeline complet a été relancé avec `dvc repro` à partir des données brutes. Résultat : les mêmes 39 thèmes, chaque titre rattaché au même thème, des sorties de FinBERT strictement identiques et le même signal (57 épisodes d'émergence). Seul changement : la colonne `emergent` ne contient plus de valeurs manquantes.

Le test « le signal ne voit pas le futur » a lui-même été vérifié : il échoue bien quand on casse volontairement le calcul pour utiliser la moyenne de toute la période.

### Ce que la surveillance a montré

Entre 2010-2014 et 2018-2020, **6 colonnes sur 8 dérivent**, surtout la longueur des titres (distance 0,88) et l'éditeur (0,67). La composition des sources a beaucoup changé, ce qui explique probablement une partie du décalage de sentiment : le signal est à comparer avec prudence dans le temps. La cause n'a pas été isolée.

### Limites du volet MLOps

- **Pas de mise en production** : il n'y a pas de service qui reçoit de nouvelles données, donc ni surveillance continue (Prometheus, Grafana) ni réentraînement automatique.
- **FinBERT est un modèle préentraîné**, non réentraîné : on suit sa version, ses sorties et leur dérive. Le modèle de thèmes (BERTopic) est entraîné ici et versionné avec DVC.
- **Pas de stockage distant DVC** (`dvc push` reste à brancher) et le suivi MLflow est local (`mlflow.db`, non versionné).
- **Le nommage des thèmes est lié à leurs numéros** (`config/themes_labels.csv`). C'est reproductible ici, mais changer les paramètres de l'étape thèmes oblige à relire ce fichier.

```bash
dvc repro                                           # relance les étapes nécessaires
dvc dag                                             # affiche l'enchaînement des étapes
mlflow ui --backend-store-uri sqlite:///mlflow.db   # consulter les exécutions
pytest                                              # tests automatiques
```

## Installation et lancement

Python 3.12, sans carte graphique nécessaire (le calcul des embeddings prend une dizaine de minutes sur CPU, FinBERT une vingtaine).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-pipeline.txt

python src/01_prepare_data.py   # télécharge et prépare les données
python src/02_topics.py         # thèmes et attention
python src/03_sentiment.py      # sentiment FinBERT
python src/04_signal.py         # signal et émergence
streamlit run app.py            # tableau de bord
```

Les fichiers `data/signal_monthly.parquet` et `data/headlines_sentiment.parquet` sont fournis : on peut lancer le tableau de bord directement, sans refaire les calculs, avec seulement `pip install -r requirements.txt` puis `streamlit run app.py`.

## Outils

Python, pandas, sentence-transformers, BERTopic (UMAP, HDBSCAN), Hugging Face Transformers (FinBERT), scikit-learn, Plotly, Streamlit, DVC, MLflow, Pandera, Evidently, pytest, GitHub Actions.
