# Analyse de sentiment multilingue

Application Streamlit de classification de sentiments. Au démarrage, elle peut
choisir automatiquement entre XLM-RoBERTa et le BiLSTM léger, ou laisser
l'utilisateur sélectionner un modèle dans la barre latérale.

Les deux modèles prédisent trois classes dans l'ordre `Négatif`, `Neutre`,
`Positif`. XLM-RoBERTa traite le texte brut et tronque à 128 tokens. Le BiLSTM
utilise son tokenizer et son prétraitement anglais historiques; il est plus
léger, mais ses résultats multilingues peuvent être moins fiables.

## Aperçu du tableau de bord

![Vue principale du tableau de bord](screenshots/dashboard_1.png)

![Analyses et graphiques](screenshots/dashboard_2.png)

## Installation et lancement

Depuis la racine du projet :

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

Les deux modèles et leurs tokenizers sont chargés localement; aucun poids n'est
téléchargé au démarrage. La sélection automatique se base sur la RAM libre, le
nombre de cœurs CPU et la mémoire GPU disponible.
Le choix manuel de XLM-RoBERTa permet de tenter le chargement même si l’estimation
de RAM est insuffisante; l’application affiche alors la mémoire disponible, le
besoin estimé et un avertissement de risque.

## Contenu principal

- `app.py` : interface Streamlit et analyses individuelles ou par fichier.
- `model.py` : chargement local du modèle Transformers, du tokenizer et des
  artefacts du BiLSTM, avec détection des ressources.
- `inference.py` : sélection du pipeline de tokenisation, prédiction par lots
  et probabilités.
- `evaluation.py` : évaluation sur le holdout historique.
- `models/sentiment_multilingual/` : configuration, poids, tokenizer et
  métadonnées du modèle multilingue.
- `notebook/Finetuning_multilingue_sentiment.ipynb` : notebook de fine-tuning.
- `REDMER_changement_model.md` : procédure de remplacement de l'ancien modèle.

L'application inclut aussi l'analyse des produits depuis `database.sqlite`,
l'import CSV/Excel pour l'analyse massive et l'export de rapports CSV et PDF.
Le rapport PDF comprend la synthèse, la répartition des sentiments, les tendances
mensuelles, les classements de produits par part d'avis positifs ou négatifs et
l'évaluation du modèle lorsqu'elle est disponible.

## Évaluation

La page « Évaluation du modèle » recalcule les métriques sur le holdout historique
de `data/Reviews.csv`, avec le même découpage stratifié que le notebook. Ce jeu a
déjà été utilisé lors du développement du modèle : ses résultats ne constituent
pas une évaluation indépendante.
