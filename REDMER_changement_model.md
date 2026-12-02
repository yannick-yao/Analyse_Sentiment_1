# Procédure de changement de modèle

## Changement effectué

L'application utilisait le BiLSTM PyTorch `models/best_model.pt`, accompagné de
`models/tokenizer.json`. XLM-RoBERTa a été ajouté dans
`models/sentiment_multilingual/`. L'application peut désormais choisir
automatiquement entre les deux ou permettre une sélection manuelle dans la barre
latérale.

Le dossier contient les poids `model.safetensors`, `config.json`, le tokenizer
et `best_model_info.json`. Ce modèle de classification a trois étiquettes dans
l'ordre `Négatif`, `Neutre`, `Positif`, et la longueur maximale utilisée au
fine-tuning est de 128 tokens.

Les artefacts `models/best_model.pt` et `models/tokenizer.json` du BiLSTM ont été
conservés et son chargeur ainsi que son pipeline de prétraitement ont été
réintégrés.

## Modifications apportées

1. `model.py` mesure la RAM libre, les cœurs CPU physiques et la mémoire GPU,
   puis recommande le modèle adapté.
2. XLM-RoBERTa est admissible si la RAM libre dépasse deux fois la taille de ses
   poids, plus 1 Gio. Le mode automatique le recommande si un GPU a au moins
   1,5 fois la taille des poids plus 512 Mio libres, ou si le CPU a au moins
   quatre cœurs physiques.
3. Le BiLSTM est admissible si la RAM libre dépasse deux fois la taille de ses
   poids, plus 512 Mio. Si les conditions XLM-RoBERTa ne sont pas réunies, le
   mode automatique recommande ce modèle léger. L'interface permet de choisir
   manuellement entre les modèles admissibles. Le passage à l'autre choix vide
   le cache du modèle précédent pour éviter de conserver les deux en mémoire.
4. `inference.py` sélectionne le bon tokenizer et la bonne inférence :
   Transformers pour XLM-RoBERTa, tokenizer Keras compatible et prétraitement
   anglais historique pour le BiLSTM.
5. Les deux modèles utilisent le même ordre de classes. `requirements.txt`
   déclare `transformers` et `psutil`.

Ces seuils sont des estimations matérielles, pas un benchmark garanti du temps
de réponse. Le BiLSTM reste une solution de repli plus légère; son entraînement
est principalement anglais.

## Remplacer le modèle à l'avenir

1. Entraîner ou choisir un modèle compatible avec
   `AutoModelForSequenceClassification` et enregistrer ensemble ses poids et
   son tokenizer dans un dossier de modèle.
2. Copier les fichiers du modèle dans `models/sentiment_multilingual/`.
   Conserver au minimum `config.json`, les poids du modèle, les fichiers du
   tokenizer et `best_model_info.json`.
3. Vérifier que `config.json` contient les identifiants de classes dans le bon
   ordre (`id2label` et `label2id`) et que `best_model_info.json` contient le
   `max_len` retenu à l'entraînement. Les trois noms doivent rester cohérents
   avec `Négatif`, `Neutre`, `Positif`, car les rapports et l'évaluation utilisent
   cet ordre.
4. Si le nouveau modèle dépend d'une autre bibliothèque ou d'une version
   minimale particulière, déclarer cette dépendance dans `requirements.txt`.
5. Vérifier que le chargement fonctionne hors ligne, puis tester une prédiction
   sur un texte de chaque langue d'entraînement et contrôler la forme des
   probabilités (trois classes, somme proche de 1).
6. Démarrer l'application et vérifier les modes individuel, CSV/Excel et
   évaluation. L'évaluation du holdout historique recalcule les métriques du
   modèle courant; les anciennes métriques ne doivent pas être réutilisées
   comme résultats du nouveau modèle.

Pour revenir à l'ancien modèle, restaurer conjointement l'ancien chargeur et son
pipeline de tokenisation/prétraitement. Il ne suffit pas de remplacer les poids :
les deux modèles ont des architectures et des tokenizers incompatibles.
