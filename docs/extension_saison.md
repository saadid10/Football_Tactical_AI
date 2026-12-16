# Saison complète et test réservé

Cette extension conserve la démonstration du Mondial 2022 et ajoute un corpus
séparé : Premier League 2015/16, compétition StatsBomb 2, saison 27.

## Reproduire

À la racine du projet, avec Git et les dépendances déjà installés :

```powershell
.\venv\Scripts\python.exe -m scripts.import_statsbomb_season
.\venv\Scripts\python.exe -m scripts.evaluate_season
.\venv\Scripts\python.exe -m scripts.check_season
.\venv\Scripts\python.exe scripts/check_season_dashboard.py
```

L'import utilise le dépôt officiel Hudl / StatsBomb, fixe un commit et reprend
les fichiers déjà téléchargés. Il vérifie les JSON, les identifiants d'événements,
les équipes et les périodes ; il inventorie les tirs, les coordonnées invalides
et la réconciliation des buts avec le score. Les empreintes SHA-256 sont conservées.
Les fichiers bruts sont dans `data/corpora/epl_2015_16`, exclus de Git.

## Partition avant apprentissage

Le catalogue est trié par date, heure de début et identifiant de match. Sans
regarder les résultats des tirs, il fixe 304 matchs de développement et les
76 derniers matchs comme test final. Le développement se répartit en :

- 243 matchs pour ajuster le modèle et effectuer une validation croisée par matchs ;
- 61 matchs distincts pour ajuster une calibration sigmoid ;
- les 76 matchs du test ne participent ni à l'apprentissage, ni à la calibration,
  ni au choix de modèle.

Le modèle principal est fixé à l'avance : StandardScaler et régression logistique
sans pondération, puis calibration sigmoid. Le scaler est ajusté uniquement sur
les tirs d'entraînement. FrozenEstimator empêche le réentraînement du modèle de
base sur les matchs de calibration. Les résultats bruts et calibrés sont tous
publiés ; aucune variante n'est choisie à partir des résultats du test.

Les 5 plis GroupKFold portent uniquement sur les 243 matchs d'entraînement et
servent de diagnostic. Ils ne sont pas confondus avec les métriques finales sur
76 matchs. Le modèle sauvegardé conserve cette séparation et n'est pas réajusté
sur les matchs de test après l'évaluation.

Le xT est descriptif et ajusté uniquement sur les 243 matchs d'entraînement.
Son utilisation sur les autres matchs n'est pas présentée comme une validation
prédictive du xT.

## Sorties et interface

Dans `reports/epl_2015_16` :

- `source.json`, `corpus_manifest.json` et `split.json` : provenance, inventaire et partitions ;
- `experiment.json` : protocole et modèle principal fixés avant le calcul final ;
- `shots_features.csv` : variables et partition de chaque tir utilisable ;
- `train_cv_predictions.csv` : prédictions croisées du sous-ensemble d'entraînement ;
- `test_predictions.csv` et `xg_evaluation.json` : prédictions et métriques finales ;
- `xt_model.json` : grille xT apprise sur l'entraînement ;
- `verification.json` : reproduction indépendante des prédictions et métriques.

Une nouvelle exécution d'un calcul terminé réutilise les sorties vérifiées.
Elle refuse d'écraser implicitement une expérience dont le modèle, la partition
ou les sorties auraient changé.

Dans la barre latérale du dashboard, choisir **Saison complète - Premier League
2015/16**. Le rapport distingue le test réservé de la validation croisée du petit
corpus historique. Les profils Wyscout et les frames Metrica gardent leurs sources
et leurs périodes propres.

Les scores de match comprennent les buts contre son camp. Le modèle xG utilise
uniquement les buts issus de tirs, hors séances de tirs au but. Les noms courts
du réseau sont accompagnés d'un tableau des noms complets.

## Portée et travail restant

Le test est chronologique et interne à une seule saison historique. Il ne prouve
pas une validité pour tous les championnats ni pour le football actuel. Les
intervalles à 95 % rééchantillonnent des matchs entiers et ne couvrent pas tous les
changements de contexte.

La référence xG fournie par StatsBomb porte sur les mêmes tirs, mais son corpus
d'entraînement est inconnu. Elle ne remplace pas un benchmark externe indépendant (Understat reste facultatif et non réalisé).
Le corpus local **Premier League 2015/16 (380 matchs) reste sans captures StatsBomb 360**. Les ajouts ultérieurs du **26 novembre** couvrent séparément le **Mondial 2022 complet (64 matchs avec StatsBomb 360)**, l'explicabilité **SHAP** (xG et Scouting) et le **test de transfert inter-compétitions** (`reports/cross_competition/xg_transfer_evaluation.md`). La vitesse / densité adverse sur tracking, le troisième format Metrica et la validation des recommandations par un analyste restent à réaliser.

Sources : [dépôt officiel](https://github.com/hudl/open-data),
[publication du fournisseur sur la saison](https://blogarchive.statsbomb.com/news/the-2015-16-big-5-leagues-free-data-release-premier-league/),
[calibration scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html).
