# Sources et couverture des données — Football Tactical AI

## État vérifié de la plateforme

Les données StatsBomb locales sont réparties en **trois corpus distincts** (sans mélange entre eux ni avec Wyscout/Metrica) :

1. **Mondial 2022 complet (`data/corpora/wc_2022`) — avec StatsBomb 360 :**
   **64 matchs** (tournoi complet, pas une saison de championnat), **234 637 événements**, **203 882 frames 360**, **1 453 tirs dans le jeu** dont **1 412 avec capture 360** et 41 sans capture 360 (traités par imputation médiane sur `train`). Partitions chronologiques : **40 entraînement / 11 calibration / 13 test réservé**. Rapport : `reports/wc_2022/rapport_wc2022_360.md`.
2. **Premier League 2015/16 (`data/corpora/epl_2015_16`) — saison complète, SANS StatsBomb 360 :**
   **380 matchs**, **1 313 773 événements**, **9 908 tirs bruts** (**9 907 utilisables** dans `[0-120] × [0-80]`, 1 tir exclu documenté dans `reports/epl_2015_16/data_quality.json`), **987 buts sur tir utilisables** et 38 buts contre son camp. Partitions chronologiques : **243 entraînement / 61 calibration / 76 test réservé** (2 053 tirs, 224 buts). Ce corpus local ne contient aucune capture StatsBomb 360. Résultats : `reports/epl_2015_16/` et [`extension_saison.md`](extension_saison.md).
3. **Démonstration - Mondial 2022 (`open-data/`) — sans StatsBomb 360 :**
   **10 matchs**, **38 998 événements**, **221 tirs hors tirs au but** (27 buts), conservés pour la démonstration rapide.

En complément :
- **SHAP** : explications additives locales et globales implémentées sur le xG (fonds `train` vérifiés par SHA-256 pour WC 2022 et EPL) et sur les groupes de style / similarité cosinus Wyscout (`src/explainability.py`).
- **Test de transfert inter-compétitions** : contrôle exploratoire sans réentraînement ni recalibration entre EPL 2015/16 et Mondial 2022 (`reports/cross_competition/xg_transfer_evaluation.md`).
- **Understat** : benchmark externe facultatif, non intégré (page en maintenance lors du contrôle du 26 novembre) ; aucune fonctionnalité du dashboard n'en dépend.

---

## Archive : mise à jour locale du 25 novembre 2026 *(avant Mondial 360, SHAP et test de transfert)*

La saison complète **Premier League 2015/16** a été importée séparément :
**380 matchs, 1 313 773 événements, 9 908 tirs bruts**. Les 380 fichiers
d'événements sont vérifiés par SHA-256. Le commit du dépôt officiel est
`4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`.

Un tir de type Goal avec une position `[120.2, 1.0]` hors du référentiel est
conservé dans les données brutes et exclu du modèle : **9 907 tirs, 987 buts
issus de tirs utilisables**. Les données brutes contiennent 988 buts sur tir
et 38 buts contre son camp ; leurs totaux correspondent aux scores du catalogue.

Les **243 / 61 / 76 matchs** d'entraînement / calibration / test sont disjoints
et fixés par ordre chronologique. Le test porte sur **2 053 tirs et 224 buts**.
Résultats et audit : `reports/epl_2015_16/`. Reproduction :
[`extension_saison.md`](extension_saison.md).

> *Note historique :* au 25 novembre, les sections ci-dessous conservaient encore l'état du 23 novembre où 360, SHAP et le test de transfert restaient à réaliser.

## État archivé au 23 novembre 2026 *(historique)*

La couverture dépend du module. Le nombre de matchs du modèle xG ne décrit pas
le volume total de toutes les sources du projet.

| Source | Données locales et traitement actuel | Utilisation |
|---|---|---|
| StatsBomb, Coupe du monde 2022 | 10 fichiers d'événements ; 38 998 événements ; 221 tirs hors séances de tirs au but dans le rapport d'évaluation | xG, xT et réseaux de passes |
| Wyscout, cinq championnats 2017/18 | 1 826 matchs dans les catalogues ; 3 071 395 événements parcourus ; 2 568 joueurs distincts et 2 618 profils joueur/championnat | Statistiques de saison, clustering exploratoire, similarité cosinus |
| Metrica | Deux matchs CSV pris en charge ; troisième match dans un autre format nécessitant un adaptateur | Visualisation de frames et Voronoï statique |
| StatsBomb 360 | Aucun fichier local dans le dossier attendu | Intégration à réaliser |
| Understat | Non intégré | Benchmark externe à définir et réaliser |

## Championnats Wyscout déjà disponibles

| Championnat, saison 2017/18 | Matchs du catalogue local | Événements parcourus par le pipeline |
|---|---:|---:|
| Premier League | 380 | 643 150 |
| Ligue 1 | 380 | 632 807 |
| Bundesliga | 306 | 519 407 |
| Serie A | 380 | 647 372 |
| La Liga | 380 | 628 659 |
| Total | 1 826 | 3 071 395 |

Le nombre de matchs ci-dessus est recompté dans les catalogues
`wyscout_data/matches/matches_<pays>.json`. Le nombre d'événements et le traitement
de chaque championnat sont consignés dans `reports/scouting_model.json`.
Les empreintes SHA-256 des trois sources du profilage et de ses trois sorties
ont été recalculées : elles correspondent aux métadonnées de cet export.
La couverture de chaque identifiant de match dans les événements n'a pas été
recomptée individuellement lors de cette vérification.

Les événements Wyscout alimentent les profils de saison ; ils ne sont pas
actuellement injectés dans l'entraînement du modèle xG StatsBomb. Mélanger les
fournisseurs nécessite de vérifier les définitions des actions, les unités,
les coordonnées et les identifiants. Les 1 826 matchs Wyscout ne satisfont pas
à eux seuls l'objectif de 300+ matchs StatsBomb prévu au cahier.

## Origine et diffusion des données

La fiabilité s'évalue à partir de la provenance, de la documentation, des droits
d'utilisation et des contrôles des données. Une publication sur GitHub ne rend
pas une donnée non officielle. Il faut distinguer le dépôt d'origine d'une copie
republiée par un tiers.

- [StatsBomb Open Data](https://github.com/hudl/open-data) : dépôt du fournisseur,
  auparavant accessible sous l'organisation StatsBomb. Les JSON sont décrits
  comme des exports de l'API StatsBomb. Le README précise les obligations
  d'attribution et la disponibilité de 360 pour certains matchs uniquement.
- [Metrica Sports Sample Data](https://github.com/metrica-sports/sample-data) :
  dépôt du fournisseur, données de démonstration anonymisées. Les matchs sont
  indépendants de ceux du corpus StatsBomb.
- [Wyscout : article de données](https://pmc.ncbi.nlm.nih.gov/articles/PMC6817871/)
  et [collection Figshare des auteurs](https://figshare.com/collections/Soccer_match_event_dataset/4415000) :
  description de la collecte par Wyscout, des compétitions et des fichiers.
  Les cinq saisons nationales sont celles de 2017/18 ; la collection contient
  également la Coupe du monde 2018 et l'Euro 2016, non inclus dans le pipeline
  actuel des profils des cinq championnats.

## Extension StatsBomb : catalogues effectivement vérifiés

Les catalogues ci-dessous ont été lus et leurs entrées comptées le 23 novembre.
Le contrôle porte sur les catalogues, pas sur le téléchargement ou la qualité
des événements de chaque match.

| Compétition | Saison | Matchs listés | Catalogue du fournisseur |
|---|---|---:|---|
| Premier League | 2015/16 | 380 | [2/27.json](https://raw.githubusercontent.com/statsbomb/open-data/master/data/matches/2/27.json) |
| La Liga | 2015/16 | 380 | [11/27.json](https://raw.githubusercontent.com/statsbomb/open-data/master/data/matches/11/27.json) |
| Bundesliga | 2023/24 | 34 | [9/281.json](https://raw.githubusercontent.com/statsbomb/open-data/master/data/matches/9/281.json) |

La présence d'une compétition/saison dans `competitions.json` ne suffit pas à
affirmer qu'une saison complète est disponible. De même, un catalogue de
380 matchs ne prouve pas encore que les 380 fichiers d'événements nécessaires
ont été récupérés et validés par notre pipeline.

## Travaux restants (au 26 novembre 2026)

1. Conserver la distinction factuelle entre les corpus : **Mondial 2022 complet (64 matchs, avec 360)** vs **Premier League 2015/16 (380 matchs, sans 360)** vs **Démo (10 matchs, sans 360)**.
2. Réaliser le benchmark externe **Understat** lorsqu'il redevient accessible, à titre de comparaison indépendante facultative.
3. Faire valider les groupes de style, similarités cosinus et métriques **xT** par un analyste football.
4. Compléter, si souhaité dans le cadre du cahier des charges, la vitesse de progression / densité adverse sur tracking et l'adaptateur pour le troisième format Metrica.
