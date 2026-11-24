# Sources et couverture du prototype

Vérification locale et des catalogues publics : 23 novembre 2026.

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

## Prochaine étape recommandée

1. Retenir une saison cohérente de Premier League ou de La Liga parmi les
   catalogues de 380 matchs ; vérifier et importer tous les événements attendus,
   conserver les identifiants et documenter les fichiers absents éventuels.
2. Définir un test final réservé par matchs avant les nouvelles comparaisons,
   puis entraîner et évaluer xG ; réajuster et examiner xT sur le corpus élargi.
3. Vérifier séparément la disponibilité de 360 pour les matchs concernés.
   Ne pas présumer sa présence pour une saison à partir de son seul catalogue.
4. Conserver le corpus Wyscout pour le profilage en documentant sa période et
   ses limites ; compléter les autres exigences du cahier, dont SHAP.

Le corpus de dix matchs reste utile pour une démonstration du fonctionnement.
Il est trop limité pour présenter les modèles comme validés sur un championnat
entier ou comme représentatifs de toutes les situations de jeu.
