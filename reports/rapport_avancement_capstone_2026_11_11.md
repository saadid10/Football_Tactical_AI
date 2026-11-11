# Rapport d’avancement — Football Tactical AI

**Projet Capstone — Système d’aide à la décision tactique au football**  
**Date : 11 novembre 2026**  
**Équipe indiquée dans le dépôt :** Saad-Eddine ID HAISSOUN, Ziad ZARHOUN et Mahdi ELMESKINI.

## 1. Présentation et problématique

Football Tactical AI vise à transformer des données de football en indicateurs et en visualisations utiles à l’analyse des matchs. Le projet associe ingénierie des données, apprentissage automatique et dashboard interactif.

La problématique est la suivante : **comment exploiter des données hétérogènes de matchs pour quantifier la qualité des occasions, visualiser l’organisation collective et, à terme, faciliter le profilage des joueurs ?**

Le système est destiné à assister un analyste ou un entraîneur. La version actuelle permet surtout l’exploration des données et l’analyse descriptive, avec un premier modèle prédictif de la réussite des tirs. Les recommandations tactiques automatisées restent une perspective.

## 2. Objectifs et périmètre

Les objectifs annoncés dans le README sont :

1. Centraliser et standardiser les données de plusieurs fournisseurs.
2. Estimer les Expected Goals, ou xG : la probabilité qu’un tir aboutisse à un but.
3. Développer les Expected Threat, ou xT : une mesure de la valeur offensive des zones et des déplacements du ballon.
4. Visualiser les tirs, les échanges entre joueurs et les positions sur le terrain.
5. Construire ensuite des profils de joueurs et expliquer les prédictions.

Le présent état d’avancement repose sur les fichiers du dépôt et sur des vérifications exécutées localement. Le cahier des charges original n’a pas été trouvé parmi les fichiers examinés ; sa conformité détaillée ne peut donc pas être attestée.

## 3. Données effectivement disponibles

| Source | Contenu constaté | Utilisation actuelle |
|---|---|---|
| StatsBomb | 5 matchs, 20 459 événements | Catalogue, passes, tirs et données d’entraînement xG |
| Tirs StatsBomb hors séances de tirs au but | 103 tirs, dont 17 buts | Modélisation binaire but / non-but |
| Wyscout | 3 603 joueurs et 142 équipes | Consultation des fiches et filtrage des joueurs |
| Metrica | Fichiers de tracking des matchs 1 et 2 en CSV ; match 3 dans un autre format | Lecture d’une frame du match 1 dans le dashboard |
| StatsBomb 360 | Aucun fichier JSON trouvé dans le dossier local attendu | Non exploité dans la version actuelle |

Le taux de conversion des tirs du corpus est d’environ **16,5 %**. Il décrit ce petit échantillon et ne doit pas être présenté comme une moyenne générale du football.

Les cinq matchs réellement chargés sont :

| Identifiant | Rencontre | Date |
|---|---|---|
| 3857276 | Canada – Maroc | 1 décembre 2022 |
| 3869151 | Argentine – Australie | 3 décembre 2022 |
| 3869321 | Pays-Bas – Argentine | 9 décembre 2022 |
| 3869519 | Argentine – Croatie | 13 décembre 2022 |
| 3869685 | Argentine – France | 18 décembre 2022 |

Ces correspondances proviennent du catalogue local. Plusieurs commentaires du script de téléchargement et du rapport précédent associent des identifiants à des rencontres différentes ; ils doivent être corrigés avant une présentation officielle.

## 4. Architecture et réalisations techniques

Le traitement suit le parcours suivant : **données JSON/CSV → chargement dans Pandas → extraction des coordonnées et des caractéristiques → modèle xG → visualisations Streamlit**.

### 4.1. Ingénierie des données

`src/data_loader.py` construit un catalogue des matchs dont les événements sont disponibles, aplatit les JSON StatsBomb et extrait les positions de départ, les fins de passes et les fins de tirs. Un export CSV d’exemple est prévu lors de l’exécution directe du module.

`src/wyscout_loader.py` charge les joueurs et les équipes. Une fonction de conversion des coordonnées Wyscout est également présente. En revanche, le chargement et l’exploitation complète des événements Wyscout ne sont pas implémentés dans ce module.

`src/tracking_loader.py` lit les positions des deux équipes et du ballon pour une frame Metrica. Le contrôle local de la frame 50 du match 1 a retourné **11 joueurs à domicile, 11 joueurs à l’extérieur et une position du ballon**.

### 4.2. Standardisation spatiale

Le référentiel choisi est celui de StatsBomb : **120 × 80 unités**. Les coordonnées Wyscout sont converties par `x × 1,2` et `y × 0,8` ; celles de Metrica par `x × 120` et `y × 80`.

Ces transformations harmonisent l’échelle des coordonnées. Elles ne constituent pas, à elles seules, une validation complète des conventions d’axes, du sens d’attaque ou de l’alignement temporel entre fournisseurs. Le référentiel en unités normalisées ne doit pas non plus être assimilé directement à des mètres.

### 4.3. Construction des variables xG

`src/features.py` sélectionne les tirs et exclut la période 5, correspondant aux séances de tirs au but. Il calcule :

- la distance au centre du but adverse situé en `(120, 40)` ;
- l’angle d’ouverture entre les deux poteaux ;
- un indicateur de tir de la tête ;
- un indicateur de penalty ;
- la cible `is_goal`, égale à 1 pour un but et à 0 sinon.

Le contexte de jeu est également extrait, mais il n’entre pas dans les quatre variables utilisées par le modèle actuel.

### 4.4. Modèle prédictif initial

`src/models_xg.py` implémente une **régression logistique avec pondération équilibrée des classes**. Ce choix fournit une première référence simple à entraîner et à interpréter avant d’étudier des modèles plus complexes.

Le modèle sauvegardé existe dans `models/xg_baseline.joblib` et peut produire une probabilité pour chaque tir. Un xG de 0,20 représente une probabilité estimée de 20 % selon le modèle ; ce n’est pas une garantie de but.

### 4.5. Dashboard

`app.py` contient cinq onglets :

1. Catalogue et présentation de la standardisation.
2. Carte des tirs, buts réels, xG cumulés et tableau des caractéristiques.
3. Réseau de passes par volume d’échanges et visualisation des positions Metrica.
4. Recherche Wyscout par poste, pays et nom.
5. Synthèse d’avancement.

Le réseau de passes est actuellement pondéré par le **nombre de passes**, pas par l’xT. Le visualiseur de tracking utilise le match 1 et un sélecteur limité aux premières frames proposées dans l’interface. Le scouting actuel correspond à une consultation de fiches ; le clustering tactique n’est pas encore réalisé.

## 5. Résultats mesurés et interprétation

La réévaluation locale du modèle sauvegardé sur les 103 tirs disponibles donne :

| Indicateur | Valeur | Interprétation |
|---|---:|---|
| ROC-AUC | 0,8174 | Capacité à classer les tirs marqués devant les tirs non marqués dans cet échantillon |
| Brier Score | 0,1585 | Erreur quadratique des probabilités ; une valeur plus faible est préférable |
| Log-Loss | 0,5029 | Erreur probabiliste pénalisant les prédictions très confiantes et erronées |

**Ces résultats sont des mesures sur les données d’entraînement.** Le notebook entraîne et évalue le modèle sur les mêmes `X` et `y`. Il n’y a actuellement ni séparation entraînement/test effective ni validation croisée groupée par match dans ce parcours. Les valeurs ne démontrent donc pas la performance sur de nouveaux matchs.

Le score de Brier **0,089** annoncé dans l’ancien rapport n’a pas été reproduit. La valeur obtenue avec le modèle sauvegardé est **0,1585**. À titre de repère descriptif, une probabilité constante égale au taux de buts du corpus donne un Brier d’environ **0,1378** sur ce même corpus. Le modèle actuel ne fait donc pas mieux que ce repère pour cette mesure, malgré son AUC supérieure à 0,5.

La calibration des probabilités reste à étudier, notamment parce que la pondération des classes modifie l’objectif d’apprentissage. Il faut distinguer la capacité à ordonner les occasions de la qualité des probabilités produites.

## 6. État d’avancement par composant

| Composant | État constaté | Travail restant |
|---|---|---|
| Chargement StatsBomb | Implémenté et exécuté sur 5 matchs | Étendre le corpus et contrôler sa qualité |
| Chargement joueurs/équipes Wyscout | Implémenté et exécuté | Exploiter les événements pour des statistiques de performance |
| Standardisation | Conversions codées | Vérifier les conventions spatiales et les cas limites |
| Variables géométriques | Implémentées et exécutées | Enrichir le contexte et documenter les limites |
| Baseline xG | Modèle sauvegardé et prédictions vérifiées | Évaluation indépendante et calibration |
| Dashboard | Cinq onglets implémentés | Vérification visuelle et parcours complet de démonstration |
| Tracking | Lecture d’une frame du match 1 vérifiée | Étendre la navigation et adapter le format du match 3 |
| Notebook | Présent, sans compteurs d’exécution enregistrés | Exécuter et conserver les résultats reproductibles |
| Expected Threat | Non trouvé dans le code examiné | Implémenter et évaluer le modèle xT |
| Pitch Control / Voronoï | Non trouvé dans le code examiné | Développer l’analyse spatiale avancée |
| Clustering, similarité et SHAP | Non trouvés dans le code examiné | Construire les profils et les explications |

Le projet se situe au stade d’un **premier prototype analytique avec baseline ML**. Un pourcentage global précis serait arbitraire sans pondération des tâches et sans validation des critères du cahier des charges.

## 7. Limites et points à corriger

- **Corpus réduit :** 5 matchs et 17 buts ne permettent pas une conclusion robuste sur la généralisation du modèle.
- **Validation :** l’évaluation sur les données d’entraînement doit être remplacée par un protocole indépendant, en séparant les matchs entre apprentissage et évaluation.
- **Traçabilité :** les métriques affichées dans le dashboard sont en partie écrites en dur et ne sont pas reliées à un fichier de résultats versionné.
- **Cohérence documentaire :** corriger les noms des matchs, le Brier Score et les affirmations sur la disponibilité des données 360.
- **Origine du xG :** en l’absence du modèle local, l’interface utilise le xG StatsBomb, ou une constante si cette colonne est absente. Cette source doit être indiquée explicitement à l’utilisateur.
- **Couverture fonctionnelle :** le xT, le Pitch Control, le clustering et SHAP restent à développer.

Les vérifications de cette revue portent sur les loaders, les caractéristiques, le modèle sauvegardé et une frame de tracking. Le dashboard n’a pas fait l’objet d’une validation visuelle complète pendant cette revue.

## 8. Plan de travail proposé

Les étapes suivantes constituent une proposition de planning, à adapter au calendrier réel du Capstone.

| Priorité | Actions | Livrable attendu |
|---|---|---|
| 1 — Fiabiliser | Corriger les incohérences, augmenter le nombre de matchs, conserver `match_id` dans le jeu ML | Corpus documenté et synthèse des contrôles qualité |
| 2 — Valider le xG | Séparer les matchs, comparer à un modèle constant, mesurer AUC/Brier/Log-Loss et examiner la calibration | Rapport d’évaluation reproductible hors entraînement |
| 3 — Comparer | Étudier des variables contextuelles et comparer la baseline à des modèles plus riches | Tableau comparatif sur le même protocole |
| 4 — Étendre l’analyse | Implémenter le xT sur une grille 12 × 8 et l’intégrer aux passes | Carte xT et valorisation des actions |
| 5 — Profiler et expliquer | Construire les statistiques par joueur, le clustering, la similarité et SHAP | Profils interprétables et exemples d’explication |
| 6 — Finaliser | Vérifier le dashboard, documenter l’installation et préparer la démonstration | Prototype démontrable et rapport final cohérent |

## 9. Répartition des rôles annoncée

Selon le README, Saad-Eddine ID HAISSOUN prend en charge l’ingénierie des données et l’architecture ; Ziad ZARHOUN, la modélisation prédictive et les métriques ; Mahdi ELMESKINI, le dashboard et les visualisations. Cette répartition décrit l’organisation annoncée et ne constitue pas une vérification individuelle des contributions.

## 10. Texte court pour la présentation orale

« Notre projet Capstone, Football Tactical AI, est un système d’aide à la décision pour l’analyse du football. Nous cherchons à transformer des données de matchs en indicateurs compréhensibles pour un analyste ou un entraîneur.

À ce stade, nous avons développé le chargement de données StatsBomb, Wyscout et Metrica, ainsi que des conversions vers un référentiel de terrain commun. Notre corpus StatsBomb contient actuellement cinq matchs, plus de vingt mille événements et cent trois tirs hors séances de tirs au but.

Nous avons construit un premier modèle xG par régression logistique. Il utilise la distance au but, l’angle de tir et deux variables contextuelles : la tête et le penalty. Son AUC est d’environ 0,817 sur les données d’entraînement. Ce résultat est préliminaire : notre prochaine priorité est l’évaluation sur des matchs indépendants et l’étude de la calibration.

Nous avons également développé un dashboard permettant de consulter les matchs, les cartes de tirs, les réseaux de passes, les positions des joueurs et les fiches Wyscout. Les prochaines étapes concernent la fiabilisation du xG, le développement du xT et l’intégration du profilage et de l’explicabilité. »

## 11. Questions à préparer pour l’encadrant

**Pourquoi une régression logistique ?** Pour disposer d’une référence simple et interprétable avant de mesurer l’apport de modèles plus complexes.

**Quelle différence entre xG et xT ?** Le xG estime la probabilité de but d’un tir. Le xT cherche à valoriser une position du ballon et la progression offensive, y compris sans tir immédiat.

**Le modèle est-il déjà validé ?** Il est implémenté et ses prédictions sont vérifiées, mais sa généralisation n’est pas encore établie. Les métriques actuelles sont calculées sur l’entraînement.

**Quel est l’apport du projet ?** L’intégration de données hétérogènes, la construction d’indicateurs et leur restitution dans une interface d’analyse. Le projet applique des méthodes connues ; il ne revendique pas encore une nouvelle méthode scientifique.

**Que montrerez-vous pendant la démonstration ?** Un match et son catalogue, sa carte des tirs et ses xG, le réseau de passes d’une équipe, une frame Metrica et les filtres de joueurs Wyscout. Il faut préciser que les données Metrica proviennent d’un autre jeu de matchs.
