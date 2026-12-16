# Rapport Technique — Intégration du Mondial 2022 complet et de StatsBomb 360

**Projet :** Football Tactical AI (Capstone 5ème Année · IADATA)  
**Périmètre couvert :** De l'importation brute des 64 matchs du Mondial 2022 (données événementielles + captures spatiales 360) jusqu'à l'entraînement, l'évaluation sans fuite, l'intégration au Dashboard et les tests automatisés.

---

## 1. Importation et vérification du corpus brut (`Mondial 2022 + 360`)

- **Script d'importation :** `scripts/import_statsbomb_wc2022.py`
- **Répertoire isolé :** `data/corpora/wc_2022/` (la démonstration initiale à 10 matchs dans `open-data/` et le corpus Premier League 2015/16 à 380 matchs dans `data/corpora/epl_2015_16/` n'ont pas été modifiés).
- **Source officielle épinglée (`reports/wc_2022/source.json`) :**
  - Dépôt : `https://github.com/hudl/open-data`
  - Commit : `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`
  - Compétition / Saison : FIFA World Cup 2022 (`competition_id = 43`, `season_id = 106`)
- **Inventaire vérifié (`reports/wc_2022/corpus_manifest.json`) :**
  - **64 / 64** matchs importés (`0` erreur)
  - **64 / 64** fichiers `three-sixty/*.json` présents et vérifiés par empreinte SHA-256
  - **234 637** événements (`events`)
  - **203 882** captures spatiales (`frames_360`)
  - **1 453** tirs en match (les **41** tirs de séances de tirs au but en `period == 5` sont exclus)
  - **169** buts sur tir (`outcome == "Goal"`)
  - **0** tir hors limites `[0, 120] × [0, 80]` (`shots_dropped = 0`)
  - **1 412 / 1 453** tirs (97,2 %) possèdent une capture `three-sixty` correspondante (`event_uuid == id`) ; les **41** tirs restants sans capture 360 (5 buts) sont conservés et traités sans fuite par imputation médiane dans le pipeline.

---

## 2. Ingénierie des variables spatiales StatsBomb 360

- **Module implémenté :** `src/features_360.py`
- En complément des **4 variables géométriques de base** (`distance_to_goal`, `shot_angle_deg`, `is_header`, `is_penalty`), **5 variables contextuelles StatsBomb 360** sont extraites pour chaque tir depuis `freeze_frame` :

| Variable | Définition géométrique / tactique | Poids standardisé (appris sur les 40 matchs train) |
|---|---|---:|
| `distance_to_goal` *(base)* | Distance euclidienne au centre du but `(120, 40)` | `-0.7984` |
| `shot_angle_deg` *(base)* | Angle d'ouverture entre les poteaux `(120, 36)` et `(120, 44)` (Al-Kashi) | `+0.6458` |
| `is_header` *(base)* | Indicateur de tir de la tête | `-0.4723` |
| `is_penalty` *(base)* | Indicateur de penalty | `+0.1552` |
| `defenders_in_cone` *(360)* | Nombre de défenseurs de champ de la `freeze_frame` 360 (hors gardien) situés dans le triangle `[tireur, poteau gauche, poteau droit]` | **`-0.3409`** |
| `nearest_defender_dist` *(360)* | Distance au plus proche défenseur de champ de la `freeze_frame` 360 (hors gardien) — pression défensive | **`+0.3924`** |
| `opponents_within_3m` *(360)* | Nombre de défenseurs de champ de la `freeze_frame` 360 (hors gardien) dans un rayon ≤ 3 unités du tireur | `-0.0419` |
| `gk_in_cone` *(360)* | Présence du gardien adverse de la `freeze_frame` 360 dans le cône de tir | `+0.2397` |
| `gk_dist_to_goal` *(360)* | Distance du gardien adverse de la `freeze_frame` 360 au centre de la ligne de but `(120, 40)` | **`+0.3012`** |

> **Limite de couverture 360 :** StatsBomb 360 enregistre les joueurs visibles au moment de l'événement dans une liste `freeze_frame` (sans garantir la présence des 22 joueurs). Le calcul dans `src/features_360.py` utilise directement tous les joueurs présents dans `freeze_frame` sans filtrage géométrique par le polygone `visible_area` (ce dernier est uniquement tracé dans l'inspecteur visuel). Les variables ci-dessus portent donc sur les joueurs visibles fournis dans `freeze_frame`.

- **Gestion des valeurs manquantes :** les valeurs absentes (41 tirs sans capture 360 et captures sans gardien visible) restent `NaN` dans `shots_features_360.csv` puis sont imputées par la médiane (`SimpleImputer(strategy='median')`) **calculée uniquement sur la partition d'entraînement** dans le pipeline scikit-learn.

---

## 3. Protocole de séparation, entraînement et évaluation (sans fuite)

- **Script d'évaluation :** `scripts/evaluate_wc2022.py`
- **Protocole pré-déclaré (`reports/wc_2022/experiment.json` & `reports/wc_2022/split.json`) :**
  Tri chronologique `(match_date, kick_off, match_id)` par matchs entiers, sans aucune lecture des étiquettes :

| Partition | Matchs | Tirs | Tirs avec 360 | Buts | Rôle |
|---|---:|---:|---:|---:|---|
| **Entraînement (`train`)** | 40 | 871 | 852 | 97 | Imputation médiane, mise à l'échelle, régression logistique, CV 5-fold et xT |
| **Calibration (`calibration`)** | 11 | 271 | 261 | 31 | Calibration sigmoïde (`FrozenEstimator`) uniquement |
| **Test réservé (`test`)** | 13 | 311 | 299 | 41 | Évaluation finale uniquement (principalement phase éliminatoire) |

### Résultats de validation croisée interne (5-fold GroupKFold sur les 40 matchs d'entraînement)

| Modèle (OOF train) | ROC-AUC | Brier Score | Log Loss |
|---|---:|---:|---:|
| Sans 360 (`logistic`, 4 variables) | `0.7967` | `0.0827` | `0.2858` |
| Avec 360 (`logistic_360`, 9 variables) | **`0.8033`** | **`0.0811`** | **`0.2822`** |

### Résultats sur les 13 matchs du test chronologique réservé

| Variante | ROC-AUC | Brier Score | Log Loss |
|---|---:|---:|---:|
| `logistic` *(sans 360, brute)* | `0.8201` | `0.0856` | `0.2945` |
| `logistic_360` *(avec 360, brute)* | `0.8188` | **`0.0841`** | `0.2952` |
| `logistic_sigmoid` *(sans 360 + sigmoid)* | `0.8201` | `0.0933` | `0.3125` |
| `logistic_360_sigmoid` *(modèle principal pré-déclaré)* | `0.8188` | `0.0913` | `0.3080` |
| `constant_train_prevalence` *(référence naïve)* | `0.5000` | `0.1149` | `0.3919` |
| `statsbomb_reference` *(311 / 311 tirs)* | `0.8338` | `0.0777` | `0.2777` |

- **Incertitude sur le test (bootstrap 1 000 tirages par matchs entiers, IC 95 % pour `logistic_360_sigmoid`) :**
  - ROC-AUC : `[0.7446, 0.8905]`
  - Brier Score : `[0.0680, 0.1195]`
  - Log Loss : `[0.2446, 0.3851]`
- **Observation méthodologique honnête (résultats exploratoires et nuancés) :** sur les 40 matchs d'entraînement (CV 5-fold), l'ajout des 5 variables 360 améliore les 3 métriques. En revanche, sur les 13 matchs du test réservé (311 tirs, 41 buts), les écarts sont **faibles et contrastés** et **ne démontrent pas une amélioration uniforme du modèle 360** : l'AUC est légèrement inférieure à la baseline sans 360 (`0.8188` vs `0.8201`), le Brier Score est légèrement meilleur (`0.0841` vs `0.0856` brut ; `0.0913` vs `0.0933` calibré) et la Log Loss brute est légèrement moins bonne (`0.2952` vs `0.2945`, contre `0.3080` vs `0.3125` après calibration). De plus, la calibration sigmoïde ajustée sur seulement 11 matchs (31 buts) dégrade le Brier et la Log Loss par rapport au modèle brut sur ce petit échantillon de phase finale. Ces résultats 360 doivent donc être présentés comme **exploratoires / préliminaires**, toutes les variantes pré-déclarées étant rapportées sans sélection sur le test.
- **Expected Threat (`reports/wc_2022/xt_model.json`) :** grille 12 × 8 ajustée uniquement sur les 40 matchs d'entraînement (`74 840` actions, `871` tirs, `97` buts, `66 377` déplacements réussis), convergence en `118` itérations (résidu de Bellman `8.44e-10`).

---

## 4. Intégration au Dashboard et corrections associées

- **`app.py` :**
  - Ajout du troisième corpus sélectionnable : **`Mondial 2022 complet (+ StatsBomb 360)`** (tout en conservant `Démonstration - Mondial 2022` et `Saison complète - Premier League 2015/16`).
  - **Module 1 (EDA) :** affichage de la couverture 360 (64/64 matchs, 203 882 frames) et des partitions 40 / 11 / 13.
  - **Module 2 (xG & xT) :** calcul et affichage côte à côte de `xg_sans_360`, `custom_xg` (avec 360), `shot.statsbomb_xg` et des 5 variables 360 ; ajout d'un **Inspecteur visuel StatsBomb 360** permettant de choisir n'importe quel tir du match et d'afficher la `visible_area`, le cône de tir, les coéquipiers, les défenseurs dans le cône / hors cône, le gardien et l'écart `Δ xG 360`.
  - **Module 5 (Rapport d'avancement) :** tableau comparatif Sans 360 vs Avec 360 (CV et Test), poids standardisés appris, intervalles bootstrap, référence StatsBomb et courbe `reports/wc_2022/xg_calibration.png`.
  - **Corrections issues de l'audit :** gestion de `NaN` sur `Total xG estimé` (`N/D` au lieu de `nan`), gestion de `None`/`NaN` dans `src/player_labels.py`, et vérification des empreintes `three_sixty_files_sha256` dans `src/artifacts.py` et `src/season_evaluation.py` (généralisation de `fit_models` et ajout de `new_baseline_360`).

---

## 5. Tests et vérifications exécutés

Tous les contrôles ci-dessous ont été exécutés avec `venv\Scripts\python.exe` après la dernière modification de code :

| Contrôle | Résultat | Périmètre et limites |
|---|---|---|
| `pytest tests -v` (et `pytest -v` via `pytest.ini`) | **30 passed / 0 failed** | Tests unitaires existants (25) + 5 nouveaux tests 360 (`tests/test_wc2022_360.py`). `pytest.ini` restreint la collecte à `tests/` pour ignorer `tmp/`. |
| `python -m scripts.check_wc2022_dashboard` | **Passed** | Contrôle **fonctionnel automatisé (`AppTest`)** sans erreur d'exécution ni de métrique sur 64 matchs, CSC + tir sans 360 (`3857276`), inspecteur 360, bascule entre les 3 corpus et repli sur rapport périmé ; **ne constitue pas un contrôle visuel dans un navigateur**. |
| `python -m scripts.check_season_dashboard` | **Passed** | Contrôle fonctionnel `AppTest` de non-régression UI Premier League 2015/16 (380 matchs) et Démo (10 matchs). |
| `python -m scripts.check_season` | **Passed** | Intégrité complète du corpus Premier League 2015/16 (380 matchs). |

**État Git :** ces ajouts et corrections sont actuellement **locaux uniquement** (non encore committés ni poussés vers un dépôt distant GitHub).

**Fichiers créés / mis à jour :**
- Nouveaux modules et scripts : `src/features_360.py`, `scripts/import_statsbomb_wc2022.py`, `scripts/evaluate_wc2022.py`, `scripts/check_wc2022_dashboard.py`, `tests/test_wc2022_360.py`
- Modules mis à jour : `src/season_evaluation.py`, `src/artifacts.py`, `src/player_labels.py`, `app.py`
- Artefacts générés (modèles et données ignorés par `.gitignore`) : `data/corpora/wc_2022/`, `models/wc_2022_xg_360_sigmoid.joblib`, `models/wc_2022_xg_baseline_sigmoid.joblib`, `reports/wc_2022/*`
