# Étape 3 — Sécurité API, qualité du code et couverture

**Projet :** Football Tactical AI · **responsable MLOps :** Mehdi El Meskini
**Référence Git :** `18cd301d8d08ca6352064eaa87a604bba8a03561` · **environnement exécuté :** Windows, Python 3.11.9, CPU local.
**Verdict de l'étape : PASS. GO pour l'étape 4 SonarQube locale. NO-GO pour un déploiement public à ce stade.**

## 1. Préservation et périmètre

Au début de l'étape, `main` était synchronisée avec `origin/main` et les livrables non commis des étapes 1 et 2 étaient déjà présents (notamment `README.md`, `docs/mlops_step02.md`, `reports/mlops_step01_audit.md`, `reports/mlops_step02_mlflow_report.md`, `requirements-mlops-lock.txt`, `scripts/mlops_xg_wc2022.py` et ses tests). Aucun commit, push, entraînement, remplacement du modèle par défaut, téléchargement de corpus, installation GPU, lancement de SonarQube ou déploiement n'a été réalisé.

Les tests utilisent `tests/conftest.py` et des chemins SQLite temporaires. Les sondes HTTP utilisent `tmp/step03/http_probe_<id>.db` ; le lancement de production de contrôle a utilisé `tmp/step03/production_probe.db`. Les données historiques sous `data/` n'ont pas été utilisées comme bases de test. Les rapports XML standards restent générés à la racine pour un futur job SonarQube et sont ignorés par Git ; le HTML, les journaux et les preuves HTTP sont sous `tmp/step03/`.

| Artefact préservé | SHA-256 initial et final |
| --- | --- |
| `models/epl_2015_16_xg_gbdt.joblib` | `51397ebb3dad71cd216add47d16db0a7dcccc72bfa5dff07273c5a6a49d99b3f` |
| `models/epl_2015_16_xg_sigmoid.joblib` | `0babdc14ab17181641cf06757d48278b86ac4fdcfa78c284b154ad7ee983b06f` |
| `models/scouting_style.joblib` | `0b1b9c156237ecaa13b4b48f88ccde8240c2e6a19d8332c9fb561ee9301dcd58` |
| `models/wc_2022_xg_360_gbdt.joblib` | `e6d096d37baf35a6b1e463229ba2c5b29de09e7625a8517cb7dfb2088c8558c5` |
| `models/wc_2022_xg_360_sigmoid.joblib` | `cea401f9bc8ab257e19e7f487d744e5fc350450cbad9b496e1ac057df463c5f1` |
| `models/wc_2022_xg_baseline_sigmoid.joblib` | `71ea6f34449da6ad7bef45aff930ec48d92bbde272e9f15cbe00005b04d5ea31` |
| `models/xg_baseline.joblib` | `6cfc15b11e8287f1a9b509fa08a0a38b03dcdbbd1d165b817c7bd2f0fdfd3b30` |
| Champion MLflow `tmp/step02/validated/71ce8d5d115149f3b0e79e29c708c94c/model.joblib` | `1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870` |
| Backend `tmp/step02/mlflow.db` | `ed8cac0d87a9b61771625816fe5e748048532aaea4be22efbf467467ee5e3214` |

La comparaison des neuf empreintes a donné **0 changement** après les tests et les sondes HTTP. Les CSV, splits et rapports historiques n'ont pas été réécrits. L'entrée Postman du manifeste a été corrigée après analyse de la collection ; aucune entrée modèle ou dataset n'a été modifiée.

## 2. Vulnérabilités et contrats corrigés

| Avant | Après / preuve |
| --- | --- |
| `/auth/register` acceptait `role=admin` sans authentification. | La route refuse explicitement toute demande `admin` (HTTP 403), puis force `analyst` côté serveur. Inscription publique désactivée par défaut ; si activée, mot de passe de 12 caractères minimum. Test automatisé et requête Uvicorn réelle : 403, puis connexion du compte attaquant : 401. |
| Secret JWT statique en repli, comptes de démonstration créés systématiquement. | Secret aléatoire éphémère en développement/test si aucun secret n'est fourni. En production, secret fourni par variable d'environnement, au moins 32 octets, diversité minimale, valeurs d'exemple rejetées. Les comptes démo ne sont créés que par configuration explicite avec base isolée ; production refuse l'option et refuse une base contenant leurs mots de passe connus. Sonde réelle : import production sans secret → code 1 ; configuration valide → code 0 et 0 utilisateur ; option démo → code 1. |
| Validation JWT limitée à la signature et à `exp`. | Contrôle de la structure, de `alg=HS256`, de `typ=JWT`, de `sub`, `iat`, `exp`, signature et expiration ; consultation du compte en base, contrôle `is_active` et du rôle courant. Tokens absents, altérés, expirés, comptes inactifs : 401. Un changement de rôle invalide aussi l'ancien token. Durée configurable de 1 à 1 440 minutes, 120 par défaut. |
| Watchlist et historique lisibles publiquement ; suppression d'une observation d'autrui possible. | JWT obligatoire. Les requêtes SQLite filtrent par propriétaire pour les analysts ; l'administrateur peut consulter l'ensemble. Une suppression croisée renvoie 404. Purge d'historique et liste des utilisateurs réservées à l'administrateur (403 pour analyst). |
| Prédictions xG/xT acceptées sans identité alors qu'elles sont journalisées. | JWT obligatoire sur les deux routes ; chaque journal d'inférence est rattaché au compte authentifié. Streamlit en mode client HTTP accepte un JWT dans un champ masqué ; la collection Postman envoie `Bearer {{jwt_token}}`. Le moteur Python local reste disponible. |
| CORS autorisait `*`. | Origines locales explicites par défaut ; liste configurable. La production impose une liste non vide d'origines HTTPS explicites. Aucun secret n'est exposé dans le nouvel `.env.example`. |
| `/matches` pouvait produire 500 sans corpus brut et `demo` était annoncé sans corpus. | `/matches` renvoie 503 contrôlé ; le scouting absent renvoie 503 ; le modèle `demo` n'est plus listé sans données brutes. Les routes PDF et détail de match gèrent les ressources absentes. |

SQLite utilise des paramètres `?` pour les entrées utilisateur, un sel aléatoire et PBKDF2-SHA256 pour les mots de passe. Les réponses de production ne rendent pas de trace Python détaillée ; les nouvelles erreurs de fichiers modèles utilisent des messages génériques. La base des comptes existants est migrée sans suppression par ajout de `is_active` avec valeur par défaut 1. Le premier administrateur d'une base neuve est créé avec `python -m scripts.bootstrap_admin` : chemin de base explicite, mot de passe saisi sans écho et refus d'un second bootstrap.

## 3. Champion MLflow : intégration facultative

`FOOTBALL_AI_CHAMPION_PACKAGE` et `FOOTBALL_AI_CHAMPION_SHA256` activent `model_key="mlflow_champion"`. Avant `joblib.load`, l'API compare le SHA externe aux octets du modèle, à `model.sha256`, aux métadonnées et au rapport ; elle vérifie le Quality Gate PASS, les trois métriques contre les seuils de l'étape 2, le run MLflow, le dataset, l'architecture `HistGradientBoostingClassifier`, le preprocessing NaN natif et l'ordre/types des neuf features S9. Un package absent, corrompu ou incompatible renvoie 503 et n'est pas annoncé comme disponible. Aucun entraînement n'a lieu au démarrage. Le modèle par défaut de `/predict/xg` reste `wc_2022_360`.

Sonde HTTP sur Uvicorn local : `model_key=mlflow_champion` → 200, probabilité HTTP **0,13824** ; le même joblib chargé directement en Python avec les neuf valeurs retournées → **0,13824176239280445**. Écart **0,00000176239280444**, conforme à l'arrondi de l'API à cinq décimales. Latence indicative de cette requête : **224,85 ms** sur cette exécution, incluant l'explication Shapley ; elle n'est pas un benchmark de charge. Une prédiction avec le modèle historique par défaut et une prédiction xT ont chacune renvoyé 200. Les tests négatifs couvrent SHA, architecture, ordre et types S9, preprocessing, métriques absentes/NaN/hors gate, rapport et estimateur incompatibles.

## 4. Qualité et tests

| Contrôle | Avant | Après exécuté |
| --- | --- | --- |
| Ruff `api src scripts tests app.py` | 100 erreurs | **0 erreur** |
| Black sur le même périmètre | 63 fichiers non conformes (audit initial) | **0 fichier non conforme** ; 76 fichiers vérifiés |
| Suite Pytest | 75 réussis, 11 ignorés | **95 réussis, 0 échec, 11 ignorés** sur 106 cas |
| `pip check` | compatible dans le venv étape 2 | **No broken requirements found** |

Ruff a supprimé les imports/variables inutilisés, espaces superflus et f-strings sans interpolation. Les imports différés des scripts de vérification UI conservent leur configuration de chemin et de backend Matplotlib ; six lambdas affectées sont devenues des fonctions locales équivalentes. Black a formaté le code Python demandé. Les changements fonctionnels dans les tests existants portent uniquement sur le nouveau JWT obligatoire, la disparition de `demo` sans corpus et le mot de passe d'inscription renforcé. Aucun test existant n'a été neutralisé. `pyproject.toml` cible maintenant Python 3.11 pour Ruff/Black ; `requirements-dev.txt` déclare `pytest-cov>=7.1.0,<8` et utilise le lock de l'étape 2 comme contrainte.

Versions réellement utilisées : pytest 9.2.0, pytest-cov 7.1.0, coverage 7.18.1, Ruff 0.17.8, Black 26.12.0, scikit-learn 1.9.1, MLflow 3.8.3, numpy 2.4.6. Les dépendances lourdes GPU/vidéo n'ont pas été installées.

Les **11 ignorés** restent visibles dans `tmp/step03/pytest_console.txt` et `pytest-report.xml` : 5 cas StatsBomb WC 2022 bruts, 4 cas Wyscout nécessitant les corpus bruts, et 2 cas OpenCV absents. Le détail individuel figure dans la sortie `pytest -rs` ; ils ne sont pas comptés comme réussis.

## 5. Couverture réelle

La mesure inclut les branches, sans exclure les modules facultatifs vidéo/scouting. Le pourcentage de ligne distingue la cible de couverture API du pourcentage combiné lignes + branches affiché par `pytest-cov`.

| Périmètre / module | Couverture de lignes | Couverture lignes + branches |
| --- | ---: | ---: |
| `api/` total | **663 / 720 = 92,08 %** | **89,37 %** |
| `api/auth.py` | — | 92 % |
| `api/config.py` | — | 93 % |
| `api/database.py` | — | 87 % |
| `api/main.py` | — | 81 % |
| `api/schemas.py` | — | 99 % |
| `src/champion_artifact.py` | — | 92 % |
| `src/` total | **1 992 / 4 484 = 44,42 %** | **41,09 %** |
| `api/` + `src/` | **2 655 / 5 204 = 51,02 %** | **47 %** |

La couverture globale de lignes dépasse l'ordre de grandeur initial de 48,4 %. La faiblesse persistante de `src/` provient surtout de `context360.py` (0 %), `pdf_export.py` (6 %), `skillcorner_loader.py` (8 %), `tactical_autopsy.py` (13 %) et `video_pipeline.py` (25 %), qui dépendent de corpus ou de flux vidéo optionnels. Ces modules restent dans la mesure ; aucune exclusion n'a été ajoutée pour gonfler le score. Les routes API des corpus absents ont été exercées avec des fixtures synthétiques explicitement identifiées, ainsi qu'avec des appels réels retournant 503.

Fichiers générés : `coverage.xml`, `pytest-report.xml`, `tmp/step03/htmlcov/index.html`, `tmp/step03/coverage.json`, `tmp/step03/pytest_coverage_console.txt`. Les fichiers XML sont prêts pour un futur scanner SonarQube, sans avoir lancé celui-ci.

## 6. Preuves HTTP réelles

Le script `python -m scripts.step03_http_probe` a lancé Uvicorn sur `127.0.0.1:53098` avec une base SQLite temporaire, puis l'a arrêté proprement (`uvicorn_stopped=true`). Les statuts et latences indicatives sont conservés sans JWT ni mot de passe dans `tmp/step03/http_evidence.json`.

| Requête | Résultat |
| --- | --- |
| `GET /`, `/health`, `/docs`, `/models` | 200 ; catalogue : six modèles, champion inclus, `demo` absent |
| `GET /matches` sans corpus brut | 503 |
| `GET /watchlist` et `/history` sans JWT | 401 |
| `POST /auth/login` analyst ; `GET /auth/me` | 200 ; 200 |
| `POST /auth/register` avec `role=admin` | **403** |
| `GET /auth/users` analyst ; `DELETE /history` analyst | 403 ; 403 |
| `POST /watchlist` analyst ; lecture par un autre analyst ; suppression croisée | 201 ; liste vide ; 404 |
| `GET /history` autre analyst après trois prédictions du premier | 200, `total_returned=0` |
| `POST /predict/xg` champion ; ancien modèle par défaut ; `POST /predict/xt` | 200 ; 200 ; 200 |
| Entrée xG hors terrain | 422 |

L'exécution HTTP a pris ses mesures sur une seule machine et un seul appel de chaque type. Elle prouve le contrat, pas la tenue sous charge.

## 7. Documentation, manifeste et fichiers modifiés

`README.md`, `docs/guide_api_postman.md`, `docs/mlops_step02.md` et `docs/api_security_step03.md` décrivent l'authentification, la base isolée, le bootstrap administrateur, l'activation du champion et les fonctionnalités optionnelles. `.env.example` ne contient aucun secret réel. La collection Postman a été lue avant modification ; les identifiants/mots de passe sont désormais des variables locales vides, et les requêtes protégées ajoutent le header Bearer. Son SHA-256 vérifié est `13d877b00e91b7dcd79e766c672dd9da52b466127c4f4f1226c68b71747f1bf4` (18 540 octets), seule entrée modifiée dans `reports/mlops_artifacts_manifest.json`.

Fichiers fonctionnels modifiés ou ajoutés à l'étape 3 : `.env.example`, `.gitignore`, `README.md`, `api/auth.py`, `api/config.py`, `api/database.py`, `api/main.py`, `api/schemas.py`, `app.py`, `docs/api_security_step03.md`, `docs/guide_api_postman.md`, `docs/mlops_step02.md`, `postman/Football_Tactical_AI.postman_collection.json`, `pyproject.toml`, `requirements-dev.txt`, `reports/mlops_artifacts_manifest.json`, `scripts/bootstrap_admin.py`, `scripts/step03_http_probe.py`, `src/champion_artifact.py`, `src/tactical_simulation.py`, `tests/conftest.py`, `tests/test_advanced_upgrades.py`, `tests/test_api_and_whatif.py`, `tests/test_step03_optional_api.py` et `tests/test_step03_security.py`.

Ruff/Black ont également touché pour la qualité les fichiers suivants, sans réécrire de modèle ni de résultat :

- `scripts/` : `build_scouting.py`, `build_scouting_per90.py`, `check_dashboard.py`, `check_season.py`, `check_season_dashboard.py`, `check_wc2022_dashboard.py`, `download_statsbomb_starter.py`, `evaluate_cross_competition.py`, `evaluate_season.py`, `evaluate_wc2022.py`, `evaluate_xg.py`, `generate_notebook.py`, `generate_progress_report.py`, `import_360.py`, `import_statsbomb_season.py`, `import_statsbomb_wc2022.py`, `setup_project.py`, `train_xg_gbdt_monotone.py`, `train_xt.py`, `update_notebook.py`, `verify_project.py`.
- `src/` : `artifacts.py`, `context360.py`, `data_loader.py`, `entity_bridge.py`, `explainability.py`, `features.py`, `features_360.py`, `models_gbdt.py`, `models_xg.py`, `models_xt.py`, `pdf_export.py`, `player_labels.py`, `scouting.py`, `scouting_per90.py`, `season_corpus.py`, `season_evaluation.py`, `skillcorner_loader.py`, `spatial.py`, `tactical_autopsy.py`, `tracking_loader.py`, `ui_theme.py`, `video_pipeline.py`, `video_tracking.py`, `wyscout_loader.py`.
- `tests/` : `test_artifacts.py`, `test_explainability.py`, `test_scouting.py`, `test_season_pipeline.py`, `test_tactical_autopsy.py`, `test_validation.py`, `test_video_pipeline.py`, `test_video_tracking.py`, `test_wc2022_360.py`, `test_xt.py`.

## 8. Reproduction

Depuis la racine du dépôt, dans PowerShell avec le venv de l'étape 2 :

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\ruff.exe check api src scripts tests app.py
.\.venv\Scripts\python.exe -m black --check api src scripts tests app.py
.\.venv\Scripts\python.exe -m pytest -rs
$env:COVERAGE_FILE = 'tmp/step03/.coverage'
.\.venv\Scripts\python.exe -m pytest --cov=api --cov=src --cov-branch --cov-report=xml:coverage.xml --cov-report=html:tmp/step03/htmlcov --junitxml=pytest-report.xml -rs
.\.venv\Scripts\python.exe -m coverage json -o tmp/step03/coverage.json
.\.venv\Scripts\python.exe -m scripts.step03_http_probe
git diff --check
git status --short
```

Pour contrôler les modèles et la base MLflow contre les empreintes initiales conservées dans `tmp/step03/baseline_sha.json` :

```powershell
$base = Get-Content tmp/step03/baseline_sha.json -Raw | ConvertFrom-Json
$base | ForEach-Object { $current = (Get-FileHash -Algorithm SHA256 -LiteralPath $_.path).Hash.ToLower(); [pscustomobject]@{Path=$_.path; Identique=($current -eq $_.sha256)} }
```

L'enregistrement initial des empreintes se reproduit avec `Get-ChildItem models -Filter *.joblib | Get-FileHash -Algorithm SHA256`, `Get-FileHash` sur le champion et sur `tmp/step02/mlflow.db`. Le contrôle de démarrage en production doit utiliser des variables injectées localement : `FOOTBALL_AI_ENV=production`, un `FOOTBALL_AI_DB_PATH` isolé, un `FOOTBALL_AI_JWT_SECRET` unique et `FOOTBALL_AI_CORS_ORIGINS` HTTPS ; ne pas afficher le secret dans un journal.

## 9. Limitations et verdict

Les 11 tests ignorés ne peuvent être exécutés sans corpus bruts ou OpenCV. La couverture du code vidéo et scouting complet reste basse, et les fixtures synthétiques ne remplacent pas les jeux de données d'origine. Les mots de passe de démonstration restent dans le code historique pour les tests isolés, mais leur création et leur usage en production sont bloqués. Les mots de passe existants emploient PBKDF2-SHA256 à 100 000 itérations ; un changement d'algorithme avec migration des comptes peut être planifié avant mise en ligne. Aucun mécanisme de limitation du débit de connexion, de révocation immédiate autre que la désactivation du compte/changement de rôle, ni TLS/reverse proxy n'a été déployé ici. Une revue des dépendances, de l'image Docker, des performances et de l'hébergement reste nécessaire.

**PASS** pour l'objectif local de sécurisation, qualité, tests, couverture API et intégration contrôlée du champion. **GO pour l'étape 4 SonarQube** : le code est propre pour Ruff/Black, les tests passent et les rapports XML sont disponibles. **NO-GO pour l'exposition publique** jusqu'aux contrôles SonarQube, Docker, performance, configuration TLS et déploiement prévus aux étapes ultérieures.
