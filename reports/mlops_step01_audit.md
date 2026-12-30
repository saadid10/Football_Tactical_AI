# Étape 1 — Audit technique et reproductibilité

**Projet :** Football Tactical AI · **Date :** 28 décembre 2026 · **Périmètre :** audit local, sans réentraînement, commit, push ni modification du code métier. Les mesures de cette page proviennent du poste Windows de Mehdi et du commit `18cd301d8d08ca6352064eaa87a604bba8a03561`. Les chiffres historiques sont explicitement distingués des mesures recalculées.

## 1. État initial et méthode

`git status --short --branch` donnait `## main...origin/main` sans fichier modifié ou non suivi. `git rev-parse HEAD` donnait le commit ci-dessus. Le dépôt distant est `https://github.com/saadid10/Football_Tactical_AI.git`. Aucun second dépôt n'a été créé. Les sept joblib, les rapports historiques et les CSV n'ont pas été écrasés. Les sorties de tests, bases SQLite d'audit, journaux et scripts de sonde sont dans `tmp/step01/`, ignoré par Git. Un venv Python 3.11 est dans `.venv/`, également ignoré.

L'audit a lu le handover, le README, l'audit de préparation, le manifeste, les trois fichiers requirements, `pyproject.toml`, `pytest.ini`, les fichiers d'environnement et d'exclusion, puis les sources API, ML, scripts, tests, docs et Postman. Le handover a été traité comme une hypothèse à vérifier. Aucun corpus volumineux ni poids vidéo n'a été téléchargé. Aucun paquet PyTorch, Ultralytics, CUDA ou OpenCV n'a été installé.

## 2. Architecture et flux réels

| Couche | Rôle et dépendances |
|---|---|
| Clients | `app.py` (Streamlit, non lancé ici), Swagger `/docs`, collection Postman. |
| API | `api/main.py` FastAPI 3.0.0, schémas Pydantic, JWT HS256 dans `api/auth.py`, RBAC admin/analyst, SQLite dans `api/database.py`. L'import de `api.main` initialise la base. |
| Inférence | `src/tactical_simulation.py` sert l'API et le dashboard. xG : features géométriques et 360, joblib scikit-learn, explications SHAP/Shapley ; xT : grilles JSON 12×8 ; scouting : profils CSV et KMeans. |
| Entraînement | `scripts/evaluate_wc2022.py` et `scripts/evaluate_season.py` extraient des événements bruts puis ajustent et calibrent les logistiques. `scripts/train_xg_gbdt_monotone.py` utilise directement les CSV de features versionnés. `scripts/train_xt.py` et `scripts/build_scouting.py` requièrent les corpus bruts. Ces scripts écrivent sous `models/` et `reports/` : ils n'ont pas été lancés. |
| Stockage | Sept joblib versionnés, grilles xT JSON, CSV de features et rapports versionnés ; SQLite locale ignorée. Les poids `.pt` et les corpus bruts sont absents et optionnels pour cet audit. |

`/models` expose **six entrées** dans ce clone : `wc_2022_360`, `epl_2015_16`, `demo`, les deux GBDT et `xt_grid_12x8`. Il ne liste pas le baseline WC malgré son accès par `model_key=wc_2022_baseline`. Il ne liste pas le scouting : `src/scouting.py` exige aussi les trois sources Wyscout brutes et leurs SHA, absentes ici. Le modèle `demo` est annoncé mais son inférence renvoie 404 sans `open-data`. Les modèles xG WC/EPL et les grilles xT fonctionnent avec les artefacts versionnés. Le détail des matchs et l'autopsie tactique demandent les événements StatsBomb bruts. La vidéo et le dashboard complet demandent d'autres données et dépendances facultatives.

## 3. Outils et capacité du poste

| Contrôle exécuté | Résultat |
|---|---|
| Python | `py -0p` voit 3.13 et 3.11 ; `py -3.11 --version` : **3.11.9** ; `py -3.13 --version` : **3.13.5**. Le Python 3.13 local ne peut pas créer un venv : échec `ensurepip`, et son installation `C:\Users\Mahdi\AppData\Local\Programs\Python\Python313` manque `Lib/encodings`. |
| Compatibilité Python/ML | Venv 3.11 créé ; `scikit-learn==1.9.1` installé et les sept joblib chargés après SHA, sans échec. Donc Python 3.11 **fonctionne pour l'API CPU auditée** ; la recommandation 3.12+ du handover n'est pas une nécessité démontrée pour ce sous-ensemble. Compatibilité de l'environnement vidéo complet non vérifiée. |
| Dépendances installées | `scikit-learn 1.9.1`, `numpy 2.4.6`, `pandas 3.1.2`, `scipy 1.17.1`, `joblib 1.6.0`, `fastapi 0.163.2`, `uvicorn 0.58.0`, `pytest 9.2.0`, `ruff 0.17.8`, `black 26.12.0`, `pytest-cov 7.1.0` dans `.venv`. `pip check` : **No broken requirements found**. `pytest-cov` était absent de `requirements-api.txt` et `requirements-dev.txt` ; installé uniquement dans le venv pour cet audit. Les bornes larges de `requirements-api.txt` ne constituent pas un lock reproductible. |
| Git / GitHub CLI | Git local propre au début ; `gh 2.106.0`. `gh auth status` indique compte `Mehdi77-dev` actif mais jeton invalide (`HTTP 401`). Les droits collaborateur, scopes et permissions Actions **non vérifiables** tant que la session n'est pas réauthentifiée. Aucun jeton affiché. |
| Docker | CLI **29.9.3**, moteur absent/injoignable sur `npipe:////./pipe/docker_engine` ; lecture de `~/.docker/config.json` refusée dans cette session. Aucun build/conteneur testé. |
| Java / JMeter / SonarScanner | Java **17.0.12** ; JMeter non trouvé sur PATH ni dans `C:\outils` ; SonarScanner CLI **6.2.1.4610** présent. Serveur SonarQube non vérifié. |
| CPU / RAM / GPU / disque | Ryzen 7 4800H, **8 cœurs / 16 threads** ; RAM physique **7 916 032 000 octets** (~7,37 Gio) ; GTX 1650 Ti **4096 MiB**, pilote **457.49** ; disque C: **510 770 802 688 octets**, libres **38 224 441 344 octets** (~35,6 Gio). Mesures WMI et `nvidia-smi`. |
| Ports | `netstat -ano -p tcp` ne montrait aucun écouteur sur **3000, 5000, 8000, 9000, 9090** au contrôle. Un port local éphémère a pu être lié et utilisé par Uvicorn. Cela n'assure pas la disponibilité future de ces ports. |

Pour 8 Go de RAM, API + ML tabulaire CPU est praticable : Uvicorn en audit utilisait ~**231 Mo de working set** après les requêtes (un instantané, pas un pic). Prévoir des limites mémoire pour MLflow, SonarQube, Prometheus et Grafana : leur exécution simultanée n'a pas été mesurée. Le GPU vidéo est hors périmètre. L'espace libre est suffisant pour l'audit ; dimensionner les images et volumes avant Docker. Aucun service payant n'est nécessaire pour l'étape 2 locale.

## 4. Intégrité, modèles et données

Le manifeste contient **24 entrées**. Contrôle SHA-256 **et taille** avant toute désérialisation : **20 PASS**, **3 absents** (poids vidéo `.pt` optionnels), **1 FAIL**. Le FAIL est la collection Postman : manifeste `37e97206030256f3ed1b7a396d889ef9d0fd776b5a39e9e6faa408bc57c691f5`, 13 820 octets ; fichier actuel `2991227e29c7c32a0cbd05de746fc592c4a21e2aabdbfe658aa9b49bcb68430a`, 14 248 octets. La cause de l'écart n'a pas été établie ; ne pas mettre à jour le manifeste sans revue de la collection. Tous les **sept joblib** concordent avec le manifeste.

Abréviations de features **G4**, dans cet ordre : `distance_to_goal`, `shot_angle_deg`, `is_header`, `is_penalty`. **S9** : G4 puis `defenders_in_cone`, `nearest_defender_dist`, `opponents_within_3m`, `gk_in_cone`, `gk_dist_to_goal`. **Scout12** : `pass_share`, `pass_accuracy`, `forward_pass_share`, `progressive_pass_share`, `cross_share`, `shot_share`, `defensive_duel_share`, `aerial_duel_share`, `acceleration_share`, `mean_start_x`, `wide_share`, `final_third_share`. Les objets chargés confirment 4, 9 ou 12 features ; pour Scout12, les noms viennent de `reports/scouting_model.json`. Métadonnées d'expérience : sérialisation **scikit-learn 1.9.1**, chargement vérifié avec exactement 1.9.1 et joblib 1.6.0. Le format joblib ne doit pas être considéré comme portable entre versions non vérifiées.

| Artefact / identifiant API | Architecture, source et métriques test disponibles | Octets | SHA-256 vérifié |
|---|---|---:|---|
| `wc_2022_xg_360_sigmoid.joblib` / `wc_2022_360` | Imputer médiane + standardiser + LogisticRegression + sigmoid FrozenEstimator ; **S9** ; WC 2022 ; AUC 0,8188, Brier **calibré 0,0913**, log-loss **calibré 0,3080**. | 3 253 | `cea401f9bc8ab257e19e7f487d744e5fc350450cbad9b496e1ac057df463c5f1` |
| `wc_2022_xg_baseline_sigmoid.joblib` / `wc_2022_baseline` | Standardiser + LogisticRegression + sigmoid ; **G4** ; WC ; AUC 0,8201, Brier calibré 0,0933, log-loss calibré 0,3125. Non listé par `/models`. | 2 548 | `71ea6f34449da6ad7bef45aff930ec48d92bbde272e9f15cbe00005b04d5ea31` |
| `wc_2022_xg_360_gbdt.joblib` / `wc_2022_360_gbdt` | HistGradientBoostingClassifier monotone ; **S9** ; WC ; AUC 0,8041, Brier 0,0861, log-loss 0,3079. | 157 232 | `e6d096d37baf35a6b1e463229ba2c5b29de09e7625a8517cb7dfb2088c8558c5` |
| `epl_2015_16_xg_sigmoid.joblib` / `epl_2015_16` | Standardiser + LogisticRegression + sigmoid ; **G4** ; EPL 2015/16 ; AUC 0,7675, Brier calibré 0,0859, log-loss calibré 0,2975. | 2 548 | `0babdc14ab17181641cf06757d48278b86ac4fdcfa78c284b154ad7ee983b06f` |
| `epl_2015_16_xg_gbdt.joblib` / `epl_2015_16_gbdt` | HistGradientBoostingClassifier monotone ; **G4** ; EPL ; AUC 0,7614, Brier 0,0861, log-loss 0,2995. | 192 400 | `51397ebb3dad71cd216add47d16db0a7dcccc72bfa5dff07273c5a6a49d99b3f` |
| `xg_baseline.joblib` / `demo` | LogisticRegression ; **G4** ; prototype WC 10 matchs, Leave-One-Match-Out exploratoire ; pas de test final comparable. Modèle chargé, prédiction HTTP 404 sans événements bruts. | 1 199 | `6cfc15b11e8287f1a9b509fa08a0a38b03dcdbbd1d165b817c7bd2f0fdfd3b30` |
| `scouting_style.joblib` / `scouting_kmeans_cosine` (non exposé ici) | Dictionnaire StandardScaler + KMeans, **Scout12** ; Wyscout 2017/18 ; k=3, silhouette 0,2892 dans le rapport historique, **aucune métrique xG**. Sources brutes exigées par l'API. | 9 597 | `0b1b9c156237ecaa13b4b48f88ccde8240c2e6a19d8332c9fb561ee9301dcd58` |

Les dépendances d'inférence xG sont Python, numpy/pandas, scipy, scikit-learn, joblib et les CSV d'arrière-plan SHAP, plus les JSON de métriques. xT utilise `reports/wc_2022/xt_model.json`, `reports/epl_2015_16/xt_model.json` et `reports/xt_model.json` (grilles 12×8) avec numpy ; il n'a ni ROC-AUC ni Brier. Le scouting requiert également `reports/scouting_profiles.csv`, `reports/player_season_profiles.csv`, `reports/scouting_model.json` **et**, par la vérification actuelle, les trois sources Wyscout. Les CSV de features ne suffisent pas à reconstruire xT, le scouting ni le corpus demo.

| CSV versionné | Structure vérifiée | SHA-256 | Reproductibilité |
|---|---|---|---|
| `reports/wc_2022/shots_features_360.csv` | 1 453 tirs, 29 colonnes, 64 matchs ; train/calibration/test = **871/271/311 tirs**, **40/11/13 matchs** ; 0 match hors split, 0 chevauchement. | `ca158ec00879829d8b0f087cb294b9e8c71f98a991ab01650e624b69354f260c` | Suffit pour entraîner/comparer logistique G4/S9 et GBDT S9 sur les features déjà extraites ; ne reproduit pas l'extraction des événements/360 ni xT. |
| `reports/epl_2015_16/shots_features.csv` | 9 907 tirs, 20 colonnes, 380 matchs ; **6 271/1 583/2 053 tirs**, **243/61/76 matchs** ; 0 match hors split, 0 chevauchement. | `8947b29b4a95567313a422cd2183d40ca4113524ae088676952acb9c1d69cc14` | Suffit aux candidats xG G4 sur features gelées ; ne reproduit pas l'extraction brute ni xT. Le handover indique à tort 240/60/80 matchs. |

Les deux SHA CSV concordent avec les évaluations historiques. Les scripts logistiques officiels demandent les événements bruts et peuvent écrire sous `models/` ; une voie de réentraînement depuis CSV doit être créée à l'étape 2 **vers un répertoire neuf** pour préserver les artefacts. Les splits par match et l'ordre temporel sont documentés dans `split.json`. `GroupKFold(5)` est limité au train ; l'imputation et la normalisation sont ajustées sur le train ; le sigmoid est ajusté sur la calibration séparée. Le GBDT choisit ses hyperparamètres sur le train par Brier CV. Le `random_state=42` est explicite pour les estimateurs concernés. Risques résiduels : test WC petit et concentré en fin de tournoi, dépendance entre tirs d'un même match, généralisation inter-compétitions limitée, et **réutilisation future du test historique pour choisir un modèle** qui détruirait son caractère indépendant. L'absence des sources brutes empêche de vérifier indépendamment l'extraction des features et l'ordre chronologique depuis les événements originaux.

Les métriques des logistiques ont été **recalculées** depuis les `test_predictions.csv` (311 et 2 053 lignes) ; les deux GBDT ont été **réévalués depuis les joblib chargés** sur les lignes test des CSV. Les résultats concordent avec les JSON. Sur WC, le modèle 360 **brut** donne AUC 0,8188, Brier **0,0841**, log-loss **0,2952** ; l'artefact déployé **calibré** donne AUC 0,8188, Brier **0,0913**, log-loss **0,3080**. La calibration sigmoid dégrade ici Brier et log-loss du 360 sur le test, bien qu'elle soit l'artefact déclaré principal. Le baseline WC brut donne Brier 0,0856/log-loss 0,2945 ; calibré 0,0933/0,3125. Sur EPL, le brut donne 0,0861/0,2979 et le calibré 0,0859/0,2975. Ne jamais comparer le score brut d'un candidat au score calibré d'un autre en prétendant comparer leurs artefacts déployables.

## 5. API HTTP réelle (Uvicorn local)

Serveur lancé sur `127.0.0.1`, port éphémère libre, base `tmp/step01/api_audit.db`, secret JWT aléatoire de test ; processus arrêté proprement après les sondes. Les latences sont **indicatives, une requête locale par cas**, sans test de charge. Working set observé après requêtes : **230 785 024 octets** (~220 Mio). Prédictions Python/HTTP identiques sur les exemples (`écart absolu 0,0` pour xG et xT).

| Requête / condition | HTTP observé | Détail |
|---|---:|---|
| `GET /`, `/health`, `/models`, `/docs` | 200 chacun | `/health` annonce 6 modèles ; latences ~3–8 ms après démarrage. |
| `POST /auth/login` admin et analyst ; `GET /auth/me` avec JWT | 200 | Login ~85 ms ; `/auth/me` ~6 ms. Aucun jeton conservé dans le rapport. |
| `GET /auth/me` et `/auth/users` sans JWT | 401 | Restriction effective sur ces routes. |
| `GET /auth/users` analyst puis admin | 403 puis 200 | RBAC effectif sur cette route. |
| `POST /predict/xg` WC 360 | 200 | `xg_probability=0,13165`, ~105 ms ; cohérent avec Python. WC baseline, WC GBDT, EPL sigmoid et EPL GBDT : 200 également. |
| `POST /predict/xt` WC | 200 | `xt_added=0,09899`, ~19 ms ; cohérent avec Python. |
| xG et xT avec coordonnées hors terrain | 422 chacun | Validation Pydantic effective. |
| `GET /watchlist`, `POST /watchlist` sans JWT | 200, **201** | Création enregistrée comme `anonymous`, ~14 ms. |
| `POST /auth/register` sans JWT, rôle `admin` | **201** | **Élévation de privilège critique** confirmée sur la seule base temporaire. |
| `GET /history` sans JWT | 200 | Les payloads et utilisateurs des prédictions sont consultables publiquement. |
| `GET /matches` sans corpus ; `POST /predict/xg` demo sans corpus | **500**, **404** | Le 500 est un défaut de gestion d'absence de données ; le demo est listé mais inutilisable dans ce clone. |
| `GET /players/search?q=Mbappe` | 200 | Liste vide sans sources Wyscout ; scouting non annoncé dans `/models`. |

Les 401/403 observés concernent les endpoints qui déclarent une protection. Les prédictions, la watchlist et l'historique sont volontairement publics dans le code actuel ; cette portée est incompatible avec une API publique qui accepte des écritures ou conserve des données utilisateur sans contrôle supplémentaire.

## 6. Qualité et tests

Contrôles lancés **sans auto-correction**. Ruff (`api src scripts tests app.py`) : **FAIL, 100 erreurs** : W293 64, F401 17, E402 9, E731 6, E741 2, F541 2. Black `--check --fast` : **FAIL, 63 fichiers à reformater, 4 conformes**. `--fast` sert ici à éviter l'avertissement du contrôle AST Python 3.11 pour le `target-version=py312` du projet ; il ne reformate rien. Le `pytest.ini` effectif a priorité sur les options pytest de `pyproject.toml`.

Pytest + pytest-cov : **70 collectés, 59 réussis, 11 ignorés, 0 échec**, ~52 s. Répartition des ignorés : **5** tests StatsBomb WC brut (1 API match, 4 autopsies), **4** Wyscout brut (3 API, 1 scouting), **2** vidéo `cv2` absent. Ces tests couvrent des fonctions optionnelles ou dépendantes de corpus ; ils ne prouvent pas leur fonctionnement dans ce clone. Il faut éviter de les compter comme réussis dans la CI, et prévoir une suite séparée avec jeux de données autorisés et légers pour les fonctions exigées en production. Le total `70 passed` du handover correspond à un autre environnement et n'est pas reproduit ici.

Couverture réelle des lignes : **api 524/631 = 83,04 %**, **src 1 907/4 394 = 43,40 %**, **ensemble 2 431/5 025 = 48,38 %** (affiché 48 %). Les modules demandant les corpus et la vidéo baissent fortement `src`. Rapports : `tmp/step01/junit.xml`, `tmp/step01/coverage.xml`, `tmp/step01/coverage.json`. Les fichiers restent locaux sous le répertoire ignoré ; aucun seuil de couverture existant n'a été contourné.

## 7. Sécurité, anomalies et reproductibilité

| Priorité | Constat et action avant exposition publique |
|---|---|
| **Critique** | `POST /auth/register` permet de choisir `role=admin` sans JWT (201 observé). Réserver la création des admins à une procédure d'amorçage contrôlée ; limiter l'inscription publique au rôle analyst ou la désactiver. Ajouter tests 401/403 et test de non-élévation. |
| **Critique** | `api/database.py` crée automatiquement deux comptes de démonstration à mots de passe connus ; `api/auth.py` contient un secret JWT de repli statique. Désactiver le seed en production, exiger un secret fort fourni par l'environnement au démarrage, faire tourner les identifiants de test hors production. La doc Swagger affiche aussi un exemple de compte demo. Aucun mot de passe ou secret n'est reproduit ici. |
| **Élevée** | `POST /watchlist` est public, `GET /history` expose les payloads et utilisateurs, et les prédictions journalisent les entrées. Définir authentification, autorisations par utilisateur, rétention et filtrage avant déploiement public. `CORS allow_origins=["*"]`, méthodes et en-têtes tous ouverts : limiter aux origines nécessaires. |
| **Élevée** | `/matches` sans corpus renvoie 500 ; `/models` annonce `demo` alors que son inférence renvoie 404. Rendre les capacités conditionnelles aux données présentes et renvoyer une réponse contrôlée (503/404 selon contrat). Distinguer la disponibilité d'un joblib de celle de l'inférence complète. |
| **Moyenne** | Manifeste Postman décalé ; pas de lock de dépendances transverses ; Python 3.13 local incomplet. Fixer les versions CI/Docker et contrôler les SHA des données, modèles et rapports, puis réviser ou régénérer le manifeste après enquête. |
| **Moyenne** | `gh` local HTTP 401 : droits de push, scopes et permissions `contents`, `packages`, `actions` non vérifiés. Réauthentification par Mehdi nécessaire avant CI/CD. Pour un dépôt public, éviter un runner self-hosted sur ce PC pour les PR non fiables : accès potentiel au réseau local, aux secrets et au disque. Préférer runner GitHub hébergé pour tests CPU. |
| **Faible / hygiène** | Aucun fichier `.env`, SQLite, `.pem` ou `.key` suivi par Git. Scan local de 154 fichiers suivis avec motifs de jetons, clés privées et clés cloud usuelles : **0 correspondance** ; ce contrôle heuristique ne prouve pas l'absence de tout secret. Un chemin `C:\Users\saaad` apparaît dans une archive historique `reports/progress_audit_2026_11_23.json`, sans usage exécutable trouvé. |

## 8. Stratégie MLOps à préparer, sans l'implémenter ici

1. **Étape 1 :** audit présent, préserver les artefacts et documenter les blocages.
2. **Étape 2 :** MLflow Tracking et Registry locaux (SQLite + stockage de fichiers), candidats xG entraînés dans un répertoire neuf depuis CSV vérifiés. Comparer les candidats d'un **même corpus, même liste d'ID de matchs et même partition**, avec métriques de l'**artefact réellement déployable**. Sélection par Brier CV groupée sur train, validation de calibration séparée ; seuils et décision de promotion fixés avant examen du test. Le test historique peut servir de contrôle de non-régression, pas de nouveau test indépendant après sélection. Conserver WC et EPL dans deux groupes de comparaison distincts ; ne pas appliquer les métriques xG à xT ou au KMeans.
3. **Étape 3 :** corriger Ruff/Black sous revue, fiabiliser tests et couverture. Définir un gate progressif par modules requis ; le 48 % global actuel ne doit pas être présenté comme une cible atteinte.
4. **Étape 4 :** SonarQube Community Build et Quality Gate, probablement hébergés temporairement/localement compte tenu des 8 Go.
5. **Étape 5 :** JMeter, scénarios authentifiés et non authentifiés, xG/xT, erreurs et charge CPU ; établir un seuil de latence à partir de mesures répétées, pas des requêtes unitaires de cet audit.
6. **Étape 6 :** GitHub Actions sur runner hébergé, installation CPU verrouillée, lint/tests/gates avant build Docker ; images à empreinte immuable. Docker engine doit être démarré et vérifié localement.
7. **Étape 7 :** évaluer une option cloud gratuite **sans carte** lors de cette étape, selon les offres alors disponibles ; corriger auparavant les défauts de sécurité critiques. Aucun fournisseur n'a été validé ici.
8. **Étape 8 :** métriques Prometheus, Grafana, alertes et tests prouvant les blocages des gates ML, qualité, sécurité et déploiement.

**Seuils xG WC proposés pour l'artefact calibré existant, sur les 311 mêmes tirs test :** ROC-AUC ≥ **0,78**, Brier ≤ **0,095**, log-loss ≤ **0,320**. Les résultats recalculés de cet artefact (0,8188 ; 0,0913 ; 0,3080) passent, mais la marge Brier n'est que 0,0037 et la précision est limitée par 13 matchs test. Ces seuils sont des **gates de non-régression sur ce test gelé**, à compléter par intervalles par match et contrôle de calibration ; ils ne garantissent pas la généralisation. Le handover associe à tort Brier 0,0841/log-loss 0,2952 du **modèle brut** au joblib calibré. Pour EPL, le seuil WC AUC 0,78 rejetterait le modèle historique 0,7675 : établir des seuils EPL séparés sur son propre test. Aucun F1 macro Iris n'est pertinent pour une probabilité de but ; optimiser Brier/log-loss et surveiller AUC et calibration.

**Identité d'artefact à garantir à l'étape 2 :** écrire chaque candidat une seule fois sous un chemin neuf ; calculer SHA-256 ; charger **ces octets** pour l'évaluation et la validation ; journaliser dans MLflow le fichier, le SHA, les features dans l'ordre, versions, split et SHA CSV ; vérifier après enregistrement Registry que le fichier téléchargé porte le même SHA ; copier cet artefact par digest dans l'image Docker ; au démarrage, comparer le SHA réel au SHA attendu et refuser de servir en cas d'écart. Ne jamais réentraîner implicitement pendant le build ou le déploiement. La sélection doit pointer vers le run et la version Registry de ce même objet.

## 9. Synthèse PASS / FAIL / PARTIAL / NON VÉRIFIÉ

| Contrôle | Statut | Preuve / limite |
|---|---|---|
| Dépôt initial et préservation des artefacts historiques | **PASS** | Commit et propreté initiaux confirmés ; aucune sortie historique modifiée. |
| Venv CPU, imports, pip check, scikit-learn 1.9.1, sept joblib | **PASS** | Python 3.11.9, chargements après SHA et `pip check` réussis. |
| Manifeste de 24 artefacts | **PARTIAL** | 20 PASS, 3 poids optionnels absents, 1 collection Postman FAIL. |
| Splits/CSV et métriques xG | **PASS** | 0 chevauchement ; recalcul des logistiques et GBDT concordant. Extraction depuis brut non vérifiée. |
| API principale et cohérence Python/HTTP | **PARTIAL** | Routes principales 200, xG/xT identiques ; demo 404 et matchs 500 sans brut. |
| Authentification et sécurité pour publication | **FAIL** | Admin créé sans auth ; comptes demo/secret de repli ; watchlist/historique publics. |
| Pytest / rapports | **PARTIAL** | 59 PASS, 11 SKIP ; couverture 48,38 %. |
| Ruff / Black | **FAIL** | 100 erreurs Ruff, 63 fichiers Black. |
| GitHub permissions / Docker engine / JMeter / SonarQube serveur | **NON VÉRIFIÉ** | `gh` 401, moteur Docker indisponible, JMeter absent, serveur Sonar non démarré ; CLI/scanner contrôlés. |
| Poids vidéo et corpus bruts | **NON VÉRIFIÉ** | Absents par choix de périmètre. |

## 10. Commandes de reproduction (PowerShell, racine du dépôt)

Ces commandes supposent le commit audité, Windows, Python 3.11 accessible par `py` et les accès nécessaires à l'installation des paquets. Elles n'exécutent **aucun entraînement**. Les secrets et bases de test restent locaux. `tmp/step01/model_probe.py` et `tmp/step01/http_probe.py` sont les sondes locales de cet audit, sous `tmp/` ignoré ; elles peuvent être relancées sur ce workspace. Le serveur de la sonde HTTP est arrêté par un bloc `finally`.

```powershell
git status --short --branch
git rev-parse HEAD
py -0p
py -3.11 --version
gh --version
gh auth status
docker version
java -version
sonar-scanner --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory,NumberOfLogicalProcessors
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores
Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='C:'" | Select-Object Size,FreeSpace
netstat -ano -p tcp | Select-String 'LISTENING' | Select-String ':8000 |:5000 |:9000 |:9090 |:3000 '
```

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt ruff black pytest-cov
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe tmp/step01/model_probe.py
.\.venv\Scripts\python.exe -m ruff check api src scripts tests app.py
.\.venv\Scripts\python.exe -m black --check --fast api src scripts tests app.py
```

Contrôle SHA sans désérialisation, directement depuis le manifeste :

```powershell
$m = Get-Content reports/mlops_artifacts_manifest.json -Raw | ConvertFrom-Json
$m.artifacts | ForEach-Object {
    if (Test-Path -LiteralPath $_.path) {
        $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $_.path).Hash.ToLower()
        [pscustomobject]@{Path=$_.path; Status=if ($actual -eq $_.sha256 -and (Get-Item -LiteralPath $_.path).Length -eq $_.size_bytes) {'PASS'} else {'FAIL'}; SHA256=$actual}
    } else { [pscustomobject]@{Path=$_.path; Status='ABSENT'; SHA256=$null} }
}
```

```powershell
New-Item -ItemType Directory -Force tmp/step01 | Out-Null
$env:FOOTBALL_AI_DB_PATH = Join-Path (Resolve-Path tmp/step01).Path 'pytest_audit.db'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLCONFIGDIR = Join-Path (Resolve-Path tmp/step01).Path 'mpl'
$env:COVERAGE_FILE = Join-Path (Resolve-Path tmp/step01).Path '.coverage'
.\.venv\Scripts\python.exe -m pytest -ra --basetemp=tmp/step01/pytest_tmp -o cache_dir=tmp/step01/pytest_cache --junitxml=tmp/step01/junit.xml --cov=api --cov=src --cov-report=xml:tmp/step01/coverage.xml --cov-report=term
.\.venv\Scripts\python.exe tmp/step01/http_probe.py
git status --short --branch
```

## Verdict

**GO pour l'étape 2 en local, avec périmètre CPU isolé et sans exposition publique.** Les données de features, versions compatibles et artefacts suffisent à développer et vérifier la traçabilité MLflow ainsi que les gates xG sans toucher aux modèles historiques. **NO-GO pour déploiement public ou promotion automatique en production** tant que l'élévation de rôle, les comptes de démonstration, le secret JWT de repli, les accès anonymes et les écarts de qualité ne sont pas corrigés. L'étape 2 ne doit pas être considérée comme commencée par cet audit.
