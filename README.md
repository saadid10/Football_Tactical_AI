# ⚽ Football Tactical AI
### Système Intelligent d'Analyse Spatiale, Prédictive et Explicable au Football
**Projet Capstone de 5ème Année · Ingénierie IA & Data Science (IADATA)**

---

## 👥 Équipe de Réalisation
- **Saad-Eddine ID HAISSOUN** — Ingénierie des données multibases, standardisation spatiale 120×80, architecture pipeline, modélisation prédictive (`xG + StatsBomb 360`, `xT`) & API REST.
- **Mahdi ELMESKINI** — Interface analytique *Dark Stadium Pro* (Streamlit), Computer Vision broadcast (`YOLOv8 + ByteTrack`), Scouting (`KMeans` / Cosinus), Explicabilité XAI (`SHAP`) & Déploiement MLOps.

> **🚀 Intégration MLOps & Reprise CI/CD :** Consulter [`HANDOVER_MLOPS.md`](HANDOVER_MLOPS.md), [`reports/mlops_readiness_audit.md`](reports/mlops_readiness_audit.md), [`reports/mlops_artifacts_manifest.json`](reports/mlops_artifacts_manifest.json), [`requirements-api.txt`](requirements-api.txt) et [`.env.example`](.env.example).

> **Azure Streamlit (préparation locale) :** [guide de l'étape 7](docs/mlops_step07_streamlit_azure.md). Les corpus publics sont récupérés et vérifiés directement sur la VM avec `python3 -m deployment.azure.bootstrap_public_data --root /home/azureuser/football-deployment/corpora --fetch`. Les vidéos privées, SkillCorner et les poids vidéo sont traités séparément ; aucun corpus brut n'est publié dans Git ou GHCR.

**Étape 2 MLOps locale :** voir [`docs/mlops_step02.md`](docs/mlops_step02.md) pour lancer MLflow, entraîner les candidats xG WC 2022, appliquer le Quality Gate et récupérer le champion expérimental. Les résultats vérifiés sont dans [`reports/mlops_step02_mlflow_report.md`](reports/mlops_step02_mlflow_report.md).

**Étapes 4–5 validées localement :** le [Quality Gate SonarQube Cloud](reports/mlops_step05_final_audit.md) passe sur le code de l'étape 5 avec **80,8584 %** de couverture du nouveau code, zéro nouvelle anomalie et **191 tests réussis / 11 ignorés**. Le scénario JMeter inchangé donne **420/420 requêtes**, P95 xG **275,65 ms** et xT **137,0 ms** sur le run final. Ces résultats ne constituent pas un déploiement public.

**Étape 6 préparée :** le [guide CI/CD et Docker](docs/mlops_step06_cicd_docker.md) décrit les six jobs, le package champion versionnable, l'image CPU et les actions GitHub nécessaires. Le [rapport d'audit](reports/mlops_step06_cicd_docker_report.md) distingue les vérifications locales des jobs GitHub/Docker encore non exécutés. Aucun workflow n'a été poussé ni lancé.

**Étape 3 API :** voir [`docs/api_security_step03.md`](docs/api_security_step03.md) pour les variables de sécurité, l'initialisation contrôlée du premier administrateur, les JWT requis sur les prédictions, watchlists et historiques, et l'activation facultative du champion MLflow. Les comptes de démonstration sont désormais désactivés par défaut.

---

## 🎯 Vue d'Ensemble & Périmètre Vérifié

**Football Tactical AI** unifie l'analyse événementielle, la capture spatiale `StatsBomb 360`, le tracking optique (`25 FPS` & `10 FPS`), la vision par ordinateur sur flux vidéo TV/Broadcast (`.mp4`) et une architecture **Client–Serveur RESTful (`FastAPI`)** dans un référentiel géométrique unique de **120 × 80 unités**.

| Source / Corpus | Volume Vérifié | Contexte Spatial / Tracking | Usage Analytique Principal |
| :--- | :--- | :--- | :--- |
| **Mondial 2022 complet** | **64 matchs**, 234 637 événements, 1 453 tirs | **StatsBomb 360 (64/64 matchs, 203 882 frames)** | `xG + 360` (Logistique calibrée **&** `HistGBDT` monotone), **Shapley exact ($2^M$)**, `xT` & Entity Bridge |
| **Premier League 2015/16** | **380 matchs**, 1 313 773 événements, 9 907 tirs | Événementiel 120×80 (sans 360) | Validation saison complète (`243 / 61 / 76`), `HistGBDT` monotone & transfert inter-compétitions |
| **Échantillon LOMO Mondial 2022** | **10 matchs**, 38 998 événements, 221 tirs | Événementiel 120×80 | Benchmark rapide en validation croisée *Leave-One-Match-Out* (10 plis) |
| **Wyscout 2017/18 (5 ligues)** | **1 826 matchs**, 3 071 395 événements, 3 603 joueurs | Coordonnées normalisées `[0–100] → 120×80` | **Minutes officielles Per-90**, Z-scores intra-ligue, **7 Rôles Tactiques**, Radar Centiles, Cosinus & `SHAP` |
| **Metrica Sports** | **2 matchs complets CSV** | Tracking optique **25 FPS** + vitesses $(v_x, v_y)$ | **Pitch Control Dynamique** (temps d'interception Spearman), **EPV Contextuel (`xT × PC`)** & Voronoï |
| **SkillCorner Open Data** | **20 matchs** (A-League 2024/25) | Tracking broadcast extrapolé **10 FPS** (`120×80`) | Unifié dans le Tactical Hub (`03 · Tactique` + Pitch Control / EPV) & dashboard dédié multi-périodes |
| **Studio Vidéo Broadcast IA** | Clips `.mp4` TV / Botola Pro | **YOLOv8 + ByteTrack + Homographie 29 points** | Projection `120×80`, Pitch Control vidéo, Radar HTML5, télémétrie RMSE/cinématique & garde-fou parallaxe 3D ($z > 0$) |

---

## 📊 Résultats Scientifiques Clés (Tests Chronologiques Réservés)

Les modèles principaux sont gelés sur les partitions d'entraînement et évalués sur des tests finaux chronologiques strictement réservés, **sans aucune fuite de données**. Le dépôt confronte systématiquement l'approche linéaire calibrée (`LogisticRegression + Sigmoid`) à un **Gradient Boosting non-linéaire sous contraintes de monotonie métier (`HistGradientBoostingClassifier` + `monotonic_cst`)** expliqué par **valeurs de Shapley coalitionnelles exactes ($2^M$)**. Toutes les sorties sont chaînées par empreintes cryptographiques **SHA-256**.

### 1. Évaluation Intra-Compétition & Benchmark Non-Linéaire (Test Réservé)
| Compétition & Protocole | Variante Évaluée | ROC-AUC | Score de Brier | Log-Loss |
| :--- | :--- | :---: | :---: | :---: |
| **Mondial 2022** *(13 matchs test, 311 tirs)* | **HistGradientBoosting Monotone + 360 (Shapley Exact)** | **`0.8041`** | **`0.0861`** | **`0.3079`** |
| **Mondial 2022** *(13 matchs test, 311 tirs)* | **Logistique + 360 + Calibration Sigmoid** | **`0.8188`** | **`0.0913`** | **`0.3080`** |
| **Mondial 2022** *(13 matchs test, 311 tirs)* | Logistique + StatsBomb 360 (brute) | `0.8188` | `0.0841` | `0.2952` |
| **Mondial 2022** *(13 matchs test, 311 tirs)* | Référence constante (taux train) | `0.5000` | `0.1149` | `0.3919` |
| **Premier League 2015/16** *(76 matchs test, 2 053 tirs)* | **HistGradientBoosting Monotone (Shapley Exact)** | **`0.7746`** | **`0.0861`** | **`0.2981`** |
| **Premier League 2015/16** *(76 matchs test, 2 053 tirs)* | **Logistique + Calibration Sigmoid** | **`0.7675`** | **`0.0859`** | **`0.2975`** |
| **Premier League 2015/16** *(76 matchs test, 2 053 tirs)* | Référence constante (taux train) | `0.5000` | `0.0974` | `0.3455` |

### 2. Test de Transfert Inter-Compétitions (Sans Réentraînement ni Recalibration)
- **Premier League 2015/16 → Mondial 2022** *(311 tirs, 13 matchs)* : **ROC-AUC = `0.824`** · **Brier = `0.088`**
- **Mondial 2022 → Premier League 2015/16** *(2 053 tirs, 76 matchs)* : **ROC-AUC = `0.771`** · **Brier = `0.087`**

### 3. Avancées Méthodologiques Majeures
1. **Contraintes Monotones & Shapley Exact ($2^M$)** (`src/models_gbdt.py`) : élimine l'inversion de signe observationnelle du gardien absent du cône (`xG(sans gardien) ≥ xG(avec gardien)`) et restitue les interactions non-linéaires (xG Penalty = `58,5 %` WC / `87,2 %` EPL) avec erreur d'additivité log-odds `0.0`.
2. **Scouting Per-90 Minutes, Z-Scores Intra-Ligue & 7 Rôles Tactiques** (`src/scouting_per90.py`) : reconstruction des minutes exactes sur `1 826` feuilles de match Wyscout (`1 806` joueurs $\ge 450$ min), neutralisation du biais de tempo entre les 5 ligues, 7 archétypes tactiques nommés (silhouette Défenseurs `0.3754`) et Radar Centiles polaire.
3. **Pitch Control Dynamique & EPV Contextuel Off-Ball** (`src/spatial.py`) : vecteurs vitesse instantanés $(v_x, v_y, \text{km/h})$, temps d'interception physique Spearman ($\tau = 0,55\text{ s}$, $105\times 68\text{ m}$ UEFA) et croisement `EPV = xT × Pitch Control`.
4. **Télémétrie Quantitative Computer Vision & Garde-Fou Parallaxe 3D ($z > 0$)** (`src/video_tracking.py`) : RMSE d'homographie en mètres physiques, plausibilité cinématique ($\le 11,5\text{ m/s}$), persistance ByteTrack et borne analytique $\Delta r = h \cdot \cot\theta_{\text{cam}}$ sur ballons aériens.
5. **Pont d'Entités Inter-Sources & Tracking Unifié** (`src/entity_bridge.py`) : liaison directe des joueurs d'un match StatsBomb vers leur profil Wyscout Per-90 et intégration des 20 matchs broadcast SkillCorner (10 FPS) au sein du même référentiel `120 × 80`.

---

## 🏗️ Architecture Modulaire du Dépôt

```text
Football_Tactical_AI/
│
├── app.py                          # Application principale Streamlit (Dark Stadium Pro + Studio Vidéo IA)
├── skillcorner_dashboard.py        # Application dédiée au tracking broadcast SkillCorner (20 matchs, 10 FPS)
├── Lancer_Dashboard.cmd            # Lanceur rapide du Tactical Hub Streamlit (Port 8501)
├── Lancer_API_FastAPI.cmd          # Lanceur rapide du serveur REST FastAPI (Port 8000)
├── Lancer_SkillCorner.cmd          # Lanceur rapide du dashboard SkillCorner (Port 8502)
│
├── api/                            # Backend RESTful FastAPI & schémas Pydantic v2
│   ├── main.py                     # 14 routes REST (Santé, Matchs, Scouting, Prédictions xG/xT, Watchlist CRUD, PDF)
│   └── schemas.py                  # Contrats de validation Pydantic v2 & exemples OpenAPI
│
├── src/                            # Moteur analytique, IA et Computer Vision
│   ├── data_loader.py              # Ingestion StatsBomb & normalisation tabulaire
│   ├── features.py                 # Variables géométriques (distance euclidienne, angle Al-Kashi)
│   ├── features_360.py             # Extraction du cône de tir et pression défensive StatsBomb 360
│   ├── models_xg.py                # Pipelines supervisés linéaires calibrés Expected Goals (xG)
│   ├── models_gbdt.py              # Gradient Boosting non-linéaire monotone (HistGBDT) & Shapley Exact (2^M)
│   ├── models_xt.py                # Chaîne de Markov spatiale Expected Threat (grille 12×8)
│   ├── explainability.py           # SHAP exact additif (log-odds calibrés xG & affinité KMeans)
│   ├── scouting.py                 # Profilage Wyscout, clustering KMeans & similarité cosinus
│   ├── scouting_per90.py           # Minutes officielles Per-90, Z-scores intra-ligue, 7 Rôles & Radar Centiles
│   ├── entity_bridge.py            # Pont inter-sources (StatsBomb ↔ Wyscout) & adaptateur SkillCorner 120×80
│   ├── spatial.py                  # Voronoï borné, Pitch Control Dynamique (vitesses) & EPV Contextuel
│   ├── tactical_autopsy.py         # Schémas Starting XI / Tactical Shift & Autopsie des buts (-15s)
│   ├── tactical_simulation.py      # Moteur d'inférence partagé « What-If » (Streamlit ↔ FastAPI)
│   ├── video_pipeline.py           # Pipeline GPU YOLOv8 + ByteTrack + Homographie 29 points + H.264
│   ├── video_tracking.py           # Radar 2D HTML5, Pitch Control vidéo, télémétrie CV & parallaxe 3D (z>0)
│   ├── skillcorner_loader.py       # Indexation binaire JSONL & lecteur SkillCorner 10 FPS
│   ├── pdf_export.py               # Générateur vectoriel de fiches tactiques PDF A4 (1 page)
│   ├── artifacts.py                # Contrôle d'intégrité cryptographique SHA-256 des rapports/modèles
│   └── ui_theme.py                 # Thème CSS Dark Stadium Pro & blasons vectoriels SVG hors-ligne
│
├── scripts/                        # Pipelines reproductibles d'entraînement, d'import et d'audit
├── tests/                          # Suite de tests unitaires et d'intégration (pytest)
├── postman/                        # Collection Postman prête à l'emploi (6 dossiers REST)
├── notebooks/                      # Notebooks d'exploration xG et pipeline vidéo Colab
├── reports/                        # Métriques vérifiées, grilles xT et rapports de transfert
└── docs/                           # Guides d'installation, d'API REST et de méthodologie
```

---

## 🚀 Guide de Démarrage Rapide

### 1. Préparer l'environnement Python
```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```
*(Pour télécharger ou vérifier les jeux de données ouverts ignorés par Git, consulter [`docs/installation_equipe.md`](docs/installation_equipe.md) et exécuter `.\venv\Scripts\python.exe -m scripts.setup_project --download-data`.)*

### 2. Lancer le Tactical Hub Streamlit (Port `8501`)
Double-cliquer sur **`Lancer_Dashboard.cmd`** ou exécuter :
```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

### 3. Lancer le Serveur API REST FastAPI (Port `8000`)
Double-cliquer sur **`Lancer_API_FastAPI.cmd`** ou exécuter :
```powershell
.\venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```
- **Portail d'accueil :** http://127.0.0.1:8000/
- **Swagger UI interactif :** http://127.0.0.1:8000/docs
- **Collection Postman :** importer [`postman/Football_Tactical_AI.postman_collection.json`](postman/Football_Tactical_AI.postman_collection.json) (voir [`docs/guide_api_postman.md`](docs/guide_api_postman.md)).

### 4. Lancer le Dashboard Tracking SkillCorner (Port `8502`)
Double-cliquer sur **`Lancer_SkillCorner.cmd`** ou exécuter :
```powershell
.\venv\Scripts\python.exe -m streamlit run skillcorner_dashboard.py --server.port 8502
```

### 5. Exécuter la Suite Complète de Tests & Vérifications
```powershell
.\venv\Scripts\python.exe -m pytest -q
.\venv\Scripts\python.exe -m scripts.verify_project
.\venv\Scripts\python.exe -m scripts.check_dashboard
.\venv\Scripts\python.exe -m scripts.check_wc2022_dashboard
.\venv\Scripts\python.exe -m scripts.check_season_dashboard
```

---

## 📚 Provenance des Données Ouvertes
- **StatsBomb Open Data (Hudl)** — Événements et captures spatiales `StatsBomb 360` du Mondial 2022 (64 matchs) et événements de Premier League 2015/16 (380 matchs).
- **Wyscout Public Dataset (Pappalardo et al., *Scientific Data*, Figshare)** — 3 071 395 événements sur les 5 grands championnats européens (saison 2017/18).
- **Metrica Sports Sample Data** — Données de tracking optique à 25 FPS synchronisées.
- **SkillCorner Open Data (SkillCorner / PySport)** — 20 rencontres d'A-League 2024/25 avec tracking extrapolé à 10 FPS et phases de jeu.
