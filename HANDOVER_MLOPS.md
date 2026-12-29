# HANDOVER MLOps — Football Tactical AI

## État de reprise prioritaire — 29 décembre 2026, préparation de l'étape 6

**Étape 6 CI/CD et Docker : PARTIAL, préparation locale terminée ; aucun workflow ou build Docker réel validé.** Lire [le rapport d'audit](reports/mlops_step06_cicd_docker_report.md) et [le guide opérationnel](docs/mlops_step06_cicd_docker.md). Le workflow [.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml) possède les six jobs demandés, avec gates bloquants et sans publication d'image. Cette section prime sur l'historique des étapes 1–5 ci-dessous.

- **Reproductibilité :** `origin/main` est encore au commit initial `18cd301` et ne contient pas les travaux non commis des étapes 2–6. Le worktree Sonar isolé reste à `d1ff81a`; les nouveaux fichiers de l'étape 6 sont dans le workspace et **aucun commit/push n'a été fait**. Un clone neuf doit recevoir le changement complet, et pas seulement le YAML. Le champion historique exact a été copié, sans toucher à l'original, sous `artifacts/champion_wc2022_v1/` afin de retirer la dépendance des tests au dossier ignoré `tmp/step02/`.
- **Contrôles locaux Stage6 :** **200 tests réussis, 11 ignorés, 0 échec** avec XML de couverture/JUnit sous `tmp/step06/` ; `pip check`, Ruff et Black PASS (103 fichiers), 28 tests ciblés champion puis 9 tests du vérificateur CI PASS, YAML valide avec six jobs et dépendances. **16/16 artefacts historiques intacts**, modèle champion copié au même SHA-256. Les seuils ML, Sonar et JMeter sont inchangés.
- **Docker et GitHub :** Docker CLI 29.9.3 présent, moteur indisponible (`docker_engine` absent) ; `com.docker.service` est arrêté et le démarrage a échoué (`Cannot open ... service`). **Aucun build local ni run GitHub Actions**. Le dépôt GitHub est public ; Mehdi a `push=true`, `admin=false`, la liste des secrets Actions contient 0 entrée et la lecture de la politique Actions renvoie HTTP 403. Le propriétaire devra confirmer la politique et ajouter `SONAR_TOKEN` de façon sécurisée si Mehdi ne peut pas le faire dans l'interface. Aucun token n'est affiché ou inscrit dans Git.
- **À faire après autorisation de Mehdi/Saad :** revue de tous les changements et de la publication éventuelle du binaire champion dans le dépôt public ; dépôt du changement complet via branche/PR, configuration du secret et des permissions Actions, premier run sur `main`, correction de tout échec Linux/Sonar/MLflow/JMeter/Docker sans abaisser les gates. Ne pas déclarer l'image ou le pipeline validés avant le run réel. Aucun déploiement public ni push d'image n'est prévu.

---

## Archive — clôture de l'étape 5

**Étape 5 : PASS ; GO pour préparer l'étape 6.** Lire [l'audit final](reports/mlops_step05_final_audit.md), [le rapport JMeter](reports/mlops_step05_jmeter_report.md) et les [preuves](reports/mlops_step05_evidence/). Cette section est un historique des résultats de l'étape 5.

- Plan `performance/test.jmx` inchangé : JMeter 5.6.3, 20 utilisateurs, ramp-up 5 s, 10 itérations ; 20 connexions JWT, 200 xG `mlflow_champion`, 200 xT `wc_2022`. Trois runs finaux avec **420/420 requêtes**, 0 % d'erreur : xG/xT P95 **421,9/289,35 ms**, **364,9/158,95 ms**, puis **275,65/137,0 ms** après la correction finale. Chacun a conservé **400 prédictions SQLite** ; les anciens rapports HTML/JTL sont intacts.
- Configuration mesurée : deux workers Uvicorn préchargés, threads numériques à 1, SQLite WAL opt-in et `synchronous=FULL`, cache d'estimateur avec vérification SHA-256 à chaque requête, **fond SHAP 32 uniquement pour le champion**. Les GBDT historiques conservent leur fond 64 ; la comparaison sur 16 tirs calibration/test par modèle montre des probabilités et une additivité identiques, mais des contributions parfois différentes. Les modèles historiques ne sont donc pas affectés par le nouveau budget.
- Gate JMeter `performance/check_results.py` : effectifs fixes 20/200/200/420, P95 ≤ 500 ms pour xG et xT, erreurs ≤ 1 %. **15 tests** positifs/négatifs passent ; le gate retourne 0 sur les runs PASS et 1 sur un run réel FAIL. Le scénario et les seuils n'ont pas été modifiés.
- Python : `pip check`, Ruff et Black PASS ; **191 tests réussis, 11 ignorés, 0 échec**. `coverage.xml` et `pytest-report.xml` finaux sont disponibles ; couverture API **94,73 %** lignes, globale **54,14 %** lignes. Les tests ignorés correspondent aux corpus bruts absents et à `cv2` ; ils ne sont pas comptés comme réussis.
- SonarQube Cloud Free : projet `mehdi77-dev_football-tactical-ai`, baseline historique `18cd301`, Sonar Way inchangé. Le premier scan Stage5 a bloqué à 79,0824 % de couverture du nouveau code. Le scan final du même commit avec le XML exact donne **Quality Gate PASS**, **80,8584 %** de couverture du nouveau code, **0 nouvelle anomalie**, **0 %** de duplication, ratings **A/A/A**, hotspots revus **100 %**. Task `AaLDkCO3GaXeFWH4PXJq`, analyse `ac4a9c72-f159-4ac1-b533-7d0da6260993`.
- Préservation : **16/16 artefacts historiques et MLflow inchangés** ; 33/33 fichiers JMeter du manifeste inchangés. `main` reste au commit historique ; seul le worktree Sonar isolé porte le commit local `d1ff81a7b130309baa6950a7e72acf34af1c8145`. **Aucun push, aucun commit sur main.** Le token Cloud reste chiffré sous `tmp/step04/` et ne doit jamais être affiché ou versionné.
- L'étape 6 a ensuite préparé GitHub Actions et Docker à partir de ce code, sans exécuter le workflow ni construire l'image. Le PASS local de l'étape 5 n'autorise toujours pas un déploiement public. La baseline Sonar et tous les seuils doivent être conservés lors du premier run distant.

---

**Destinataire :** Mehdi El Meskini (`Mehdi77-dev`) — Responsable Déploiement & MLOps (5IIR IADATA)  
**Repository GitHub :** https://github.com/saadid10/Football_Tactical_AI  
**Branche de travail :** `main` (accès collaborateur `write` déjà configuré pour `Mehdi77-dev`)  
**Version API :** `3.0.0` (FastAPI + SQLite + JWT HS256 RBAC)  
**Dernière vérification Python locale :** 29 décembre 2026 (`200 passed`, `11 skipped`, Ruff/Black PASS). **Dernières validations réelles Sonar/JMeter :** étape 5 PASS ; aucun nouveau run distant à l'étape 6.

---

## 1. Présentation générale du projet

**Football Tactical AI** est une plateforme complète d'analyse tactique du football combinant Machine Learning supervisé, explicabilité locale (SHAP), modélisation markovienne spatiale (Expected Threat), clustering de scouting et vision par ordinateur GPU. Elle expose un moteur d'inférence mutualisé (`src/tactical_simulation.py`) consommé simultanément par :
- Une **API REST FastAPI (`api/main.py`, v3.0.0)** avec persistance **SQLite**, authentification **JWT Bearer (HS256)**, contrôle de rôles **RBAC (`admin` / `analyst`)**, validation **Pydantic v2**, documentation **Swagger `/docs`** et collection **Postman (8 dossiers, 23 requêtes)**.
- Un **Tableau de bord interactif Streamlit (`app.py`)** « Dark Stadium Pro » en 5 onglets + **Studio Vidéo Tactique GPU** + export PDF vectoriel.

---

## 2. Problématique et objectifs

- **Problématique :** Transformer des modèles d'analyse tactique (xG calibré, xG + 360, GBDT monotone, xT 12×8, Scouting KMeans/Cosinus, Tracking vidéo) en une **application intelligente industrialisable**, reproductible, sécurisée, testable en CI/CD et observable en production.
- **Objectifs pour l'intégration MLOps :** Permettre à Mehdi d'intégrer de manière totalement autonome le pipeline complet : **GitHub Actions → Ruff / Black / Pytest → MLflow (tracking, registry, seuils de validation) → SonarQube → Docker → Déploiement Cloud → Apache JMeter → Prometheus & Grafana (monitoring & alertes)**.

---

## 3. Architecture technique

Architecture **Client–Serveur découplée en 4 couches (API-Centric)** :
1. **Présentation / Clients :** Streamlit (`app.py`), Swagger UI (`/docs`), Postman (`postman/Football_Tactical_AI.postman_collection.json`), futurs tests JMeter / clients externes.
2. **Service Web REST (`api/`) :** `api/main.py` (19 endpoints, 8 routeurs, CORS), `api/schemas.py` (contrats Pydantic v2 → HTTP `422`), `api/auth.py` (JWT HS256 + `Depends` RBAC → `401`/`403`), `api/database.py` (SQLite ACID + PBKDF2-SHA256).
3. **Moteur Métier & IA (`src/`) :** `src/tactical_simulation.py` (façade unifiée d'inférence), `src/models_xg.py`, `src/models_gbdt.py`, `src/features.py`, `src/features_360.py`, `src/explainability.py`, `src/models_xt.py`, `src/scouting.py`, `src/tactical_autopsy.py`, `src/video_pipeline.py`, `src/pdf_export.py`.
4. **Persistance & Artefacts :** SQLite (`data/football_ai.db` pour `users`, `watchlist`, `prediction_logs`), modèles `.joblib` versionnés dans `models/` (total 360 Ko), métriques & grilles dans `reports/`, corpus bruts téléchargeables à la demande hors Git.

---

## 4. Arborescence commentée

```text
Football_Tactical_AI/
├── api/                         # Backend REST FastAPI v3.0.0
│   ├── main.py                  # 19 endpoints REST (santé, modèles, matchs, scouting, predict, watchlist, auth, history, PDF)
│   ├── schemas.py               # Contrats Pydantic v2 (validation stricte 0<=x<=120, 422)
│   ├── auth.py                  # JWT HS256 (RFC 7519) + RBAC (admin / analyst)
│   └── database.py              # Persistance SQLite (users, watchlist, prediction_logs) + PBKDF2-SHA256
├── src/                         # Moteur IA, features, explicabilité, visuels & vidéo
│   ├── tactical_simulation.py   # Point d'entrée mutualisé API <-> Streamlit (xG+SHAP, xT, Scouting)
│   ├── models_xg.py             # Modèle xG Logistique + calibration sigmoïde
│   ├── models_gbdt.py           # HistGradientBoostingClassifier à contraintes monotones
│   ├── explainability.py        # Contributions SHAP locales (log-odds & odds multipliers)
│   ├── models_xt.py             # Chaîne de Markov Expected Threat 12x8
│   ├── scouting.py              # KMeans + similarité Cosinus (Wyscout)
│   ├── tactical_autopsy.py      # Formations, Tactical Shifts et Autopsie des Buts
│   ├── video_pipeline.py        # Pipeline CV GPU (Soccana 29-KP 7-DOF + ByteTrack + Viterbi ballon)
│   ├── pdf_export.py            # Export PDF vectoriel 1 page (match & joueur)
│   └── ui_theme.py              # Thème Dark Stadium Pro + drapeaux/écussons SVG hors-ligne
├── models/                      # 7 modèles scikit-learn .joblib versionnés (360 Ko total) ; .pt ignorés (auto-download)
├── reports/                     # Évaluations JSON, grilles xT, profils scouting, manifestes MLOps
│   ├── mlops_readiness_audit.md # Rapport d'audit technique MLOps
│   └── mlops_artifacts_manifest.json # Empreintes SHA-256 & URLs de tous les artefacts
├── scripts/                     # Pipelines reproductibles (setup, import, entraînement, évaluation, QA)
├── tests/                       # Suite automatisée Pytest (70 tests : API, JWT/RBAC, SQLite, IA, Vidéo)
├── postman/                     # Collection Postman v2.1 (8 dossiers, 23 requêtes)
├── docs/                        # Manifeste data_sources.json, guides installation/API
├── app.py                       # Frontend analytique Streamlit
├── requirements.txt             # Environnement complet (API + Streamlit + CV PyTorch/YOLO)
├── requirements-api.txt         # Environnement léger API / Docker / CI CPU (sans PyTorch ni Streamlit)
├── requirements-dev.txt         # Outils CI/MLOps (ruff, black, pytest, mlflow, prometheus-fastapi-instrumentator)
├── pyproject.toml               # Configuration Ruff, Black et Pytest
├── .env.example                 # Modèle de variables d'environnement (sans secrets)
└── HANDOVER_MLOPS.md            # Ce guide de reprise
```

---

## 5. Technologies et versions

- **Langage :** Python `3.12+` recommandé pour CI/Docker (développé et testé localement sur Python `3.14.3` Windows 64-bit).
- **API & Validation :** `fastapi` (`0.162.0` local / `>=0.115` API), `uvicorn` (`0.54.0`), `pydantic` (`2.14.3`), `httpx` (`0.28.1`).
- **ML & Data :** `scikit-learn==1.9.1`, `numpy==2.5.4`, `pandas==3.1.0`, `scipy==1.18.1`, `joblib==1.6.0`, `matplotlib==3.11.2`, `mplsoccer==1.8.1`.
- **Dashboard :** `streamlit==1.66.1`, `altair==6.3.0`.
- **Vision par ordinateur (optionnelle, hors API REST) :** `torch>=2.2.0` (`2.14.1+cu126` local), `ultralytics==8.4.235`, `opencv-python-headless==5.1.0.95`, `imageio-ffmpeg==0.8.2`, `lap==0.5.14`.
- **Tests :** `pytest==9.2.0` (`70 passed`).

> **Attention compatibilité `joblib` / `scikit-learn` :** Les 7 fichiers `models/*.joblib` ont été sérialisés avec `scikit-learn 1.9.1`. En CI/Docker, utiliser `scikit-learn>=1.6,<2` (idéalement `1.9.1` si Python 3.12–3.14) ou ré-entraîner en 10 s via les scripts de `scripts/`.

---

## 6. Installation de l'environnement

### Option A — Mode léger API / Docker / CI (recommandé pour MLOps — < 1 min, ~350 Mo)
```powershell
git clone https://github.com/saadid10/Football_Tactical_AI.git
cd Football_Tactical_AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements-api.txt
```
Pour ajouter les outils qualité & MLOps (`ruff`, `black`, `mlflow`, `prometheus-fastapi-instrumentator`) :
```powershell
pip install -r requirements-dev.txt
```

### Option B — Mode complet (API + Dashboard Streamlit + Studio Vidéo GPU)
```powershell
pip install -r requirements.txt
```
*(Si Mehdi souhaite tester le Studio Vidéo sur son GPU GTX 1650 Ti 4 Go VRAM, installer PyTorch CUDA 12.x : `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`.)*

---

## 7. Téléchargement et préparation des données

**Important :** L'API REST (`/health`, `/models`, `/predict/xg`, `/predict/xt`, `/players/search`, `/players/{id}/similar`, `/auth/*`, `/watchlist`, `/history`) et les **70 tests `pytest`** fonctionnent **immédiatement après `git clone`** sans télécharger les datasets bruts (les modèles `.joblib`, les grilles `xT` et `reports/scouting_profiles.csv` sont versionnés).

Pour reconstruire ou ré-entraîner depuis les sources brutes publiques (aucun compte personnel requis) :

| Dataset | Provenance & Licence | URL officielle | Taille approx. | Chemin attendu | Script d'import automatisé |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **StatsBomb Prototype (10 matchs WC 2022)** | StatsBomb Open Data (non-commercial) | `https://github.com/hudl/open-data` | ~31,6 Mo | `open-data/data/` | `python -m scripts.setup_project --download-data` |
| **StatsBomb WC 2022 complet (64 matchs + 360)** | StatsBomb Open Data | `https://github.com/hudl/open-data` | ~220 Mo | `data/corpora/wc_2022/` | `python -m scripts.import_statsbomb_wc2022` |
| **StatsBomb Premier League 2015/16 (380 matchs)** | StatsBomb Open Data | `https://github.com/hudl/open-data` | ~1,1 Go | `data/corpora/epl_2015_16/` | `python -m scripts.import_statsbomb_season` |
| **Wyscout 5 ligues européennes (2017/18)** | Figshare / Nature Scientific Data (CC-BY) | `https://figshare.com/collections/Soccer_match_event_dataset/4415000` | ~260 Mo | `wyscout_data/` | `python -m scripts.setup_project --download-data` |
| **Metrica Sports Sample Tracking (Games 1–2)** | Metrica Sports Open Data | `https://github.com/metrica-sports/sample-data` | ~125 Mo | `sample-data/data/` | `python -m scripts.setup_project --download-data` |

Vérification d'intégrité SHA-256 des sources du prototype :
```powershell
python -m scripts.setup_project --check-only
```

---

## 8. Commandes d'entraînement (100 % CPU, reproductibles, `seed=42`)

Tous les modèles tabulaires/spatiaux s'entraînent sur **CPU en quelques secondes (< 2 Go RAM)** — aucun GPU requis et 100 % compatibles GitHub Actions :

| Pipeline | Commande CLI | Entrée requise | Sorties générées |
| :--- | :--- | :--- | :--- |
| **xG Prototype (10 matchs)** | `python -m scripts.evaluate_xg` | `open-data/` | `models/xg_baseline.joblib`, `reports/xg_evaluation.json` |
| **xG Mondial 2022 + 360 (Modèle principal)** | `python -m scripts.evaluate_wc2022` | `data/corpora/wc_2022/` | `models/wc_2022_xg_360_sigmoid.joblib`, `models/wc_2022_xg_baseline_sigmoid.joblib`, `reports/wc_2022/*` |
| **xG Premier League 2015/16 (380 matchs)** | `python -m scripts.evaluate_season` | `data/corpora/epl_2015_16/` | `models/epl_2015_16_xg_sigmoid.joblib`, `reports/epl_2015_16/*` |
| **xG GBDT Monotone (WC 2022 & EPL)** | `python -m scripts.train_xg_gbdt_monotone` | `reports/wc_2022/shots_features_360.csv`, `reports/epl_2015_16/shots_features.csv` | `models/wc_2022_xg_360_gbdt.joblib`, `models/epl_2015_16_xg_gbdt.joblib`, `reports/*/xg_gbdt_benchmark.json` |
| **Expected Threat (xT 12×8)** | `python -m scripts.train_xt` | `open-data/` | `reports/xt_model.json`, `reports/xt_heatmap.png` |
| **Scouting KMeans + Cosinus** | `python -m scripts.build_scouting` | `wyscout_data/` | `models/scouting_style.joblib`, `reports/scouting_profiles.csv`, `reports/scouting_model.json` |

> **Astuce CI rapide :** `python -m scripts.train_xg_gbdt_monotone` utilise directement les CSV déjà versionnés dans `reports/wc_2022/shots_features_360.csv` et `reports/epl_2015_16/shots_features.csv` ! Il peut donc s'exécuter dans **GitHub Actions en ~5 secondes sans aucun téléchargement externe**.

---

## 9. Commandes d'évaluation et de validation

```powershell
# Suite complète Pytest (70 tests unitaires + intégration API/JWT/SQLite/IA/Vidéo)
# Sur un clone vierge sans corpus bruts (ex. GitHub Actions CI), les tests dépendants
# des JSON StatsBomb/Wyscout sont automatiquement skippés (code de sortie 0).
python -m pytest -q

# Note clone vierge (sans --download-data) :
# - 6 modèles IA sont immédiatement actifs dans FastAPI (/health, /models, /predict/xg, /predict/xt, /auth/*, /watchlist, /history).
# - Le 7e modèle (scouting /players/*) et les endpoints /matches/{id} s'activent après `python -m scripts.setup_project --download-data`
#   (par sécurité anti-altération SHA-256 sur wyscout_data/).

# Évaluation du transfert inter-compétitions (EPL -> WC 2022)
python -m scripts.evaluate_cross_competition

# Vérifications de non-régression Dashboard (si Streamlit + corpus installés)
python -m scripts.check_dashboard
python -m scripts.check_wc2022_dashboard
python -m scripts.check_season_dashboard
```

---

## 10. Commandes d'inférence

Inférence directe en Python (sans démarrer de serveur) :
```powershell
python -c "from src.tactical_simulation import simulate_shot_xg; r = simulate_shot_xg(x=108.0, y=40.0, is_header=False, is_penalty=False, model_key='wc_2022_360', defenders_in_cone=1, nearest_defender_dist=2.4, opponents_within_3m=1, gk_in_cone=True, gk_dist_to_goal=2.2); print('xG:', round(r['xg_probability'], 4), 'SHAP factors:', len(r['shap_factors']))"
```

---

## 11. Emplacement des modèles

Inventaire complet avec SHA-256 dans [`reports/mlops_artifacts_manifest.json`](reports/mlops_artifacts_manifest.json) :

| Fichier | Tâche & Architecture | Taille | Distribution |
| :--- | :--- | :---: | :--- |
| `models/wc_2022_xg_360_sigmoid.joblib` | **Modèle principal retenu** — xG + 360 (`LogisticRegression` + `CalibratedClassifierCV` sigmoïde) | 3,2 Ko | Versionné dans Git |
| `models/wc_2022_xg_baseline_sigmoid.joblib` | xG géométrique WC 2022 calibré | 2,5 Ko | Versionné dans Git |
| `models/wc_2022_xg_360_gbdt.joblib` | xG + 360 non linéaire (`HistGradientBoostingClassifier` monotone) | 153,5 Ko | Versionné dans Git |
| `models/epl_2015_16_xg_sigmoid.joblib` | xG géométrique EPL 380 matchs calibré | 2,5 Ko | Versionné dans Git |
| `models/epl_2015_16_xg_gbdt.joblib` | xG EPL (`HistGradientBoostingClassifier` monotone) | 187,9 Ko | Versionné dans Git |
| `models/xg_baseline.joblib` | xG prototype 10 matchs (`LogisticRegression`) | 1,2 Ko | Versionné dans Git |
| `models/scouting_style.joblib` | Scouting Wyscout (`StandardScaler` + `KMeans`) | 9,4 Ko | Versionné dans Git |
| `models/soccana_pitch_keypoints.pt` | Détection 29 points terrain (YOLOv11-Pose, optionnel vidéo) | 81,73 Mo | Auto-download HuggingFace |
| `models/soccana_det.pt` | Détection Joueur/Ballon/Arbitre (optionnel vidéo) | 5,39 Mo | Auto-download HuggingFace |
| `models/yolov8m.pt` | Détecteur fallback personnes (optionnel vidéo) | 49,72 Mo | Auto-download Ultralytics |

---

## 12. Procédure de récupération des poids

- **Modèles tabulaires/API (`*.joblib`) :** Déjà présents dans `models/` dès le `git clone` (total 360 Ko).
- **Modèles Vision par Ordinateur (`*.pt`, optionnels) :** Non stockés dans Git (trop volumineux) ; téléchargés automatiquement au premier usage par `src/video_pipeline.py` depuis des URL publiques HuggingFace et GitHub Releases (aucun token requis) :
  - `soccana_pitch_keypoints.pt` : `https://huggingface.co/Adit-jain/Soccana_Keypoint/resolve/main/Model/weights/best.pt`
  - `soccana_det.pt` : `https://huggingface.co/Adit-jain/soccana/resolve/main/Model/weights/best.pt`
  - `yolov8m.pt` : `https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m.pt`

---

## 13. Métriques et résultats réels (partitions de test chronologiques réservées)

| Modèle | Corpus (Split chronologique) | ROC-AUC | Brier Score | Log-Loss | Latence API mesurée |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`wc_2022_xg_360` (Logistique + 360, retenu)** | WC 2022 (40 train / 11 cal / 13 test · 311 tirs test) | **0,8188** | **0,0841** (brut) / **0,0913** (sig.) | **0,2952** (brut) / **0,3080** (sig.) | **~80 ms** (cold + log SQLite) |
| `wc_2022_xg_360_gbdt` (GBDT Monotone) | WC 2022 (311 tirs test) | 0,8041 | 0,0861 | 0,3079 | ~78 ms |
| `wc_2022_xg_baseline` (Sans 360) | WC 2022 (311 tirs test) | 0,8201 | 0,0856 | 0,2945 | ~50 ms |
| `epl_2015_16_xg_sigmoid` (Logistique calibrée) | EPL 2015/16 (240 train / 60 cal / 80 test · 2 053 tirs test) | **0,7675** | **0,0859** | **0,2975** | ~45 ms |
| `epl_2015_16_xg_gbdt` (GBDT Monotone) | EPL 2015/16 (2 053 tirs test) | 0,7614 | 0,0861 | 0,2995 | ~60 ms |
| Référence constante (prévalence) | WC 2022 / EPL 2015/16 | 0,5000 | 0,1149 / 0,0974 | 0,3919 / 0,3455 | — |

**Justification du modèle principal retenu (`wc_2022_xg_360_sigmoid.joblib`) :** Meilleur compromis discrimination (ROC-AUC 0,8188 vs 0,8041 pour le GBDT sur WC 2022), calibration probabiliste, taille minuscule (3,2 Ko), inférence CPU quasi instantanée et explicabilité SHAP linéaire exacte enrichie par les 5 variables spatiales 360°.

---

## 14. Exemples d'utilisation du modèle (requêtes `curl` / JSON)

```bash
# 1. Authentification JWT (comptes démo créés automatiquement dans SQLite : admin/admin123 ou analyst/analyst123)
curl -X POST http://127.0.0.1:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "admin123"}'

# 2. Prédiction xG + 360 + SHAP
curl -X POST http://127.0.0.1:8000/predict/xg \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <ACCESS_TOKEN>" \
  -d '{"x": 108.0, "y": 40.0, "is_header": false, "is_penalty": false, "model_key": "wc_2022_360", "defenders_in_cone": 1, "nearest_defender_dist": 2.4, "opponents_within_3m": 1, "gk_in_cone": true, "gk_dist_to_goal": 2.2}'

# 3. Prédiction Expected Threat (xT)
curl -X POST http://127.0.0.1:8000/predict/xt \
  -H "Content-Type: application/json" \
  -d '{"start_x": 72.0, "start_y": 24.0, "end_x": 104.0, "end_y": 38.0, "action_type": "Pass", "corpus_key": "wc_2022"}'

# 4. Recherche joueur sans accents (Scouting)
curl "http://127.0.0.1:8000/players/search?q=Mbappe"
```

---

## 15. Démarrage du backend et du frontend

```powershell
# Backend FastAPI (API REST + Swagger /docs + ReDoc /redoc)
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Frontend analytique Streamlit (optionnel, nécessite requirements.txt complet)
python -m streamlit run app.py --server.port 8501
```

---

## 16. Documentation des API existantes

Documentation interactive complète disponible sur `http://127.0.0.1:8000/docs` et collection Postman prête dans `postman/Football_Tactical_AI.postman_collection.json` :
- **Système :** `GET /`, `GET /health`, `GET /models`
- **Matchs StatsBomb :** `GET /matches`, `GET /matches/{match_id}`, `GET /reports/match/{match_id}/pdf` *(requiert les JSON StatsBomb locaux pour le détail match)*
- **Scouting Wyscout :** `GET /players/search`, `GET /players/{profile_id}/similar`, `GET /scouting/similar` *(fonctionne hors-ligne dès le clone)*
- **Prédictions IA :** `POST /predict/xg`, `POST /predict/xt` *(fonctionne hors-ligne dès le clone, logué dans SQLite)*
- **Watchlist CRUD (SQLite) :** `GET /watchlist`, `POST /watchlist` (`201`), `DELETE /watchlist/{item_id}`
- **Auth JWT & RBAC :** `POST /auth/login`, `POST /auth/register`, `GET /auth/me` (`401` sans token), `GET /auth/users` (`403` si `analyst`, `200` si `admin`)
- **Historique SQLite :** `GET /history`, `DELETE /history` (réservé `admin`)

---

## 17. Ressources matérielles nécessaires (compatibilité PC Mehdi : 8 Go RAM + GTX 1650 Ti 4 Go VRAM)

| Composant | RAM requise | GPU requis | Compatibilité PC Mehdi (8 Go RAM / GTX 1650 Ti 4 Go) |
| :--- | :---: | :---: | :--- |
| **API FastAPI + Inférence xG/xT/Scouting + Pytest** | ~300–500 Mo | Non (CPU) | **100 % compatible et très rapide** |
| **Entraînement xG / GBDT / xT / Scouting + MLflow** | ~0,8–1,5 Go | Non (CPU) | **100 % compatible** |
| **Docker (API + Prometheus + Grafana + MLflow)** | ~2,5–3,5 Go | Non (CPU) | **Compatible** (fermer les onglets Chrome lourds ; utiliser `requirements-api.txt` dans le Dockerfile pour éviter d'embarquer PyTorch) |
| **Studio Vidéo GPU (`soccana_det` + `29-KP`)** | ~3–4 Go RAM + ~2,5 Go VRAM | Optionnel | **Compatible en `imgsz=640` ou `960`** ; réduire `ball_imgsz` de `1280` à `960` si OOM sur 4 Go VRAM |

---

## 18. Liste des variables d'environnement

Voir [`.env.example`](.env.example) :
- `FOOTBALL_AI_JWT_SECRET` : clé secrète HMAC-SHA256 pour signer les tokens JWT (**à définir obligatoirement en production/cloud** ; valeur de dev par défaut présente uniquement pour le prototypage local).
- `FOOTBALL_AI_DB_PATH` : chemin du fichier SQLite (défaut : `data/football_ai.db`).
- `FOOTBALL_AI_WATCHLIST_PATH` : surcharge rétrocompatible utilisée par d'anciens tests.
- `API_HOST` / `API_PORT` : hôte et port Uvicorn (défaut `0.0.0.0:8000`).
- `MLFLOW_TRACKING_URI` / `MLFLOW_EXPERIMENT_NAME` : prévues pour la phase MLflow.

---

## 19. Recommandations pour l'intégration MLOps (feuille de route Mehdi)

1. **MLflow (Tracking & Model Registry) :**
   - Logger les hyperparamètres (`C`, `max_depth`, `learning_rate`, `max_iter`, `min_samples_leaf`, `l2_regularization`, `seed=42`, `uses_360`), les métriques (`roc_auc`, `brier_score`, `log_loss`, `cv_roc_auc`), et les artefacts (`models/*.joblib`, `xg_calibration.png`, `xg_evaluation.json`).
   - **Seuils de validation automatique recommandés (gates CI/CD) :**
     - Sur WC 2022 + 360 : `roc_auc >= 0.78`, `brier_score <= 0.095`, `log_loss <= 0.320` (marges réalistes par rapport aux scores réels `0.8188 / 0.0841 / 0.2952`).
     - Sur EPL 2015/16 : `roc_auc >= 0.74`, `brier_score <= 0.090`, `log_loss <= 0.310` (scores réels `0.7675 / 0.0859 / 0.2975`).
2. **GitHub Actions CI :**
   - `ruff check api src tests` & `black --check api src tests` (config déjà prête dans `pyproject.toml`).
   - `pytest -q` (70 tests passent en ~10–25 s sur `ubuntu-latest` CPU avec `requirements-api.txt`).
   - Optionnel : smoke-train `python -m scripts.train_xg_gbdt_monotone` + vérification des seuils MLflow.
3. **SonarQube :** Scanner `api/` et `src/` avec rapport de couverture `pytest --cov=api --cov=src --cov-report=xml`.
4. **Docker & Déploiement Cloud (Render / Railway / Fly.io / Azure) :**
   - Base recommandée : `python:3.12-slim` + `pip install --no-cache-dir -r requirements-api.txt` + `CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]`.
   - Exposer le port `8000`, injecter `FOOTBALL_AI_JWT_SECRET` en secret cloud, utiliser `GET /health` comme `HEALTHCHECK`.
5. **Apache JMeter :** Cibler `GET /health`, `POST /auth/login`, `POST /predict/xg` (payload section 14) et `POST /predict/xt` pour mesurer latence P95/P99 et débit RPS.
6. **Prometheus & Grafana :**
   - Ajouter `prometheus-fastapi-instrumentator` dans `api/main.py` (`Instrumentator().instrument(app).expose(app)` → endpoint `/metrics`).
   - Dashboard Grafana : taux de requêtes par endpoint, codes HTTP (`2xx/4xx/5xx`), latence P50/P95 de `/predict/xg`, distribution des probabilités `xG` prédites (drift) et alertes sur taux d'erreurs `5xx > 1%` ou latence `P95 > 500 ms`.

---

## 20. Limitations et problèmes connus

- **Endpoints `/matches/{match_id}` et `/reports/match/{match_id}/pdf` :** Nécessitent les fichiers JSON StatsBomb en local (`python -m scripts.setup_project --download-data` ou `import_statsbomb_wc2022`) ; tous les autres endpoints (`/health`, `/models`, `/predict/xg`, `/predict/xt`, `/players/*`, `/auth/*`, `/watchlist`, `/history`) fonctionnent **sans aucun dataset brut**.
- **SQLite en production multi-workers :** SQLite convient parfaitement pour 1 worker Uvicorn / conteneur unique ; pour un déploiement multi-réplicas cloud, migrer `api/database.py` vers PostgreSQL.
- **Compatibilité `scikit-learn` :** Les `.joblib` versionnés ont été entraînés avec `scikit-learn 1.9.1`. Si Docker utilise une version mineure antérieure de `scikit-learn`, exécuter `python -m scripts.train_xg_gbdt_monotone` ou aligner `scikit-learn==1.9.1`.
- **Archive historique :** `reports/progress_audit_2026_11_23.json` contient un ancien chemin local `C:\Users\saaad` (trace d'audit historique conservée volontairement sans impact fonctionnel).
