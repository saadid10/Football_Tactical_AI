# Rapport d'Audit Technique — Préparation MLOps (`Football Tactical AI`)

**Date de l'audit :** 26 décembre 2026  
**Auditeur :** Ingénieur Senior ML / DevOps / MLOps  
**Cible de reprise :** Mehdi El Meskini (`Mehdi77-dev`)  
**Dépôt GitHub :** `https://github.com/saadid10/Football_Tactical_AI` (branche `main`, visibilité `PUBLIC`, collaborateur `Mehdi77-dev` en accès `write`)

---

## 1. Synthèse exécutive

Le projet **Football Tactical AI (v3.0.0)** est architecturalement sain, modulaire et prêt pour l'intégration d'un pipeline MLOps complet (GitHub Actions, MLflow, Ruff/Black, Pytest, SonarQube, JMeter, Docker, Cloud, Prometheus & Grafana).

Lors de l'audit initial, **4 écarts bloquants ou pénalisants** pour une reprise autonome et CI/CD ont été identifiés et corrigés :
1. **Modèles `.joblib` exclus de Git :** `.gitignore` excluait `models/*.joblib` alors que les 7 modèles scikit-learn ne pèsent que **360 Ko au total**. Sans eux, un clone vierge ou un runner GitHub Actions ne pouvait pas exécuter `POST /predict/xg` ni passer les tests sans télécharger > 600 Mo de données. **Correction :** `.joblib` ré-autorisés dans `.gitignore` et versionnés dans Git ; les poids lourds PyTorch (`*.pt`, 136,8 Mo) restent ignorés et se téléchargent automatiquement depuis HuggingFace / Ultralytics.
2. **Absence de dépendances légères API/Docker/CI :** `requirements.txt` incluait PyTorch, Ultralytics, OpenCV et Streamlit (~3 Go en Docker). **Correction :** création de `requirements-api.txt` (API + ML CPU + Pytest, léger pour Docker et 8 Go RAM) et `requirements-dev.txt` (`ruff`, `black`, `mlflow`, `prometheus-fastapi-instrumentator`).
3. **Absence de configuration centralisée linters/tests & env :** création de `pyproject.toml` (Ruff, Black, Pytest) et `.env.example` (variables `FOOTBALL_AI_JWT_SECRET`, `FOOTBALL_AI_DB_PATH`, `MLFLOW_*`).
4. **Absence de documentation de transfert et manifeste SHA-256 :** création de `HANDOVER_MLOPS.md`, `reports/mlops_readiness_audit.md` et `reports/mlops_artifacts_manifest.json` (24 artefacts tracés avec SHA-256).

---

## 2. Audit de sécurité, secrets et hygiène Git

| Contrôle | Résultat | Détail |
| :--- | :---: | :--- |
| Clés API / Tokens GitHub / Credentials Cloud dans le code | **PASS** | 0 secret trouvé dans l'ensemble des fichiers suivis. |
| Fichiers `.env` ou clés `.pem` / `.key` versionnés | **PASS** | Aucun ; exclus par `.gitignore`. |
| Données personnelles locales (`CVs_Postulations_PFE_2027/`) | **PASS** | Ajouté explicitement à `.gitignore` ; jamais suivi dans Git. |
| Base locale `data/football_ai.db` | **PASS** | Ajouté explicitement à `.gitignore` ; régénérée automatiquement au démarrage de FastAPI. |
| Chemins absolus personnels | **NOTE (mineur)** | 1 seule occurrence dans une archive historique (`reports/progress_audit_2026_11_23.json:4`), aucun impact sur le code exécutable. |
| Secret JWT par défaut (`api/auth.py`) | **ACTION PROD** | Valeur de dev par défaut documentée ; surcharger obligatoirement `FOOTBALL_AI_JWT_SECRET` en production/cloud via `.env` ou GitHub Secrets. |

---

## 3. Audit des modèles AI/ML et performances mesurées

Tous les 7 modèles `.joblib` ont été chargés et vérifiés en conditions réelles (`joblib.load` entre `0,3 ms` et `9,5 ms`), et l'API FastAPI a été benchmarkée via `TestClient` sur une base SQLite isolée :

- **Modèle principal retenu :** `models/wc_2022_xg_360_sigmoid.joblib` (`CalibratedClassifierCV` + `LogisticRegression` + 5 features StatsBomb 360) — **ROC-AUC = 0,8188**, **Brier = 0,0841 (brut) / 0,0913 (sigmoïde)**, **Log-Loss = 0,2952 (brut) / 0,3080 (sigmoïde)** sur 311 tirs de test chronologiques. Latence mesurée `POST /predict/xg` : **79,6 ms** (cold + 9 facteurs SHAP + écriture SQLite).
- **Modèle challenger GBDT :** `models/wc_2022_xg_360_gbdt.joblib` (`HistGradientBoostingClassifier` monotone, 153,5 Ko) — ROC-AUC = `0,8041`, Brier = `0,0861`, Log-Loss = `0,3079`, latence `78,4 ms`.
- **Modèles EPL 2015/16 (380 matchs, sans 360) :** `epl_2015_16_xg_sigmoid.joblib` (ROC-AUC = `0,7675`, Brier = `0,0859`) et `epl_2015_16_xg_gbdt.joblib` (ROC-AUC = `0,7614`, Brier = `0,0861`).
- **Expected Threat (xT 12×8) :** `reports/wc_2022/xt_model.json` et `reports/epl_2015_16/xt_model.json` — latence `POST /predict/xt` : **17,8 ms**.
- **Scouting Wyscout (1 811 joueurs) :** `models/scouting_style.joblib` + `reports/scouting_profiles.csv` — latence `GET /players/search?q=Mbappe` : **29,7 ms**.
- **Suite de tests :** `pytest -q` → **70 passed** (100 %).

---

## 4. Compatibilité matérielle (PC de Mehdi : Windows, 8 Go RAM, GTX 1650 Ti 4 Go VRAM)

- **API FastAPI + Pytest + MLflow + entraînement xG/GBDT/xT/Scouting :** 100 % CPU, empreinte RAM < 1,5 Go → **aucune contrainte**.
- **Docker Compose (API + Prometheus + Grafana + MLflow) :** Compatible sous 8 Go RAM à condition d'utiliser `requirements-api.txt` dans le `Dockerfile` (image légère ~350–450 Mo au lieu de > 4 Go avec PyTorch).
- **Studio Vidéo GPU (optionnel) :** Compatible sur GTX 1650 Ti 4 Go VRAM en `imgsz=640/960` (non requis pour le pipeline MLOps de l'API).

---

## 5. Seuils de validation automatisés recommandés pour MLflow / CI

| Modèle / Corpus | Métrique | Score actuel vérifié | Seuil Gate CI recommandé | Justification |
| :--- | :--- | :---: | :---: | :--- |
| `wc_2022_360` | `roc_auc` | `0.8188` | `>= 0.78` | Marge contre variance d'échantillonnage (IC 95 % bootstrap : `[0.73, 0.88]`) |
| `wc_2022_360` | `brier_score` | `0.0841` | `<= 0.095` | Nettement meilleur que la prévalence constante (`0.1149`) |
| `wc_2022_360` | `log_loss` | `0.2952` | `<= 0.320` | Nettement meilleur que la prévalence constante (`0.3919`) |
| `epl_2015_16` | `roc_auc` | `0.7675` | `>= 0.74` | Stable sur 2 053 tirs test (IC 95 % : `[0.73, 0.79]`) |
| `epl_2015_16` | `brier_score` | `0.0859` | `<= 0.090` | Meilleur que la prévalence constante (`0.0974`) |
