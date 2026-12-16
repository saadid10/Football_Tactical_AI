# Guide API REST FastAPI & Postman — Développement d'Applications Intelligentes

Ce document explique l'architecture **Client–Serveur** ajoutée au projet **Football Tactical AI** pour exposer les modèles d'Intelligence Artificielle (`xG + StatsBomb 360 + SHAP`, `Expected Threat xT`, et `Scouting KMeans / Cosinus`) sous forme de **service web RESTful** avec **FastAPI**, **Pydantic** et **Postman**.

---

## 1. Architecture Découplée (Backend IA vs Clients)

```text
[ Postman / Swagger UI (/docs) ] ──┐
                                   ├── HTTP REST (GET / POST / DELETE, JSON) ──► [ FastAPI : api/main.py ]
[ Streamlit (Simulateur What-If) ] ┘                                                    │
                                                                                        ▼
                                                                           [ Moteur IA : src/ + models/ ]
                                                                           • wc_2022_xg_360_sigmoid.joblib
                                                                           • epl_2015_16_xg_sigmoid.joblib
                                                                           • xt_model.json (grille 12×8)
                                                                           • scouting_style.joblib (KMeans)
```

---

## 2. Démarrer le Serveur API FastAPI

Double-cliquer sur **`Lancer_API_FastAPI.cmd`** ou exécuter dans PowerShell :

```powershell
.\venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

* **Page d'accueil :** http://127.0.0.1:8000/
* **Swagger UI interactif :** http://127.0.0.1:8000/docs
* **ReDoc :** http://127.0.0.1:8000/redoc

---

## 3. Tester dans Postman (Collection prête à l'emploi)

1. Ouvrir **Postman** → cliquer sur **Import**.
2. Sélectionner le fichier : `postman/Football_Tactical_AI.postman_collection.json`.
3. La collection contient **6 dossiers** couvrant l'ensemble des fonctionnalités REST et IA :

| Méthode & Route | Rôle Métier / IA | Codes HTTP démontrés |
| :--- | :--- | :--- |
| `GET /health` & `GET /models` | État du serveur et métriques (`ROC-AUC`, `Brier`) des modèles chargés | `200 OK` |
| `GET /matches?corpus=wc_2022&team=Morocco` | Filtrage des matchs par corpus et équipe (sans sensibilité aux accents) | `200 OK`, `400 Bad Request` |
| `GET /matches/{match_id}` | Bilan tactique complet d'un match (`xG` par équipe, top tirs, top `xT`) | `200 OK`, `404 Not Found` |
| `GET /players/search?q=Mbappe` | Recherche de profils Wyscout avec ou sans accents | `200 OK`, `400 Bad Request` |
| `GET /players/{profile_id}/similar` & `GET /scouting/similar` | Recommandation des joueurs similaires (`KMeans` + `Cosinus` + `SHAP`) | `200 OK`, `404 Not Found` |
| `POST /predict/xg` | Inférence **What-If** d'un tir : `xG`, angle Al-Kashi, impact `360` et facteurs `SHAP` | `200 OK`, `400` (règle métier), `422` (Pydantic) |
| `POST /predict/xt` | Inférence **What-If** d'une passe/conduite sur la grille `Expected Threat` 12×8 | `200 OK`, `400` (déplacement nul), `422` |
| `GET / POST / DELETE /watchlist` | CRUD complet d'enregistrement d'observations tactiques | `200 OK`, `201 Created`, `404 Not Found`, `422` |
| `GET /reports/match/{match_id}/pdf` | Génération vectorielle d'une fiche tactique PDF A4 (1 page) | `200 OK` (`application/pdf`), `404 Not Found` |

---

## 4. Architecture Client ↔ Serveur dans Streamlit

1. Garder le serveur FastAPI ouvert sur le port `8000`.
2. Lancer le dashboard Streamlit (`Lancer_Dashboard.cmd` ou `.\venv\Scripts\python.exe -m streamlit run app.py`).
3. Ouvrir l'onglet **`02 · xG / xT`**, descendre tout en bas et déplier **`🧪 Simulateur Tactique Interactif « What-If »`**.
4. Basculer le bouton radio sur **`Client HTTP → API REST FastAPI (http://127.0.0.1:8000)`** : chaque modification de coordonnée `(x, y)` ou du contexte `360` interroge en direct `POST /predict/xg` et `POST /predict/xt`.
