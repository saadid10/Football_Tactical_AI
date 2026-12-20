# 🎤 Script Oral Slide par Slide & Plan de Démo Live — API REST Football Tactical AI (v3.0.0)

**Présentateurs :** Saad-Eddine ID HAISSOUN & Mahdi ELMESKINI (IADATA · 5ème Année)  
**Durée cible :** ~6 min Slides + ~6 min Démo Live

---

## 📑 Script Oral (Ce que tu dis sur chaque slide Canva)

### Slide 1 — Couverture
> « Bonjour Madame/Monsieur. Aujourd'hui nous présentons la version finale **v3.0.0** de l'API REST **Football Tactical AI** : une architecture Client–Serveur construite avec **FastAPI**, **Pydantic v2**, une base relationnelle **SQLite** et une authentification **JWT Bearer avec gestion de rôles RBAC**. »

### Slide 2 — Contexte & Objectifs
> « L'objectif était de sortir nos modèles IA football (xG 360 + SHAP, Expected Threat xT, Scouting) d'un simple script local pour les exposer comme un vrai service web RESTful, découplé, sécurisé, persistant et consommable par n'importe quel client : Postman, Swagger UI ou notre interface Streamlit. »

### Slide 3 — Architecture Client–Serveur en 4 Couches
> « Nous avons structuré le projet en **4 couches indépendantes** pour respecter la séparation des responsabilités :
> 1. Les **clients HTTP** (Postman, Swagger `/docs`, et le Simulateur What-If Streamlit).
> 2. La **couche API (`api/`)** : `main.py` organisé en **8 `APIRouter`** modulaires avec CORS, `schemas.py` pour Pydantic v2, `auth.py` pour JWT/RBAC et `database.py` pour SQLite.
> 3. Le **moteur IA partagé (`src/tactical_simulation.py`)** qui évite toute duplication de code (DRY) entre Streamlit et FastAPI.
> 4. La **persistance (`data/football_ai.db`)** en SQLite + nos corpus JSON et modèles `.joblib`. »

### Slide 4 — Catalogue des 20 Endpoints REST (8 Groupes)
> « L'API expose **20 endpoints** regroupés en 8 modules dans Swagger : Système & Modèles, Matchs StatsBomb, Scouting sans accents, Inférences IA What-If (`xG` & `xT`), Watchlist CRUD SQLite, Export PDF 1 page, Authentification JWT/RBAC et Historique SQLite. »

### Slide 5 — Les 7 Modèles IA Exposés (`/models`)
> « La route `GET /models` expose dynamiquement nos 7 briques IA avec leurs métriques vérifiées : notre modèle phare **`wc_2022_360`** atteint un **ROC-AUC de 0.8188** et un **Brier score de 0.0913** grâce aux 9 features incluant le contexte défensif StatsBomb 360, complété par un `HistGBDT` monotone (ROC-AUC `0.8041`), la grille Markov `xT 12×8` et le Scouting `KMeans + Cosinus` sur 1 867 profils Wyscout. »

### Slide 6 — Inférence IA Temps Réel (`POST /predict/xg` & `/predict/xt`)
> « Sur `POST /predict/xg`, on envoie les coordonnées `(x, y)` d'un tir et son contexte 360 : l'API renvoie la probabilité `xG`, l'angle Al-Kashi, l'impact `delta_360` et l'explication **SHAP** exacte de chaque facteur. Si un champ 360 est omis, il est imputé automatiquement par la médiane d'entraînement et signalé dans `imputed_factors`. »

### Slide 7 — Base de Données Relationnelle SQLite (3 Tables)
> « Pour la persistance, nous utilisons **SQLite** (`data/football_ai.db`) avec **3 tables SQL** :
> - `users` : comptes `admin` et `analyst` avec mots de passe hachés en **PBKDF2-HMAC-SHA256** salé.
> - `watchlist` : stockage CRUD complet (`GET / POST / DELETE /watchlist`) avec traçabilité de l'auteur.
> - `prediction_logs` : chaque appel `/predict/xg` ou `/predict/xt` est automatiquement enregistré et consultable via `GET /history`. »

### Slide 8 — Sécurité : JWT Bearer (Header) & Rôles RBAC
> « Pour la sécurité, `POST /auth/login` génère un **token JWT signé HS256**. Ce token est envoyé **uniquement dans le Header HTTP** (`Authorization: Bearer <token>`), jamais dans le body. Swagger UI intègre directement le cadenas **Authorize**. Côté rôles : un **`analyst`** reçoit **`403 Forbidden`** sur les routes d'administration (`GET /auth/users`, `DELETE /history`), tandis que l'absence de token renvoie **`401 Unauthorized`**. »

### Slide 9 — Validation Pydantic v2 & Codes HTTP RESTful
> « Nous distinguons proprement chaque erreur HTTP : **`422`** est renvoyé automatiquement par Pydantic v2 si les types ou bornes sont invalides (ex: `x=180` hors `[0,120]`), **`400`** sanctionne une incohérence métier football (ex: penalty de la tête), **`401`/`403`** gèrent la sécurité, **`404`** une ressource absente et **`409`** un doublon d'inscription. »

### Slide 10 — Intégration Clients : Streamlit, Postman & Export PDF
> « L'API est exploitée par trois clients : la collection **Postman** (8 dossiers, 23 requêtes avec stockage automatique du `{{jwt_token}}`), le **Dashboard Streamlit** en mode *Client HTTP → FastAPI*, et l'export binaire **PDF A4 1 page** (`GET /reports/match/3857276/pdf`). »

### Slide 11 — Qualité Logicielle & Tests Automatisés (Pytest 8/8)
> « Toute l'API est couverte par **8 tests automatisés Pytest** (`TestClient`) avec une base SQLite temporaire isolée par test (`tmp_path` + `monkeypatch`). Les 8 tests passent au vert en quelques secondes. »

### Slide 12 — Plan de Démo Live
> « Passons maintenant à la démonstration en direct ! »

---

## 🎬 Plan de Démo Live Chronométré (6–7 Minutes)

1. **Démarrer le serveur (0:00 – 0:45)**
   - Double-cliquer `Lancer_API_FastAPI.cmd` (garder le terminal Uvicorn visible !).
   - Ouvrir `http://127.0.0.1:8000/` puis `/docs` (montrer les **8 groupes** et le cadenas 🔒 **Authorize**).
2. **Santé & Modèles (0:45 – 1:15)**
   - Postman Dossier 1 : `GET /health` (`database: "sqlite"`, `auth_scheme: "JWT Bearer"`) + `GET /models` (7 modèles IA).
3. **JWT & RBAC `401` / `403` / `200` (1:15 – 2:30)** *(Moment clé pour la prof !)*
   - Postman Dossier 7 :
     - `GET /auth/me (Sans Token)` → **`401 Unauthorized`**.
     - `POST /auth/login (Analyst)` → récupère automatiquement `{{jwt_token}}`.
     - `GET /auth/me` (Header `Authorization: Bearer {{jwt_token}}`) → **`200 OK`** (`role: "analyst"`).
     - `GET /auth/users [ADMIN ONLY]` → **`403 Forbidden`** !
     - `POST /auth/login (Admin)` → puis relancer `GET /auth/users` → **`200 OK`** (liste des comptes SQLite !).
4. **Inférence IA `xG + 360 + SHAP` + Validation `400` / `422` + Historique SQLite (2:30 – 4:00)**
   - Postman Dossier 4 :
     - `POST /predict/xg` normal → **`200 OK`** (montrer `xg_probability`, `delta_360`, `shap_factors`).
     - `POST /predict/xg` (penalty de la tête) → **`400 Bad Request`**.
     - `POST /predict/xg` (`x=180`) → **`422 Unprocessable Entity`**.
   - Postman Dossier 8 : `GET /history` → **preuve en direct que la prédiction vient d'être enregistrée dans SQLite !**
5. **Watchlist CRUD SQLite & Export PDF (4:00 – 5:00)**
   - Postman Dossier 5 : `POST /watchlist` (`201 Created`) → `GET /watchlist` → `DELETE /watchlist/{id}`.
   - Postman Dossier 6 : `GET /reports/match/3857276/pdf` → fiche tactique PDF Canada 1-2 Maroc.
6. **Effet « WOW » Final : Streamlit ↔ FastAPI + Pytest 8/8 (5:00 – 6:30)**
   - Dans Streamlit (`02 · xG / xT`) → Simulateur What-If → basculer sur **`Client HTTP → API REST FastAPI`** → bouger un slider et montrer `POST /predict/xg 200 OK` défiler en live dans le terminal Uvicorn.
   - Clôturer avec `.\venv\Scripts\python.exe -m pytest tests/test_api_and_whatif.py -v` → **8 passed** ✅ !
