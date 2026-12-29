# API locale sécurisée — étape 3

L'API conserve les modèles historiques par défaut. Les routes `/predict/xg`, `/predict/xt`, `/watchlist` et `/history` exigent maintenant `Authorization: Bearer <JWT>`. Un analyst ne voit que ses propres observations et prédictions ; un administrateur peut consulter toutes les données et purger l'historique. L'inscription publique, désactivée par défaut, ne crée que des analysts. Une demande de rôle `admin` est refusée avec HTTP 403.

## Démarrer en local avec une base isolée

Dans PowerShell, depuis la racine du dépôt :

```powershell
$env:FOOTBALL_AI_ENV = 'development'
$env:FOOTBALL_AI_DB_PATH = 'tmp/step03/local_api.db'
$env:FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS = '1'
$env:FOOTBALL_AI_ALLOW_PUBLIC_REGISTRATION = '1'
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Les deux comptes de démonstration hérités ne sont créés que si `FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS=1`, avec une base explicitement isolée et hors production. Ne réutilisez jamais cette base pour une exposition publique. Pour un environnement normal, laissez les comptes de démonstration et l'inscription publique désactivés.

Dans Postman, renseignez les variables locales `analyst_username` et `analyst_password` ou `admin_username` et `admin_password`, puis appelez `/auth/login`. La collection stocke le JWT reçu dans `jwt_token` et l'envoie aux routes protégées. Ne partagez pas une collection exportée après connexion si elle contient un jeton actif. Dans Streamlit, collez le jeton dans le champ masqué du simulateur HTTP.

## Initialiser le premier administrateur

Pour une base de production neuve, définissez **avant de lancer l'API** : `FOOTBALL_AI_ENV=production`, `FOOTBALL_AI_DB_PATH` vers une base persistante dédiée, `FOOTBALL_AI_JWT_SECRET` vers un secret aléatoire unique d'au moins 32 octets et `FOOTBALL_AI_CORS_ORIGINS` vers les origines HTTPS exactes. Ne mettez pas le secret dans le dépôt, une commande enregistrée par l'historique du shell ou un log. L'application refuse de démarrer si une valeur manque, si le secret est un exemple statique, si CORS vaut `*`, si les comptes de démonstration sont activés ou si la base contient les comptes de démonstration connus.

Exécutez ensuite `python -m scripts.bootstrap_admin` dans ce même environnement. La commande demande le nom, le nom complet et le mot de passe en saisie masquée ; elle refuse de créer un second administrateur. L'inscription publique peut être activée explicitement avec `FOOTBALL_AI_ALLOW_PUBLIC_REGISTRATION=1`, mais elle reste limitée au rôle analyst et exige un mot de passe d'au moins 12 caractères.

## Champion MLflow local, sur demande

Configurez simultanément :

```powershell
$env:FOOTBALL_AI_CHAMPION_PACKAGE = 'tmp/step02/validated/71ce8d5d115149f3b0e79e29c708c94c'
$env:FOOTBALL_AI_CHAMPION_SHA256 = '1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870'
```

Redémarrez ensuite l'API et appelez `POST /predict/xg` avec `model_key: "mlflow_champion"` et un JWT. L'API compare le SHA-256 externe au fichier, au fichier `.sha256`, aux métadonnées et au rapport de validation. Elle vérifie le gate PASS, l'architecture et l'ordre S9 avant désérialisation. Un package absent ou incompatible renvoie HTTP 503. Le modèle historique par défaut reste `wc_2022_360`. La probabilité HTTP est arrondie à cinq décimales ; la comparaison numérique directe doit tenir compte de cet arrondi. Cette intégration locale n'autorise pas un déploiement public.

Les corpus StatsBomb et Wyscout bruts restent facultatifs : `/matches` et les routes scouting renvoient HTTP 503 si la ressource requise est absente. Le modèle `demo` n'est pas annoncé sans son corpus. Les modèles tabulaires xG et xT locaux restent disponibles.

## Contrôles

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\ruff.exe check api src scripts tests app.py
.\.venv\Scripts\python.exe -m black --check api src scripts tests app.py
.\.venv\Scripts\python.exe -m pytest -rs
.\.venv\Scripts\python.exe -m pytest --cov=api --cov=src --cov-branch --cov-report=xml:coverage.xml --cov-report=html:tmp/step03/htmlcov --junitxml=pytest-report.xml -rs
```

`tests/conftest.py` crée une base temporaire hors des données historiques. Les rapports `coverage.xml` et `pytest-report.xml` sont préparés pour l'étape SonarQube ; aucune analyse SonarQube n'est lancée ici.
