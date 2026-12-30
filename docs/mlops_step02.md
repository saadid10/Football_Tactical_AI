# MLflow local — xG Coupe du monde 2022

> Mise à jour étape 3 : le package validé peut être interrogé localement dans l'API avec `model_key="mlflow_champion"` après configuration explicite du chemin et du SHA-256. Le modèle historique par défaut reste inchangé. Voir [le guide de sécurité API](api_security_step03.md).

Ce pipeline entraîne trois nouveaux candidats CPU sur `reports/wc_2022/shots_features_360.csv`. Il ne remplace aucun des modèles historiques dans `models/` et ne change pas le modèle par défaut de l'API. Son Registry et son alias `champion` sont **expérimentaux et locaux**, sans autorisation de déploiement public. Le bilan exécuté est dans [`../reports/mlops_step02_mlflow_report.md`](../reports/mlops_step02_mlflow_report.md).

## Préparer l'environnement

À la racine du dépôt, dans PowerShell :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-mlops-lock.txt
.\.venv\Scripts\python.exe -m pip check
```

Le lock provient du venv vérifié sous Python 3.11.9. Il épingle notamment MLflow 3.8.3, scikit-learn 1.9.1, numpy 2.4.6, pandas 2.3.3, joblib 1.6.0 et SQLAlchemy 2.0.45. MLflow 3.8.3 exige pandas `<3` ; SQLAlchemy 2.1.10 a empêché le démarrage du serveur lors de l'audit. La version 2.0.45 a démarré et passé `pip check`.

## Lancer le Tracking Server et le Registry

Dans un premier terminal PowerShell, depuis la racine du dépôt :

```powershell
New-Item -ItemType Directory -Force tmp/step02 | Out-Null
$mlopsPath = (Resolve-Path tmp/step02).Path.Replace('\', '/')
.\.venv\Scripts\python.exe -m mlflow server `
  --backend-store-uri "sqlite:///$mlopsPath/mlflow.db" `
  --default-artifact-root "file:///$mlopsPath/artifacts" `
  --no-serve-artifacts `
  --host 127.0.0.1 --port 5000 --workers 1
```

Ouvrir `http://127.0.0.1:5000/`. Pour un autre port libre, remplacer `5000` dans les deux terminaux. Le backend SQLite et les artefacts vivent dans `tmp/step02/`, ignoré par Git. `--no-serve-artifacts` convient ici parce que le client et le serveur utilisent le même disque local ; ne pas exposer ce serveur à un réseau ou à un runner distant. Arrêter le serveur avec Ctrl+C après inspection.

## Entraîner, sélectionner, valider

Dans un second terminal PowerShell :

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
.\.venv\Scripts\python.exe -m scripts.mlops_xg_wc2022
```

Le script vérifie les SHA du dataset, du split et des sept joblib historiques. Il entraîne G4 logistique calibrée, S9 logistique calibrée et S9 GBDT monotone dans de nouveaux dossiers `tmp/step02/runs/<run_id>/`. Les cinq plis `GroupKFold` sont séparés par match. Chaque pli logistique ajuste sa calibration sigmoid sur des matchs internes distincts de ceux utilisés pour l'ajustement de la régression et de ceux du pli de validation. La calibration finale utilise seulement les 11 matchs prévus à cet effet. Le choix du candidat utilise exclusivement le Brier hors pli du train, puis la log-loss, puis l'AUC. Le test historique n'est lu pour calculer des métriques qu'après le choix.

Le gate exige simultanément AUC ≥ 0,78, Brier ≤ 0,095, log-loss ≤ 0,320 sur les 311 tirs test. Un échec rend le code de sortie **2**, écrit un rapport dans `tmp/step02/rejections/` et ne crée ni version Registry ni package validé. Pour vérifier le blocage sans modifier le seuil normal :

```powershell
.\.venv\Scripts\python.exe -m scripts.mlops_xg_wc2022 --gate-max-brier 0.01
$LASTEXITCODE  # attendu : 2 pour cette épreuve contrôlée
```

Le seuil 0,01 est une épreuve négative volontaire, pas un seuil de production. Un nouveau run de formation est effectué ; le champion existant ne doit pas changer. Un run accepté produit exactement `tmp/step02/validated/<run_id>/model.joblib`, `model.sha256`, `model_metadata.json`, `training_metrics.json` et `validation_report.json`. Le fichier `model_metadata.json` donne l'ordre des features et le preprocessing embarqué. Le joblib enregistré dans la saveur MLflow `pyfunc` est le même fichier binaire ; l'export et le téléchargement Registry sont comparés par SHA-256. Le script teste aussi les probabilités dans un second processus Python.

## Retrouver le champion

Avec le serveur toujours démarré et la même variable `MLFLOW_TRACKING_URI` :

```powershell
.\.venv\Scripts\python.exe -c "from mlflow import MlflowClient; v=MlflowClient().get_model_version_by_alias('FootballTacticalXG-WC2022','champion'); print(v.version, v.run_id, v.tags['model_sha256'])"
```

La version est téléchargeable avec `mlflow.artifacts.download_artifacts(artifact_uri='models:/FootballTacticalXG-WC2022/1', dst_path='tmp/step02/download-check')` en remplaçant `1` par la version renvoyée. Vérifier `artifacts/model.joblib` contre le SHA du tag avant usage. L'API existante comprend le modèle gagnant GBDT S9 et ses neuf facteurs d'explication ; l'adoption dans l'API requiert une étape distincte et une revue de sécurité. Le test historique sert seulement de contrôle de non-régression : plusieurs essais sur ce même test ne constituent pas une nouvelle preuve indépendante de généralisation.

## Tests et preuves

```powershell
$env:FOOTBALL_AI_DB_PATH = Join-Path (Resolve-Path tmp/step02).Path 'full_suite.db'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLCONFIGDIR = Join-Path (Resolve-Path tmp/step02).Path 'mpl'
$env:COVERAGE_FILE = Join-Path (Resolve-Path tmp/step02).Path '.coverage'
.\.venv\Scripts\python.exe -m pytest -ra --basetemp=tmp/step02/final_pytest_tmp -o cache_dir=tmp/step02/final_pytest_cache --junitxml=tmp/step02/final_junit.xml --cov=api --cov=src --cov-report=xml:tmp/step02/final_coverage.xml
.\.venv\Scripts\python.exe -m ruff check scripts/mlops_xg_wc2022.py tests/test_mlops_xg_wc2022.py
.\.venv\Scripts\python.exe -m black --check --fast scripts/mlops_xg_wc2022.py tests/test_mlops_xg_wc2022.py
```

Les figures ROC, calibration et distribution sont des artefacts des runs, calculées sur leurs prédictions hors pli ; seul le run sélectionné possède en plus les figures du test. Les captures locales réelles du dashboard, des runs et du Registry sont référencées dans le rapport. Les bases, figures, exports et captures sous `tmp/` ne sont pas versionnés : exporter explicitement les rapports et le package dans les futurs artefacts CI.
