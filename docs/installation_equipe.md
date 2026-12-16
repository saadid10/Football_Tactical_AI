# Installer le projet sur un autre ordinateur

Cette procédure prépare le corpus de démonstration (10 matchs StatsBomb sans 360),
deux matchs de tracking Metrica et les profils Wyscout des cinq championnats 2017/18.
Le dépôt gère également deux corpus complets séparés : le **Mondial 2022 complet
(64 matchs avec StatsBomb 360)** et la **Premier League 2015/16 (380 matchs, sans StatsBomb 360)**.

## 1. Récupérer le code

Installer Git et Python. La version locale vérifiée est Python 3.14.3.
Dans PowerShell, utiliser l'URL du dépôt GitHub transmise par Saad :

```powershell
$projectRepoUrl = Read-Host "Collez l'URL du depot GitHub"
git clone $projectRepoUrl Football_Tactical_AI
cd Football_Tactical_AI
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Un dépôt privé nécessite d'accepter l'invitation et de se connecter à GitHub.
Les commandes utilisent directement le Python de `venv` : aucune modification
de la politique PowerShell n'est nécessaire.

## 2. Préparer les données et les modèles

```powershell
.\venv\Scripts\python.exe -m scripts.setup_project --download-data
```

Ce script télécharge les fichiers manquants depuis les dépôts des fournisseurs
et Figshare, vérifie leurs empreintes SHA-256, puis reconstruit les modèles
manquants. Les gros fichiers de données et les modèles binaires ne passent
pas par Git. Le manifeste est dans `docs/data_sources.json`.
Pour les CSV Metrica, le calcul de l'empreinte normalise uniquement les fins
de ligne Windows/Linux ; les valeurs et les colonnes ne sont pas modifiées.

Le téléchargement comprend notamment l'archive d'événements Wyscout d'environ
77 Mo et quatre fichiers de tracking. Prévoir une connexion et de l'espace disque.
Une empreinte différente provoque un arrêt explicite plutôt qu'une substitution
silencieuse. Si un fournisseur modifie ses fichiers, comparer les versions avant
de mettre le manifeste à jour.

Si les données ont déjà été copiées dans les bons dossiers, vérifier sans réseau :

```powershell
.\venv\Scripts\python.exe -m scripts.setup_project --check-only
.\venv\Scripts\python.exe -m scripts.setup_project
```

## 3. Vérifier et démarrer

### Extensions complètes : Premier League 2015/16 (380 matchs, sans 360) et Mondial 2022 (64 matchs + 360)

Le script d'installation précédent prépare le petit corpus de démonstration à 10 matchs.
Pour reproduire séparément la **Premier League 2015/16 (380 matchs, sans StatsBomb 360)**
(environ 1,13 Go d'événements bruts) :

```powershell
.\venv\Scripts\python.exe -m scripts.import_statsbomb_season
.\venv\Scripts\python.exe -m scripts.evaluate_season
.\venv\Scripts\python.exe -m scripts.check_season
```

Pour reproduire le **Mondial 2022 complet (64 matchs avec StatsBomb 360)** puis le
**test de transfert inter-compétitions** entre EPL et Mondial :

```powershell
.\venv\Scripts\python.exe -m scripts.import_statsbomb_wc2022
.\venv\Scripts\python.exe -m scripts.evaluate_wc2022
.\venv\Scripts\python.exe -m scripts.evaluate_cross_competition
```

Ces corpus sont téléchargés dans des dossiers séparés (`data/corpora/epl_2015_16` et
`data/corpora/wc_2022`), sans remplacer les dix matchs de démo. Pour la saison EPL,
voir [`extension_saison.md`](extension_saison.md) pour le protocole et les limites.

### Contrôles et interface

```powershell
.\venv\Scripts\python.exe -m pytest -q
.\venv\Scripts\python.exe -m scripts.check_dashboard
.\venv\Scripts\python.exe -m scripts.check_wc2022_dashboard
.\venv\Scripts\python.exe -m scripts.check_season_dashboard
.\venv\Scripts\python.exe -m streamlit run app.py
```

Ouvrir l'adresse indiquée par Streamlit (`http://127.0.0.1:8501`). Pour démarrer également le service REST FastAPI sur le port `8000`, exécuter `Lancer_API_FastAPI.cmd` ou `.\venv\Scripts\python.exe -m uvicorn api.main:app --port 8000`.
Les protocoles et périmètres des données figurent dans `docs/sources_et_couverture.md`.

## 4. Partager les modifications

Avant de commencer une tâche, récupérer la dernière version. Pour une nouvelle
tâche, créer une branche puis envoyer ses changements :

```powershell
git pull --ff-only
git switch -c codex/ma-tache
git status
git add src app.py docs tests
git commit -m "Decrire la modification"
git push -u origin HEAD
```

Choisir un nom de branche et un message adaptés à la tâche. Sur GitHub, ouvrir
une Pull Request pour que l'équipe relise les changements avant intégration.
Les données, environnements virtuels, fichiers temporaires et documents personnels
sont exclus de la version partagée.
