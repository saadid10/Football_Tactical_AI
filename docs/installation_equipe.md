# Installer le projet sur un autre ordinateur

Cette procédure prépare le prototype actuel : 10 matchs StatsBomb, deux matchs
de tracking Metrica et les profils Wyscout des cinq championnats 2017/18.
L'extension StatsBomb à une saison de 380 matchs reste une prochaine étape.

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

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
.\venv\Scripts\python.exe -m streamlit run app.py
```

Ouvrir l'adresse indiquée par Streamlit. Les résultats restent ceux d'un prototype ;
les limites détaillées figurent dans `docs/sources_et_couverture.md`.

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
