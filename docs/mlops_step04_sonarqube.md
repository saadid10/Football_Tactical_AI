# SonarQube Community Build — étape 4

État au 29 décembre 2026 : la configuration et les rapports de tests sont prêts, mais aucune analyse SonarQube n'a été exécutée. Le disque C: ne respecte pas le minimum officiel de 10 % d'espace libre pour le volume Elasticsearch. Le dernier relevé est de 30,88 Gio libres sur 475,69 Gio (6,49 %). La mémoire disponible était aussi de 1,08 Gio lors du contrôle initial. Le rapport [étape 4](../reports/mlops_step04_sonarqube_report.md) détaille les preuves et les blocages.

## Préparer l'hôte local

La [documentation officielle des prérequis](https://docs.sonarsource.com/sonarqube-community-build/server-installation/server-host-requirements) demande au moins 4 Gio de RAM pour une petite installation, environ 30 Go de disque et au moins 10 % libres sur le volume Elasticsearch. La version Community Build 26.12 requiert Java 21 ou 25 pour l'installation ZIP ; Java 17 existant ne convient pas. Fermer les services et applications inutiles, libérer l'espace personnellement ou choisir un autre volume local conforme, puis revérifier les chiffres. Ne pas supprimer les fichiers historiques du projet pour cela.

Installer uniquement la [Community Build gratuite](https://www.sonarsource.com/products/sonarqube/downloads/) depuis l'archive ZIP officielle et suivre le [guide ZIP officiel](https://docs.sonarsource.com/sonarqube-community-build/server-installation/from-zip-file/overview). Installer un JDK 21 ou 25 isolé et définir `JAVA_HOME` dans le processus SonarQube, sans modifier le JDK 17 des autres outils. Utiliser H2 seulement pour cette démonstration locale. Configurer `sonar.web.host=127.0.0.1` et le port 9000 dans la configuration locale du serveur. Vérifier que `http://127.0.0.1:9000/api/system/status` indique `UP` avant l'analyse. La distribution ZIP est indiquée comme dépréciée par l'éditeur : réévaluer ce choix avant tout usage durable.

L'initialisation du compte administrateur doit être faite dans l'interface locale. Changer le mot de passe initial, créer le projet `Football Tactical AI` avec la clé `football-tactical-ai`, puis créer un jeton d'analyse limité à ce projet. Placer ce jeton uniquement dans `SONAR_TOKEN` de la session locale ou dans un coffre de secrets de CI. Ne jamais le copier dans un fichier du dépôt, un journal ou une capture.

## Reproduire les contrôles locaux

Depuis la racine du dépôt, dans PowerShell :

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check api src scripts tests app.py
.\.venv\Scripts\python.exe -m black --check api src scripts tests app.py
$env:COVERAGE_FILE = 'tmp/step04/.coverage'
.\.venv\Scripts\python.exe -m pytest --cov=. --cov-config=.coveragerc --cov-branch --cov-report=xml:coverage.xml --cov-report=html:tmp/step04/htmlcov --cov-report=term --junitxml=pytest-report.xml -rs --disable-warnings
```

`sonar-project.properties` couvre `api/`, `src/`, `scripts/` et `app.py`, déclare `tests/` comme tests et importe `coverage.xml` et `pytest-report.xml`. `.coveragerc` suit les branches et mesure également les scripts. Le rapport HTML est dans `tmp/step04/htmlcov/`. Les 11 cas ignorés liés aux corpus bruts et à OpenCV restent visibles.

## Baseline, analyse et Quality Gate

Le commit historique est `18cd301d8d08ca6352064eaa87a604bba8a03561`. Une archive exacte de ce commit est conservée dans `tmp/step04/baseline_18cd301.zip`, extraite dans `tmp/step04/baseline_18cd301/`. Ce n'est pas un second dépôt Git. Les changements des étapes 1 à 4 sont encore non commis. La [définition du nouveau code](https://docs.sonarsource.com/sonarqube-community-build/project-administration/adjusting-analysis/configuring-new-code-calculation) et les [données SCM](https://docs.sonarsource.com/sonarqube-community-build/analyzing-source-code/scm-integration) doivent être contrôlées sur le serveur réel avant d'interpréter la couverture du nouveau code. Scanner d'abord la copie historique, puis le workspace actuel avec une version de projet différente ne constitue pas, à lui seul, une preuve que les lignes non commises ont été classées correctement. Ne pas déplacer la baseline pour obtenir un PASS. Si SonarQube ne peut pas établir la comparaison de manière fiable sans commit, demander à Mehdi une autorisation explicite pour une procédure de commit local avant de poursuivre.

Après installation et initialisation :

```powershell
$env:SONAR_HOST_URL = 'http://127.0.0.1:9000'
# Définir SONAR_TOKEN de façon privée dans la session ; ne pas le mettre dans une commande enregistrée.
sonar-scanner -Dsonar.host.url=$env:SONAR_HOST_URL -Dsonar.token=$env:SONAR_TOKEN
if ($LASTEXITCODE -ne 0) { throw "Analyse ou Quality Gate SonarQube en échec : $LASTEXITCODE" }
```

Le fichier de propriétés active `sonar.qualitygate.wait=true`. Le [scanner attend le résultat du gate](https://docs.sonarsource.com/sonarqube-community-build/analyzing-source-code/analysis-parameters/parameters-not-settable-in-ui) et doit retourner un code non nul si le gate échoue. Vérifier le code de sortie dans un projet synthétique distinct avant de déclarer ce mécanisme validé. Appliquer Sonar Way : zéro nouvelle anomalie, 100 % de nouveaux hotspots revus, couverture du nouveau code ≥ 80 % et duplication du nouveau code ≤ 3 %. Les notes A et la couverture globale 80 % sont des objectifs complémentaires ; ne pas changer les seuils après un échec.

## Future CI/CD

Un runner GitHub hébergé ne peut pas joindre `127.0.0.1` sur le PC de Mehdi. Il faudra une connectivité privée sécurisée vers le serveur ou un runner isolé et dédié. Un runner auto hébergé sur le PC personnel est risqué pour un dépôt public : les workflows et contributions non fiables pourraient exécuter du code localement. N'enregistrer aucun runner maintenant. Le futur workflow doit exécuter les quatre contrôles ci-dessus, transférer les rapports, lancer le scanner avec un jeton de projet fourni par secret CI et arrêter les jobs suivants en cas de code de sortie non nul.
