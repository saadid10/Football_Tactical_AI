# Étape 6 — CI/CD CPU et image Docker locale

Le workflow préparé est [.github/workflows/ci-cd.yml](../.github/workflows/ci-cd.yml). Il n'a pas été lancé sur GitHub et aucune image n'a été publiée. La dernière validation locale des étapes 1–5 reste décrite dans [l'audit de l'étape 5](../reports/mlops_step05_final_audit.md).

## Préalable indispensable : publier le code validé ensemble

`origin/main` pointe encore sur `18cd301`. Un clone de ce commit ne contient ni le pipeline MLflow, ni les tests de sécurité récents, ni la configuration Sonar, ni JMeter. Il faut faire relire et publier **l'ensemble des sources validées et des nouveaux fichiers de l'étape 6 dans une même proposition de changement**, sous contrôle du propriétaire du dépôt. Pousser seulement le YAML ferait échouer les jobs. Le package historique exact du champion est copié localement sous `artifacts/champion_wc2022_v1/` pour retirer la dépendance des tests à `tmp/step02/` ; son modèle a le SHA-256 `1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870`. Sa publication éventuelle dans ce dépôt public doit être revue par Mehdi et Saad avant tout push.

Les fichiers nécessaires dans le clone Linux incluent `api/`, `src/`, `scripts/`, `tests/`, `models/*.joblib`, `reports/wc_2022/shots_features_360.csv`, `reports/wc_2022/split.json`, les rapports xG/xT utiles à l'inférence, `reports/mlops_artifacts_manifest.json`, `artifacts/champion_wc2022_v1/`, `performance/test.jmx`, `performance/check_results.py`, `.coveragerc`, `sonar-project.properties`, les dépendances et le workflow. Les corpus bruts StatsBomb/Wyscout, bases SQLite historiques et dossiers `tmp/` ne sont pas requis pour les six jobs. Les 11 tests qui dépendent des corpus bruts/vidéo restent ignorés et visibles.

## Six jobs et blocages

| Job | Dépend de | Validation bloquante |
| --- | --- | --- |
| `code_quality` | — | Ruff et Black, outils sous contraintes de version |
| `unit_tests` | qualité | Pytest complet, couverture lignes/branches, JUnit/Cobertura publiés |
| `sonarqube_cloud` | tests | Projet existant `mehdi77-dev_football-tactical-ai`, Sonar Way, couverture du nouveau code ≥ 80 %, `sonar.qualitygate.wait=true`, puis `new_violations=0` |
| `mlflow` | Sonar | Trois entraînements réels sur CSV versionné, sélection CV groupée, gate ROC-AUC ≥ 0,78, Brier ≤ 0,095, Log-Loss ≤ 0,320, Registry SQLite local, export des cinq fichiers validés |
| `jmeter` | MLflow | SHA du joblib recontrôlé, même plan 20/5 s/10, 20/200/200/420, P95 ≤ 500 ms, erreurs ≤ 1 %, 400 journaux SQLite |
| `docker` | Sonar, MLflow, JMeter | Construction uniquement après les cinq gates, SHA recontrôlé durant le build, démarrage et requêtes HTTP locales |

Le modèle enregistré et l'export sont vérifiés par `scripts/mlops_xg_wc2022.py`. Le job MLflow transfère **seulement** le package validé via un artefact GitHub de rétention courte ; JMeter et Docker téléchargent ce package du même run et vérifient le SHA reçu par sortie du job. Le Dockerfile refuse un package incomplet, corrompu ou dont le Quality Gate ML n'est pas `PASS`. Aucun `continue-on-error` n'assouplit un gate. Si le gagnant sur Linux n'est pas compatible avec le contrat GBDT S9 de l'API, le transfert échoue explicitement.

Le CSV WC 2022 et les splits sont versionnés ; `scripts/mlops_xg_wc2022.py` les contrôle par SHA-256 avant entraînement. Les expériences et le Registry de chaque run CI utilisent SQLite sous `tmp/step02/` sur un runner éphémère. L'alias `champion` de ce Registry est **local à ce job**. Le modèle déployable pour les jobs suivants est le package exporté, jamais un accès implicite au Registry de Mehdi. Le test historique sert à la non-régression, comme à l'étape 2.

## Actions exactes dans GitHub, à effectuer après revue

1. Faire valider par le propriétaire `saadid10` le changement complet à publier, y compris le binaire champion historique versionné. Ne pas pousser le seul workflow. Préférer une branche de revue puis une fusion contrôlée vers `main` ; aucun commit ou push n'est réalisé par cet audit.
2. Dans `saadid10/Football_Tactical_AI` → **Settings → Actions → General**, vérifier qu'Actions est activé et que les actions GitHub officielles et `SonarSource/sonarqube-scan-action` sont autorisées. Le compte Mehdi possède `push=true`, `admin=false` ; la lecture de cette politique a retourné HTTP 403. Le propriétaire doit la confirmer dans l'interface si l'accès de Mehdi ne le permet pas.
3. Dans SonarQube Cloud, créer ou réutiliser un token **limité à l'analyse du projet existant**. Dans le dépôt GitHub → **Settings → Secrets and variables → Actions → New repository secret**, créer `SONAR_TOKEN`. Ne jamais mettre sa valeur dans le chat, le YAML, une capture ou Git. La liste actuelle des secrets est vide. Si l'interface bloque Mehdi, demander au propriétaire du dépôt d'effectuer cette seule action.
4. Sur une PR vers `main`, seuls les jobs qualité et tests s'exécutent sur runner GitHub hébergé avec `GITHUB_TOKEN` en lecture seule ; Sonar et les jobs suivants restent ignorés. Après fusion approuvée sur `main`, ouvrir **Actions → Football Tactical AI CI and Docker → Run workflow**, sélectionner `main`. Un push sur `main` peut également lancer la chaîne complète. Le job Sonar s'exécute seulement sur `main` ; les secrets ne sont jamais exposés à un `pull_request_target` ni à un runner auto-hébergé. La permission du `GITHUB_TOKEN` est limitée à `contents: read`.
5. Contrôler les six jobs dans l'ordre. Télécharger au besoin les artefacts `python-reports`, `mlflow-gate-report`, `mlflow-tracking`, `validated-champion` et `jmeter-results` du run. `mlflow-tracking` conserve la base et les fichiers du Registry **éphémère du run** pour audit ; ses chemins d'artefacts internes peuvent nécessiter un remappage pour une réouverture hors runner. Les artefacts d'un dépôt public peuvent être accessibles aux personnes ayant accès au dépôt ; ils ne doivent contenir ni secret ni base d'utilisateurs. Le job Docker ne pousse aucune image.

[GitHub documente les permissions du workflow](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax), [les secrets Actions](https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/use-secrets) et [les runners hébergés](https://docs.github.com/en/actions/reference/runners/github-hosted-runners). Le runner standard `ubuntu-24.04` public annoncé dispose de 2 vCPU, 8 Go de RAM et 14 Go de stockage. La mesure JMeter obtenue sur le PC de Mehdi **ne garantit pas** un P95 identique sur ce runner : un dépassement doit faire échouer le job, puis être analysé sans abaisser le seuil. Vérifier aussi l'espace disque lors du premier build Docker.

## Docker : image CPU et exécution contrôlée

Le [Dockerfile](../Dockerfile) utilise Python 3.11 slim, les dépendances de [requirements-prod.txt](../requirements-prod.txt), un utilisateur non-root UID 10001 et un seul worker par défaut. Il n'installe ni MLflow, ni PyTorch, ni CUDA, ni Ultralytics. Les threads numériques sont limités à 1. Le package est injecté via `ci-package/` au build ; ce dossier est ignoré par Git et rempli par le job MLflow. Le SHA est un paramètre de build public et est revérifié avant le premier démarrage. La base SQLite se trouve dans `/var/lib/football-ai/football_ai.db`, WAL est activé et la durabilité `synchronous=FULL` est conservée. Monter un volume persistant avec des droits d'écriture pour l'UID 10001 avant toute utilisation durable.

Pour un build local **de structure** avec le champion historique, si un moteur Docker est disponible, copier les cinq fichiers de `artifacts/champion_wc2022_v1/` dans `ci-package/`, puis utiliser son SHA vérifié comme `MODEL_SHA`. En CI, le job Docker utilise exclusivement le nouveau package issu du job MLflow. Le lancement en production exige un secret JWT fort et `FOOTBALL_AI_CORS_ORIGINS` avec une origine HTTPS explicite, fournis au conteneur à l'exécution depuis un environnement sûr. L'image ne contient aucun compte de démonstration ni secret. Le test HTTP CI force `FOOTBALL_AI_ENV=test` et une base éphémère pour utiliser le compte de test du scénario JMeter ; cette configuration ne doit pas être réutilisée en production.

Exemple de build local **non exécuté dans cet audit** (PowerShell, uniquement si Docker Engine est disponible) :

```powershell
if (Test-Path ci-package) { throw 'Le dossier ci-package existe déjà ; vérifier son contenu avant tout build.' }
Copy-Item artifacts/champion_wc2022_v1 ci-package -Recurse
$modelSha = (Get-Content ci-package/model.sha256 -Raw).Trim().Split()[0]
.\.venv\Scripts\python.exe -m scripts.ci_verify_package --package ci-package --expected-sha $modelSha
docker build --build-arg MODEL_SHA=$modelSha -t football-tactical-ai:local .
```

Pour une utilisation persistante ultérieure, créer un volume Docker puis démarrer avec `--env-file` pointant vers un fichier **hors Git** contenant au minimum `FOOTBALL_AI_JWT_SECRET=<secret fort>` et `FOOTBALL_AI_CORS_ORIGINS=https://<origine autorisée>`. Laisser `FOOTBALL_AI_ENV=production`, `FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS=0` et `FOOTBALL_AI_ALLOW_PUBLIC_REGISTRATION=0` ; exposer le port uniquement selon la politique du futur hébergement. Ne pas renseigner le secret dans une commande visible, une capture ou ce document.

Pour initialiser le premier administrateur d'une **base persistante de production**, utiliser la procédure interactive `docker exec -it <conteneur> python -m scripts.bootstrap_admin` après démarrage avec les variables de sécurité requises. Le mot de passe n'est ni argument CLI ni valeur versionnée. Le nombre de workers peut être réglé par `FOOTBALL_AI_WORKERS`; commencer à 1 sur une petite machine et mesurer avant de passer à 2. L'image est construite localement par CI, **sans registre ni publication publique**.

## Limites de validation à cette étape

Le moteur Docker du PC Windows était indisponible pendant l'audit ; son service `com.docker.service` est arrêté et une tentative de démarrage a échoué avec `Cannot open ... service`. Mehdi devra ouvrir Docker Desktop avec les droits système requis s'il souhaite un build sur ce PC. Aucun build local ni démarrage de cette nouvelle image n'est déclaré réussi. Les dépendances Linux et le P95 sur runner GitHub seront vérifiés uniquement par le premier run réel après publication autorisée. Le projet SonarQube Cloud manuel fonctionne avec la clé et la baseline existantes ; le workflow conserve `sonar.projectVersion=step04-candidate` afin de ne pas déplacer la baseline `18cd301` automatiquement. La couverture globale historique est inférieure à 80 % ; le gate impose 80 % **sur le nouveau code**. Le premier run pourra révéler de nouveaux défauts Linux/Docker et doit rester bloquant.

L'archive JMeter 5.6.3 est téléchargée depuis [l'archive Apache](https://archive.apache.org/dist/jmeter/binaries/) et comparée à son [SHA-512 officiel](https://archive.apache.org/dist/jmeter/binaries/apache-jmeter-5.6.3.tgz.sha512). Le scanner utilisé est [l'action officielle SonarSource](https://github.com/SonarSource/sonarqube-scan-action). Aucun service payant, runner auto-hébergé ou carte bancaire n'est requis pour cette préparation.
