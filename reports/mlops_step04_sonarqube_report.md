# Étape 4 — SonarQube Community Build, analyse statique et Quality Gate

> **Mise à jour :** la stratégie serveur local a été abandonnée avant installation. Les analyses réelles SonarQube Cloud Free et le verdict actuel sont dans le [rapport Cloud](mlops_step04_sonarqube_cloud_report.md). Les constatations ci-dessous documentent uniquement l'audit initial du serveur local.

**Projet :** Football Tactical AI · **responsable :** Mehdi El Meskini
**Date des contrôles :** 29 décembre 2026 · **commit de référence :** `18cd301d8d08ca6352064eaa87a604bba8a03561`
**Verdict : PARTIAL. Quality Gate SonarQube NON VÉRIFIÉ. NO-GO pour l'étape JMeter tant que l'analyse et la démonstration de blocage ne sont pas réalisées.**

## 1. Périmètre et préservation

Les rapports des [étapes 1](mlops_step01_audit.md), [2](mlops_step02_mlflow_report.md) et [3](mlops_step03_security_quality_report.md), le handover, les configurations, les sources et les résultats XML ont été consultés. `main` est restée au commit de référence. Les changements non commis des étapes précédentes sont restés en place ; aucun reset, commit, push, entraînement, remplacement de modèle, téléchargement de corpus ni déploiement n'a été effectué. Une archive du commit initial a été produite par `git archive` dans `tmp/step04/baseline_18cd301.zip` et extraite dans `tmp/step04/baseline_18cd301/` (154 fichiers versionnés). Ce dossier n'est pas un second dépôt Git.

Les empreintes initiales ont été relevées dans `tmp/step04/baseline_hashes.json`. La comparaison finale réelle est dans [integrity_comparison.json](mlops_step04_evidence/integrity_comparison.json) : **16 fichiers vérifiés, 16 empreintes identiques**. Ce contrôle comprend les sept joblibs historiques, le champion, la base MLflow, les CSV et splits WC/EPL, ainsi que les rapports des étapes 1 à 3. Les sept modèles historiques et le champion ont notamment les empreintes suivantes :

| Artefact | SHA-256 avant et après |
| --- | --- |
| `models/epl_2015_16_xg_gbdt.joblib` | `51397ebb3dad71cd216add47d16db0a7dcccc72bfa5dff07273c5a6a49d99b3f` |
| `models/epl_2015_16_xg_sigmoid.joblib` | `0babdc14ab17181641cf06757d48278b86ac4fdcfa78c284b154ad7ee983b06f` |
| `models/scouting_style.joblib` | `0b1b9c156237ecaa13b4b48f88ccde8240c2e6a19d8332c9fb561ee9301dcd58` |
| `models/wc_2022_xg_360_gbdt.joblib` | `e6d096d37baf35a6b1e463229ba2c5b29de09e7625a8517cb7dfb2088c8558c5` |
| `models/wc_2022_xg_360_sigmoid.joblib` | `cea401f9bc8ab257e19e7f487d744e5fc350450cbad9b496e1ac057df463c5f1` |
| `models/wc_2022_xg_baseline_sigmoid.joblib` | `71ea6f34449da6ad7bef45aff930ec48d92bbde272e9f15cbe00005b04d5ea31` |
| `models/xg_baseline.joblib` | `6cfc15b11e8287f1a9b509fa08a0a38b03dcdbbd1d165b817c7bd2f0fdfd3b30` |
| Champion MLflow | `1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870` |
| Base MLflow `tmp/step02/mlflow.db` | `ed8cac0d87a9b61771625816fe5e748048532aaea4be22efbf467467ee5e3214` |

La collection Postman, l'API et le contrat champion de l'étape 3 n'ont pas été modifiés à cette étape. Aucun serveur API n'a été lancé pour une nouvelle sonde HTTP : les preuves HTTP de l'étape 3 restent les dernières preuves d'exécution, sans nouvelle validation HTTP déclarée ici.

## 2. Hôte et installation : contrôle préalable bloquant

| Contrôle | Mesure réelle / résultat | Conséquence |
| --- | --- | --- |
| Système et CPU | Windows 11 64 bits, Ryzen 7 4800H, 8 cœurs physiques / 16 threads | Serveur local possible en principe |
| RAM | 7,37 Gio physiques ; **1,08 Gio disponibles** au contrôle initial (charge 85 %) | Fermer les applications concurrentes et revérifier avant démarrage |
| Disque C: | 475,69 Gio au total ; 25,15 Gio libres au contrôle initial, puis **30,88 Gio libres (6,49 %)** au dernier relevé | Moins que les 10 % exigés sur le volume Elasticsearch ; minimum arithmétique 47,57 Gio libres, avec marge supplémentaire recommandée |
| Java | OpenJDK **17.0.12**, `javac` 17 | Incompatible avec le serveur ZIP Community Build 26.12 choisi, qui demande JDK 21 ou 25 ; installer un JDK isolé |
| SonarScanner CLI | **6.2.1.4610** | CLI présent ; connexion serveur non testable |
| Docker | CLI **29.9.3**, moteur indisponible | ZIP Windows privilégié, aucun conteneur lancé |
| Port 9000 | Liaison locale disponible au contrôle | Serveur non lancé |
| SonarQube existant | Aucun serveur local ni installation identifiée dans les emplacements contrôlés | Installation requise |

Les [exigences officielles Community Build](https://docs.sonarsource.com/sonarqube-community-build/server-installation/server-host-requirements) indiquent 4 Gio de RAM pour une petite installation, environ 30 Go de disque, 10 % d'espace libre sur le volume Elasticsearch et JDK 21 ou 25 pour la distribution ZIP actuelle. La [page officielle de téléchargement](https://www.sonarsource.com/products/sonarqube/downloads/) affichait Community Build 26.12.0.136340 lors de la consultation. L'[installation ZIP officielle](https://docs.sonarsource.com/sonarqube-community-build/server-installation/from-zip-file/overview) est dépréciée, mais elle respecte la préférence native Windows de cette démonstration, une fois les prérequis satisfaits. L'archive n'a pas été téléchargée : aucun serveur H2, projet, compte, jeton ou scanner connecté n'a donc été créé. Aucune empreinte officielle de téléchargement n'a été vérifiée.

**Action humaine nécessaire :** Mehdi doit libérer lui-même l'espace du disque C: jusqu'à au moins 47,57 Gio libres (viser environ 55 Gio pour une marge), ou désigner un autre volume local conforme ; fermer assez d'applications pour laisser au moins 4 Gio de RAM disponibles avant le démarrage. Aucun fichier personnel n'a été supprimé. Cette action a été demandée pendant l'audit.

## 3. Configuration préparée et périmètre de l'analyse

Le nouveau `sonar-project.properties` fixe la clé `football-tactical-ai`, le nom `Football Tactical AI`, Python 3.11, les sources `api/`, `src/`, `scripts/`, `app.py`, les tests `tests/`, les chemins `coverage.xml` et `pytest-report.xml`, ainsi que `sonar.qualitygate.wait=true` et un timeout de 600 secondes. Il n'inclut ni token ni URL privée. Les exclusions concernent les caches, environnements, artefacts, données et poids hors code. Aucun module métier n'a été retiré pour augmenter les scores.

`.coveragerc` active la couverture des branches, la conservation des chemins relatifs et la mesure des scripts. `scripts/__init__.py` permet à coverage d'inventorier les scripts non exécutés. Le XML contient des chemins non ambigus comme `scripts/mlops_xg_wc2022.py` et `api/main.py`, et `<source>.</source>`. Le rapport HTML est sous `tmp/step04/htmlcov/`. Le contrôle couvre également `skillcorner_dashboard.py` dans la mesure locale à cause de `--cov=.` ; ce fichier racine n'est pas déclaré dans `sonar.sources`. Le calcul local correspondant au périmètre Sonar est donc présenté séparément.

La configuration cible [Sonar Way](https://docs.sonarsource.com/sonarqube-community-build/quality-standards-administration/managing-quality-gates/introduction-to-quality-gates) : **0 nouvelle anomalie**, **100 % des nouveaux Security Hotspots revus**, **≥ 80 % de couverture du nouveau code**, **≤ 3 % de duplication du nouveau code**. Les notes A en sécurité, fiabilité et maintenabilité, la couverture API ≥ 90 % et la couverture globale 80 % restent des objectifs complémentaires ; aucun seuil n'a été abaissé. La configuration du gate dans l'interface n'a pas été possible sans serveur.

Pour le nouveau code, la référence voulue est exactement le commit `18cd301d8d08ca6352064eaa87a604bba8a03561`. Une copie isolée existe, mais les changements ultérieurs ne sont pas commis. Une analyse de la copie historique puis du workspace avec `sonar.projectVersion` différent pourrait aider à établir la référence « Previous version » ; elle ne prouve pas, à elle seule, que les lignes non commises ont une attribution SCM correcte. La [documentation sur le nouveau code](https://docs.sonarsource.com/sonarqube-community-build/project-administration/adjusting-analysis/configuring-new-code-calculation) et celle sur l'[intégration SCM](https://docs.sonarsource.com/sonarqube-community-build/analyzing-source-code/scm-integration) imposent de vérifier cette attribution sur le serveur réel. Aucun commit n'a été créé pour contourner ce problème. Si un commit local est indispensable à une mesure fiable, il faudra une autorisation explicite de Mehdi.

## 4. Tests et couverture réellement exécutés

Sept tests synthétiques ont été ajoutés dans `tests/test_step04_mlops_units.py`. Ils exercent la validation croisée groupée avec et sans calibration, la calibration finale sur des matchs séparés, les graphiques réellement produits, la lecture du même joblib par la saveur MLflow, la préparation d'une expérience isolée et le rejet de métriques CV absentes ou non finies. Ils utilisent des données synthétiques identifiées, des répertoires temporaires et ne réentraînent aucun modèle historique. Le premier essai de la fixture a échoué faute d'effectif pour la calibration interne à cinq plis ; la fixture a été portée à douze tirs par match, puis les sept tests ont réussi. Ce premier échec est conservé comme constat de développement et n'est pas présenté comme un défaut métier.

| Contrôle | État étape 3 | Résultat étape 4 |
| --- | --- | --- |
| `pip check` | Compatible | **No broken requirements found** |
| Ruff `api src scripts tests app.py` | 0 erreur | **0 erreur** |
| Black, même périmètre | 0 fichier non conforme | **78 fichiers conformes** |
| Pytest complet | 95 réussis, 11 ignorés, 0 échec | **102 réussis, 11 ignorés, 0 échec, 2 avertissements** en 48,87 s |
| Couverture lignes API | 92,08 % | **92,08 %** (663/720) |
| Couverture lignes `src/` | 44,42 % | **44,42 %** (1 992/4 484) |
| Couverture lignes API + `src/` | 51,02 % | **51,02 %** (2 655/5 204) |
| Couverture lignes `scripts/` | Non comprise dans le total précédent | **11,22 %** (269/2 397) |
| Couverture lignes `app.py` | Non comprise dans le total précédent | **0 %** (0/1 490) |
| Couverture lignes, périmètre Sonar | Non mesurée | **32,16 %** (2 924/9 091) ; calcul local, pas métrique Sonar |
| Couverture lignes du fichier `scripts/mlops_xg_wc2022.py` | Non mesurée | **environ 59 % lignes et branches combinées** après les sept tests ; consulter `coverage.xml` pour la ligne exacte |
| Couverture lignes + branches, tous fichiers mesurés | Environ 47 % sur API + src | **29,18 %** sur 9 455 instructions et 2 968 branches, dont `skillcorner_dashboard.py` hors périmètre Sonar |

Le total local étendu ne représente pas une régression à périmètre identique : API + `src/` restent à 51,02 %. La couverture globale visée de 80 % n'est pas atteinte. Les principaux manques sont `app.py` (interface Streamlit non exercée), les scripts de téléchargement, préparation et tableaux de bord, les modules vidéo/scouting dépendant de bibliothèques ou corpus absents, et plusieurs chemins de simulation tactique. Aucun de ces fichiers n'a été exclu artificiellement des sources Sonar. Les 11 cas ignorés correspondent à cinq cas StatsBomb bruts, quatre cas Wyscout bruts et deux cas OpenCV absent ; ils ne sont pas comptés comme réussis. Les résultats complets sont dans [la sortie Pytest](mlops_step04_evidence/pytest_coverage_console.txt), `pytest-report.xml`, `coverage.xml` et `tmp/step04/htmlcov/`.

La couverture **du nouveau code** ne peut pas être déclarée : aucun serveur SonarQube n'a calculé ce périmètre et l'attribution des lignes non commises reste à vérifier. Le taux local de 32,16 % ne doit pas être confondu avec la couverture du nouveau code.

## 5. Métriques SonarQube : initial / après

| Mesure requise | Première analyse | Après corrections |
| --- | --- | --- |
| Bugs, vulnérabilités, code smells | NON VÉRIFIÉ — serveur absent | NON VÉRIFIÉ |
| Security Hotspots et taux revu | NON VÉRIFIÉ | NON VÉRIFIÉ |
| Security / Reliability / Maintainability Ratings | NON VÉRIFIÉ | NON VÉRIFIÉ |
| Dette technique et ratio de dette | NON VÉRIFIÉ | NON VÉRIFIÉ |
| Coverage, line et branch coverage Sonar | NON VÉRIFIÉ | NON VÉRIFIÉ |
| New Code Coverage | NON VÉRIFIÉ | NON VÉRIFIÉ |
| Duplication globale et sur nouveau code | NON VÉRIFIÉ | NON VÉRIFIÉ |
| Lines of Code et complexités | NON VÉRIFIÉ | NON VÉRIFIÉ |
| Quality Gate du projet principal | NON VÉRIFIÉ | NON VÉRIFIÉ |
| Gate FAIL du projet synthétique et code scanner non nul | NON VÉRIFIÉ | NON VÉRIFIÉ |

Aucune anomalie Sonar n'a été marquée « safe » ou résolue sans revue. Aucune correction guidée par un résultat Sonar n'a été faite, puisqu'aucune analyse n'a eu lieu. Aucun dashboard, capture Sonar, JSON issu de l'API Sonar ni journal de scanner n'existe. Le dossier de preuves ne contient que des résultats locaux authentiques. La démonstration [du code non nul sur gate FAIL](https://docs.sonarsource.com/sonarqube-community-build/analyzing-source-code/analysis-parameters/parameters-not-settable-in-ui) est préparée par `sonar.qualitygate.wait=true`, mais reste **non exécutée**.

## 6. Fichiers créés et commandes de reproduction

Fichiers de l'étape 4 : `.coveragerc`, `sonar-project.properties`, `scripts/__init__.py`, `tests/test_step04_mlops_units.py`, `docs/mlops_step04_sonarqube.md`, ce rapport et `reports/mlops_step04_evidence/`. Les rapports XML racine ont été régénérés ; leurs versions de l'étape 3 sont conservées sous `tmp/step04/`. Aucun composant métier n'a été modifié.

```powershell
git rev-parse HEAD
git status --short
Get-FileHash models\*.joblib -Algorithm SHA256
Get-FileHash tmp\step02\validated\71ce8d5d115149f3b0e79e29c708c94c\model.joblib -Algorithm SHA256
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check api src scripts tests app.py
.\.venv\Scripts\python.exe -m black --check api src scripts tests app.py
$env:COVERAGE_FILE = 'tmp/step04/.coverage'
.\.venv\Scripts\python.exe -m pytest --cov=. --cov-config=.coveragerc --cov-branch --cov-report=xml:coverage.xml --cov-report=html:tmp/step04/htmlcov --cov-report=term --junitxml=pytest-report.xml -rs --disable-warnings
```

Le [guide de l'étape 4](../docs/mlops_step04_sonarqube.md) décrit les commandes et la procédure restantes après mise en conformité de l'hôte. Le scanner doit recevoir `SONAR_HOST_URL` et `SONAR_TOKEN` depuis la session ou les secrets CI. `sonar.qualitygate.wait=true` est fixé dans les propriétés ; le workflow futur devra arrêter les jobs suivants si le scanner retourne un code non nul.

## 7. Suite et intégration CI/CD future

Après libération de l'espace et de la RAM : installer JDK 21 ou 25 isolé et Community Build, initialiser l'administrateur local, créer le projet et un token limité, établir la baseline historique, vérifier la classification du nouveau code, lancer une première analyse, corriger les problèmes réels sans déplacer le gate, régénérer les rapports et analyser à nouveau. Revoir chaque Security Hotspot. Pour démontrer le blocage, utiliser un projet synthétique séparé avec une condition réellement en échec, enregistrer le code de sortie du scanner et conserver les preuves PASS/FAIL. Ne pas déclarer de PASS avant ces contrôles.

Un runner GitHub hébergé ne peut pas atteindre le `127.0.0.1` du PC de Mehdi. Une future CI exigera une connectivité privée contrôlée vers le serveur ou un runner isolé. Sur un dépôt public, un runner auto hébergé sur un PC personnel exposerait la machine à l'exécution de workflows ou contributions non fiables ; aucun runner n'a été installé. Les étapes Sonar, performance, Docker et cloud restent distinctes. **NO-GO pour JMeter** à la fin de ce travail, car le Quality Gate et son mécanisme de blocage n'ont pas été démontrés.
