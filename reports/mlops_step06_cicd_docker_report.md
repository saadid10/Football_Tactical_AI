# Étape 6 — CI/CD et Docker : rapport final

**Préparation :** 29 décembre 2026. **Validation réelle :** 30 décembre 2026. **Verdict final : PASS pour l'étape 6** sur GitHub Actions ; [run 52658368805, tentative 2](https://github.com/saadid10/Football_Tactical_AI/actions/runs/52658368805), commit `7231b7a72d64fce5cc0b0cfdcada09fe9532bd4f` sur `main`, six jobs réussis. L'image a été construite et testée dans le runner sans publication ni déploiement. Les sections 1 à 6 ci-dessous conservent l'état de préparation du 29 décembre ; la section 7 contient le résultat final qui prévaut.

## 1. État initial et clone Linux neuf

`main` et `origin/main` pointent sur `18cd301d8d08ca6352064eaa87a604bba8a03561`. Le worktree Sonar isolé pointe sur `d1ff81a7b130309baa6950a7e72acf34af1c8145`. Le dépôt initial suit **154 fichiers**, le candidat isolé **192** ; le workspace actuel contient de plus les documents, configurations et preuves non commis des étapes précédentes. **Avant les changements de l'étape 6**, le candidat et le workspace avaient les mêmes sources d'API/ML de l'étape 5 ; les six fichiers suivis différents étaient `.env.example`, `HANDOVER_MLOPS.md`, `README.md`, le guide et la collection Postman, et `reports/mlops_artifacts_manifest.json`. L'étape 6 a ensuite adapté cinq chemins de tests/sonde vers le package champion versionnable et créé ses nouveaux fichiers. Ces modifications ne sont pas encore dans le candidat ni dans le dépôt distant.

Un clone de `origin/main` **ne suffit pas** pour exécuter les six jobs. Il doit recevoir ensemble les sources/tests validés des étapes 2–5 et les fichiers de cette étape : `api/config.py`, `src/champion_artifact.py`, `scripts/mlops_xg_wc2022.py`, `scripts/__init__.py`, `.coveragerc`, `requirements-mlops-lock.txt`, `sonar-project.properties`, `performance/`, les tests et les nouvelles configurations. Les sept joblib historiques, le CSV et les splits WC 2022 sont déjà versionnés. Aucun dataset brut volumineux ni poids vidéo n'est requis pour les gates CPU. Les **11 tests ignorés** concernent précisément ces données brutes ou `cv2` absent.

Les tests de sécurité et SHAP utilisaient auparavant un package sous `tmp/step02/validated/`, ignoré par Git. Une **copie byte-identique**, sans déplacer l'original, a été créée sous [artifacts/champion_wc2022_v1](../artifacts/champion_wc2022_v1/). Les cinq fichiers totalisent 123 786 octets ; le joblib conserve le SHA-256 `1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870`. Les tests concernés et la sonde HTTP utilisent désormais ce chemin versionnable. Les nouveaux jobs MLflow/JMeter/Docker utilisent, eux, le **nouvel export validé dans le même run** : le package historique sert à rendre les tests reproductibles, et ne remplace jamais le résultat de l'entraînement CI.

Le CSV `reports/wc_2022/shots_features_360.csv` a le SHA-256 `ca158ec00879829d8b0f087cb294b9e8c71f98a991ab01650e624b69354f260c` ; `split.json` a `4417d354ca0a1996da75c805cefda9fb21ab99c1c25f31e6403669771f5fbf32`. Le script MLflow compare ces valeurs avant de charger les partitions. Il écrit son nouveau backend SQLite, les runs et son export sous `tmp/step02/` **dans le clone Linux éphémère** ; aucun chemin Windows personnel n'est utilisé par les nouveaux jobs. Son contrôle de non-régression sur le test historique et ses seuils 0,78 / 0,095 / 0,320 sont inchangés. Le choix du modèle sur un autre OS peut différer ; le workflow doit échouer si le résultat ne satisfait pas le gate ou le contrat GBDT S9 de l'API.

## 2. Fichiers préparés et architecture des six jobs

| Fichier | Usage |
| --- | --- |
| [.github/workflows/ci-cd.yml](../.github/workflows/ci-cd.yml) | Jobs qualité → tests → Sonar → MLflow → JMeter → Docker, tous bloquants |
| [requirements-prod.txt](../requirements-prod.txt) | Dépendances directes CPU épinglées, transitives contraintes par le lock existant |
| [Dockerfile](../Dockerfile), [.dockerignore](../.dockerignore) | Image Python 3.11 slim, utilisateur UID 10001, copie du seul package ML validé et contrôle au build |
| [scripts/ci_verify_package.py](../scripts/ci_verify_package.py) | Contrôle des cinq fichiers, SHA du joblib et du CSV, gate ML, features S9, type de modèle et métriques |
| [tests/test_step06_ci_package.py](../tests/test_step06_ci_package.py) | PASS du champion exact, refus du SHA erroné, fichier manquant et modèle corrompu |
| [docs/mlops_step06_cicd_docker.md](../docs/mlops_step06_cicd_docker.md) | Procédure GitHub, Docker, sécurité et limites |

Le job 1 installe Ruff/Black sous contraintes de versions. Le job 2 installe `requirements-dev.txt`, lance Pytest complet avec couverture lignes/branches et publie Cobertura/JUnit. Le job 3 télécharge ces XML, scanne le **même projet SonarQube Cloud** avec la baseline `previous_version=18cd301`, attend le Sonar Way réel et vérifie en plus `new_violations=0` via l'API. Le job 4 entraîne réellement les trois candidats WC 2022 sur le CSV versionné, sélectionne par Brier CV groupée, applique le gate ML, vérifie le Registry local et exporte les cinq fichiers exacts ; la base et les fichiers MLflow éphémères sont aussi archivés brièvement pour audit. Le job 5 télécharge cet export du **même run**, recontrôle son SHA et exécute le plan JMeter inchangé sur FastAPI en mode test isolé. Le job 6 ne construit l'image que si tous les jobs précédents passent et reteste le SHA, le démarrage HTTP, le JWT, xG/xT et la persistance SQLite. Il ne pousse aucune image.

Le scénario JMeter impose **20 utilisateurs, ramp-up 5 s, 10 itérations, 20 JWT, 200 xG, 200 xT, 420 requêtes, P95 ≤ 500 ms par prédiction et erreurs ≤ 1 %**. `performance/check_results.py` n'expose aucune option pour abaisser ces seuils. Le téléchargement de JMeter 5.6.3 est vérifié par le [SHA-512 officiel Apache](https://archive.apache.org/dist/jmeter/binaries/apache-jmeter-5.6.3.tgz.sha512). La configuration CPU reprend deux workers préchargés, threads numériques à 1, WAL et `synchronous=FULL`, avec une base SQLite temporaire. Les 400 prédictions doivent être persistées et `PRAGMA integrity_check=ok`.

Le job Docker utilise [l'image Python officielle](https://hub.docker.com/_/python), sans dépendance GPU ni MLflow en production. Le conteneur démarre par défaut en `production`, avec comptes de démonstration et inscription publique désactivés. Un secret JWT fort et des origines CORS HTTPS explicites doivent être fournis au runtime ; ils ne figurent ni dans l'image ni dans Git. Le nombre de workers est configurable, par défaut 1 pour limiter la RAM. SQLite est placé sous `/var/lib/football-ai/football_ai.db` : un volume inscriptible par l'UID 10001 sera nécessaire pour une persistance réelle. Le smoke CI utilise explicitement `FOOTBALL_AI_ENV=test` et un `tmpfs` isolé pour le compte de test JMeter ; il n'active pas de compte de démonstration en production.

## 3. Versions, sécurité et permissions

Python **3.11** est imposé dans les jobs et l'image. Le lock MLflow déjà validé sur Windows fixe notamment `scikit-learn==1.9.1`, `numpy==2.4.6`, `joblib==1.6.0`, `mlflow==3.8.3`, Ruff et Black. Les 14 dépendances directes de production de `requirements-prod.txt` correspondent exactement aux versions installées dans le venv local. Les dépendances Linux et wheels de l'image restent à confirmer par le premier run GitHub/Docker ; aucun résultat Linux n'est inventé. `requirements.txt` inclut PyTorch/Ultralytics/OpenCV et n'est appelé dans **aucun job CPU**.

La requête GitHub en lecture seule a établi : dépôt **public**, branche par défaut `main`, permissions du compte Mehdi `pull=true`, `push=true`, `admin=false`, liste actuelle des secrets Actions **vide**. La lecture de la politique Actions a répondu **HTTP 403** pour ce compte ; son activation et les actions autorisées doivent être confirmées par le propriétaire si l'interface ne les montre pas. Le workflow requiert seulement le secret de dépôt `SONAR_TOKEN`, limité à l'analyse du projet ; il utilise `GITHUB_TOKEN` avec `contents: read`. Une PR vers `main` exécute uniquement qualité et tests **sans secret** ; la chaîne complète se déclenche sur `push` vers `main` ou manuellement sur `main`, et le job avec secret refuse toute autre ref. Aucun `pull_request_target`, runner auto-hébergé, token dans le YAML ou secret dans les fichiers candidats. Une recherche ciblée des motifs usuels de tokens et des chemins `C:\Users\...` dans les nouveaux fichiers a trouvé **0 correspondance**. La collection JMeter contient un mot de passe **de démonstration** explicite, utilisé seulement en environnement `test` sur une base temporaire.

Sur un [runner GitHub standard public](https://docs.github.com/en/actions/reference/runners/github-hosted-runners), `ubuntu-24.04` est annoncé avec **2 vCPU, 8 Go de RAM et 14 Go de stockage**. Le P95 mesuré sur le PC de Mehdi (xG **275,65 ms**, xT **137,0 ms**, 420/420) ne garantit pas le même résultat sur ce matériel ; le job est conçu pour **échouer** si le seuil reste hors d'atteinte. L'espace libre lors du build Docker devra aussi être observé. Le gate Cloud de l'étape 5 était PASS à **80,8584 %** de couverture du nouveau code, mais les nouveaux fichiers de l'étape 6 n'ont pas encore subi l'analyse Cloud réelle. Le futur job refusera toute régression sous 80 % sans modifier la baseline ni les exclusions.

## 4. Contrôles locaux réellement exécutés

| Vérification | Résultat |
| --- | --- |
| Copie du champion historique | 5/5 fichiers byte-identiques, joblib SHA-256 inchangé |
| SHA des 16 artefacts historiques | **16/16 identiques** après les modifications |
| CSV et split WC 2022 | SHA-256 conformes aux constantes du pipeline MLflow |
| Tests ciblés sur le package et les anciens contrats champion | **28 réussis** avant extension, puis **9 tests** du vérificateur CI ; 0 échec |
| Suite Pytest complète avec couverture lignes/branches | **200 réussis, 11 ignorés, 0 échec**, 2 avertissements ; XML finaux sous `tmp/step06/` |
| Couverture du nouveau vérificateur CI | **93,18 % lignes, 78,57 % branches** dans la suite complète |
| `pip check` | PASS |
| Ruff / Black | PASS, **103 fichiers conformes à Black** |
| Parsing YAML et graphe de dépendances | PASS, 6 jobs, pas de `continue-on-error` |
| Recherche de tokens et chemins Windows personnels dans nouveaux fichiers | 0 occurrence sur les motifs recherchés |
| Moteur Docker local | **INDISPONIBLE** : Docker CLI 29.9.3, pipe `docker_engine` absent ; service `com.docker.service` arrêté et tentative de `Start-Service` refusée (`Cannot open ... service`) |
| Run GitHub Actions, build Docker, scan Sonar étape 6, JMeter Linux | **NON EXÉCUTÉS** : aucune publication autorisée, moteur Docker absent |

Les deux avertissements Pytest viennent de dépendances tierces FastAPI et Starlette. Les 11 skips sont ceux déjà documentés des corpus bruts et d'OpenCV absent ; ils ne sont pas comptés comme réussis. Les rapports finaux `tmp/step06/coverage_final.xml`, `tmp/step06/pytest-report_final.xml` et `tmp/step06/pytest_final.log` sont conservés hors Git. La couverture locale globale est **54,32 % lignes / 42,57 % branches** ; elle ne remplace pas la mesure de nouveau code Sonar. L'ancien `coverage.xml` de l'étape 5 n'a pas été écrasé.

## 5. Commandes de reproduction locale et préparation GitHub

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check api src scripts tests performance app.py
.\.venv\Scripts\python.exe -m black --check api src scripts tests performance app.py
$env:COVERAGE_FILE = 'tmp/step06/.coverage_final'
.\.venv\Scripts\python.exe -m pytest --cov=. --cov-config=.coveragerc --cov-branch --cov-report=xml:tmp/step06/coverage_final.xml --junitxml=tmp/step06/pytest-report_final.xml -rs
.\.venv\Scripts\python.exe -m scripts.ci_verify_package --package artifacts/champion_wc2022_v1 --expected-sha 1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870
docker version  # Le moteur est indisponible sur ce poste pendant cet audit.
```

Les actions humaines exactes sont détaillées dans [le guide](../docs/mlops_step06_cicd_docker.md) : revue du changement complet et du binaire champion à publier, vérification de la politique Actions par le propriétaire, création sécurisée de `SONAR_TOKEN` dans **Settings → Secrets and variables → Actions**, fusion contrôlée sur `main`, puis premier lancement du workflow depuis l'onglet **Actions**. Ne jamais partager le token dans le chat. Aucun de ces actes distants n'a été effectué ici.

## 6. Verdict initial du 29 décembre, conservé pour traçabilité

**PARTIAL pour l'étape 6, GO pour la revue et un premier run GitHub après autorisation, NO-GO pour déclarer la CI/CD ou l'image validée à ce stade.** Le code, le graphe de jobs et le contrat des artefacts ont passé les vérifications locales possibles. Restent à observer : résolution et installation des wheels Linux du lock, entraînement MLflow réel sur runner, Quality Gate Cloud avec le nouveau code, P95 JMeter sur 2 vCPU, construction et démarrage de l'image, permissions GitHub Actions et volume SQLite non-root. Pour un build sur ce PC, Mehdi devra démarrer Docker Desktop avec les droits système nécessaires ; la tentative automatique d'ouvrir son service a échoué, sans lancer le moteur. Le projet Sonar Cloud a été créé manuellement et n'est pas lié au dépôt GitHub : le scan par clé est préparé, mais la décoration des PR n'est pas présumée disponible. Les tags d'actions et le tag de l'image Python ne sont pas figés par digest ; un durcissement par SHA/digest sera nécessaire avant une chaîne de publication. Aucun seuil n'est assoupli pour ces vérifications futures. Aucun déploiement public n'est prévu par ce workflow.

## 7. Validation finale réelle du 30 décembre

### Run, rapports et Quality Gate

L'API GitHub confirme la **tentative 2** du run `52658368805`, statut `completed/success`, six jobs `success`, sur `7231b7a`. Elle a commencé à **02:05:26 UTC** et s'est terminée à **02:09:16 UTC**, soit **3 min 50 s** pour cette tentative. L'heure de création du run (01:54:28 UTC) inclut la tentative antérieure et ne représente pas sa durée. `main` distant pointe bien sur ce commit. Aucun nouveau workflow n'a été exécuté pendant cet audit.

| Job | Résultat et preuve |
| --- | --- |
| 1 Code quality | **SUCCESS** : Ruff et Black |
| 2 Unit tests and coverage | **SUCCESS** : log Pytest **203 passed, 11 skipped, 0 failed**, 2 avertissements tiers ; JUnit téléchargé : 217 cas, 0 échec, 0 erreur, 11 skips (les 3 subtests sont comptés séparément dans le XML) |
| 3 SonarQube Cloud gate | **SUCCESS** : log scanner `QUALITY GATE STATUS: PASSED`, contrôle additionnel `New violations: 0` |
| 4 Real MLflow training and ML gate | **SUCCESS** : trois runs candidats, sélection et gate ML `PASS`, Registry version 1 et alias `champion` |
| 5 JMeter performance gate | **SUCCESS** : JTL/HTML téléchargés, contrôle local `performance/check_results.py` retournant 0 et `findings=[]` |
| 6 Docker build and local smoke | **SUCCESS** : build avec l'artefact transféré, démarrage conteneur, JWT, inférences xG/xT et persistance SQLite contrôlés par le job ; aucune image publiée |

L'API SonarQube Cloud confirme une tâche de calcul `AaLEsuDopZo8_JfRFz-0` terminée `SUCCESS` à **02:06:29 UTC**, analyse `903ad78d-43ee-48fd-b077-7728916249b8`. L'API des branches retourne uniquement **`main`, `isMain=true`**. Mehdi a résolu la configuration dans l'interface en supprimant la branche secondaire `main` non analysée puis en renommant `master` en `main` ; aucune condition du gate n'a été changée. La période de nouveau code reste `previous_version=18cd301`.

| Mesure SonarCloud sur `main` | Valeur réelle |
| --- | ---: |
| Quality Gate | **OK**, six conditions sur six OK |
| Couverture du nouveau code | **80,88235294117646 %** (80,9 % affiché), seuil 80 % |
| Duplication du nouveau code | **0,0 %**, seuil 3 % |
| Nouveaux Security Hotspots revus | **100,0 %**, seuil 100 % |
| Nouveaux ratings Reliability / Security / Maintainability | **A / A / A** (`1.0 / 1.0 / 1.0`) |
| Nouvelles anomalies, contrôle complémentaire | **0** |
| Ratings globaux Reliability / Security / Maintainability | **A / A / A** |
| Bugs / vulnérabilités / code smells globaux | **0 / 0 / 0** |
| Couverture globale Sonar / lignes / branches | **53,5 % / 56,5 % / 44,1 %** |
| Densité de duplication globale / lignes de code | **0,0 % / 17 634** |

Le XML Cobertura téléchargé indique **5 242 / 9 650 lignes** couvertes (54,32 %) et **1 296 / 3 048 branches** (42,52 %) sur son propre périmètre. Ces pourcentages ne se substituent pas aux valeurs Sonar, dont les sources et le calcul de nouveau code diffèrent. Les cinq artefacts GitHub existent et ont été retrouvés sous `tmp/step06/github_actions_success/` : `python-reports`, `mlflow-gate-report`, `mlflow-tracking`, `validated-champion` et `jmeter-results` (tailles d'archive annoncées par GitHub : 39 005, 892, 814 575, 35 560 et 1 053 556 octets respectivement).

### Artefact ML et performance Linux

Le rapport MLflow téléchargé désigne `gbdt_s9_monotone`, choisi par **Brier OOF groupé 0,0823903818**, devant les deux candidats logistiques (0,0841298548 et 0,0843258760). Seul ce gagnant a été évalué sur le test historique : ROC-AUC **0,8018518519**, Brier **0,0866986706**, Log-Loss **0,3080419903** ; les trois seuils initiaux 0,78 / 0,095 / 0,320 sont satisfaits. Run gagnant `cc346ca63f40487c93f00643bcd16420`, modèle `FootballTacticalXG-WC2022`, version **1**, alias **`champion`** dans le Registry SQLite éphémère du runner. Le test historique demeure un contrôle de non-régression.

Le SHA-256 **`98d46a9961e511b0fe7717bd98084158a4a5d89a49173754022701c90764f5aa`** est identique pour le `model.joblib` exporté, le fichier du run gagnant, le fichier embarqué dans l'artefact Registry et `model.sha256` ; chaque joblib mesure **119 744 octets**. Il diffère du champion local antérieur `1787d51e...` : l'entraînement CI est un nouveau run sur Linux. Les métriques de test sont les mêmes ; l'identité exigée concerne le modèle évalué, enregistré, transféré et placé dans l'image **au sein de ce run**. La base MLflow téléchargée contient la version 1 `READY` et l'alias `champion` pointant sur le run gagnant.

Le JTL et `html/statistics.json` comptent **20 Login JWT, 200 Predict xG, 200 Predict xT**, soit **420/420 réussies et 0 % d'erreur**. Le vérificateur bloquant rejoué en lecture seule sur ces preuves retourne `passed=true` et aucune anomalie. P95 JMeter : **xG 258,95 ms**, **xT 59,90 ms**, sous le seuil de 500 ms. Le calcul direct à partir du JTL donne 258,05 et 58,10 ms ; le gate tient compte des deux. Quelques latences maximales isolées atteignent 1 573 ms (xG) et 1 158 ms (xT) : elles ne changent pas le verdict P95, mais ne permettent aucune promesse de latence en production.

### Avertissements et écart historique

Les logs contiennent des avertissements **non bloquants** : deux dépréciations Python tierces (FastAPI/OpenTelemetry et Starlette/AnyIO) ; dépréciations Node.js 20 dans plusieurs actions GitHub, ainsi que `punycode`, `Buffer()` et `url.parse()` ; avertissement MLflow indiquant l'absence de signature inférée pour le modèle pyfunc sans exemple d'entrée ; avertissement JMeter sur la découverte de plugins par scan de packages ; `pip` exécuté en root pendant le **build** de l'image et avertissement `useradd` concernant UID 10001 hors plage des UID système. Le conteneur est ensuite configuré avec l'utilisateur non-root. Ces messages n'ont entraîné ni test échoué ni assouplissement de gate ; les versions d'actions et la signature MLflow méritent un suivi de maintenance, sans changement dans cette intervention.

Le [contrôle de portabilité de la PR #1](mlops_step06_portability_fix.md) avait identifié **15/16** concordances avec la preuve d'intégrité de l'étape 5. L'unique écart est `reports/mlops_step03_security_quality_report.md` : SHA attendu dans la preuve `9fcd64750280c44eb53eb23fc701f6f67067dfcce41ea8e96f2ec48abd36ed8932b4`, SHA réel **`ff70157ab2a971ad34f21dde297ea099ae7e0df89f3d8d341037427a509115a0`**, confirmé à nouveau sur le checkout local et le fichier publié sur `main`. Il ne provient pas d'une conversion LF/CRLF et préexistait à la correction de portabilité ; aucun rapport historique ni SHA de référence n'a été réécrit pour le masquer. Les **13 artefacts ML et données** de cette preuve étaient intacts. Cet écart documentaire reste à réconcilier séparément ; il n'affecte pas les gates du run réussi.

### Verdict final et limites

**PASS pour l'étape 6 : industrialisation CI/CD et image Docker validées sur le runner GitHub hébergé**, pour le scénario et le commit ci-dessus. Le workflow a réellement bloqué les suites de jobs derrière les gates, entraîné un nouveau modèle, transféré les mêmes octets, mesuré les performances et vérifié l'image en local sur le runner. Aucun build local Windows, aucune publication d'image et aucun déploiement public ne sont déclarés. La reproductibilité sur un autre hébergement, la persistance d'un volume durable et les futurs travaux de déploiement/monitoring restent hors de ce verdict. Aucun test lourd, scan, commit ou push supplémentaire n'a été effectué pendant la vérification des preuves.
