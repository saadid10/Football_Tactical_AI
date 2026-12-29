# Transition de l'étape 4 vers SonarQube Cloud Free

Le [rapport de l'étape 4 locale](../reports/mlops_step04_sonarqube_report.md) et ses preuves sont conservés. La cible est SonarQube Cloud Free, sans serveur SonarQube, H2, Elasticsearch, Docker ou JDK serveur sur le PC. Mehdi a créé manuellement le projet Cloud avec les clés `mehdi77-dev` et `mehdi77-dev_football-tactical-ai`. **État final au 29 décembre 2026 : Quality Gate Sonar Way PASS, couverture du nouveau code 80,0433 %, 170 tests réussis et 11 ignorés.** Voir le [rapport Cloud final et ses preuves](../reports/mlops_step04_sonarqube_cloud_report.md). Les diagnostics et instructions de préparation ci-dessous restent comme historique de la transition ; ils ne décrivent plus le statut courant.

## Compatibilité et configuration

Le périmètre `api/`, `src/`, `scripts/`, `app.py` contient 59 fichiers Python, 20 031 lignes physiques et environ 17 720 lignes non vides et non commentées. Même toutes les lignes physiques sont sous les 50 000 LOC privés du plan Free. Sonar détermine le nombre facturé lors de l'analyse et exclut notamment les tests, les lignes vides et les commentaires. Le rapport local [cloud_loc_estimate.json](../reports/mlops_step04_evidence/cloud_loc_estimate.json) contient le détail. [Règles du quota Free](https://docs.sonarsource.com/sonarqube-cloud/administering-sonarcloud/managing-subscription/subscription-plans).

Le SonarScanner CLI local **6.2.1.4610** a transmis plusieurs analyses réelles à SonarQube Cloud et provisionné Java 21 pour le moteur d'analyse. `sonar-project.properties` définit `https://sonarcloud.io`, les clés communiquées par Mehdi, les sources, tests, imports Cobertura/JUnit et `sonar.qualitygate.wait=true`. Aucun jeton n'est versionné. [Paramètres obligatoires](https://docs.sonarsource.com/sonarqube-cloud/analyzing-source-code/analysis-parameters/parameters-not-settable-in-ui), [compatibilité du scanner](https://docs.sonarsource.com/sonarqube-cloud/analyzing-source-code/scanners/sonarscanner-cli).

Le plan Free ne permet que l'analyse de la branche `main` et des pull requests ciblant `main` ; il ne permet pas de Quality Gate personnalisé. **Sonar way** est disponible : note A pour fiabilité, sécurité et maintenabilité du nouveau code, 100 % des nouveaux Security Hotspots revus, couverture du nouveau code ≥ 80 % et duplication du nouveau code ≤ 3 %. Les six conditions sont **OK** dans la dernière analyse. Les notes A peuvent laisser subsister des anomalies ; le futur CI devra aussi bloquer si `new_violations > 0`. Cette mesure a été vérifiée à **0** par l'API Cloud réelle. L'option *Ignore duplication and coverage on small changes* a été désactivée pour appliquer le gate même aux petites modifications. [Plan Free](https://docs.sonarsource.com/sonarqube-cloud/administering-sonarcloud/managing-subscription/subscription-plans), [Sonar way](https://docs.sonarsource.com/sonarqube-cloud/standards/managing-quality-gates/introduction-to-quality-gates), [option petites modifications](https://docs.sonarsource.com/sonarqube-cloud/managing-your-projects/project-analysis/changing-quality-gate).

## Actions de création dans l'interface Cloud (déjà réalisées)

1. Ouvrir [SonarQube Cloud](https://sonarcloud.io), se connecter au compte de Mehdi et sélectionner l'organisation dont le **nom affiché** est `Mehdi77-dev`. Vérifier que le plan est Free et que le quota privé indiqué est bien 50 000 LOC avec zéro utilisé. Relever sa **clé** dans la page/URL de l'organisation ; le nom affiché n'est pas une preuve de clé.
2. Dans le menu **+**, choisir **Analyze new project**. Si `saadid10/Football_Tactical_AI` apparaît parmi les dépôts autorisés et que l'organisation est correctement liée à son propriétaire GitHub, l'importer. Sinon, choisir **Create a project manually**. Un projet manuel est utilisable par le scanner CLI mais reste sans liaison GitHub ni décoration automatique des PR. Il faudra la coopération du propriétaire du dépôt pour une éventuelle liaison ultérieure. Ne pas lancer d'import automatique de tous les dépôts.
3. Sélectionner l'organisation `Mehdi77-dev`, saisir le nom **Football Tactical AI**, choisir une visibilité adaptée et créer le projet. Choisir **Previous version** comme définition du nouveau code. Si le projet est manuel, choisir l'analyse **CI-based / SonarScanner CLI**. L'analyse automatique ne peut pas importer `coverage.xml` ; elle ne convient donc pas à cet audit.
4. Les clés ont été communiquées : `mehdi77-dev` et `mehdi77-dev_football-tactical-ai`. Vérifier dans les réglages du projet que le Quality Gate appliqué est **Sonar way** ; si le gate par défaut de l'organisation est différent, sélectionner Sonar way. Dans **Quality Gate**, décocher **Ignore duplication and coverage on small changes**, puis enregistrer.
5. Sous **Administration > New Code**, vérifier **Previous version**. La référence initiale souhaitée est le commit `18cd301d8d08ca6352064eaa87a604bba8a03561`. Un worktree Git détaché a été créé dans `tmp/step04/baseline_git/`, sans reset de `main`, avec une configuration d'analyse dédiée et `sonar.projectVersion=18cd301`. La classification du nouveau code et les données SCM devront être inspectées dans Cloud après la deuxième analyse, particulièrement parce que les changements courants ne sont pas commis. L'archive historique existante n'a pas de métadonnées `.git` et ne suffit pas seule pour une attribution SCM fiable. Aucun commit/push/reset n'est autorisé à cette étape.
6. Pour une analyse CLI locale, ouvrir le menu du compte > **My account > Access Tokens** > **Personal Tokens**, créer un token nommé pour cette analyse avec une expiration courte (par exemple 30 jours), puis le copier **dans la session locale seulement**. Ne jamais le coller dans le chat, dans `sonar-project.properties`, dans Git ou dans un journal. Le plan Free utilise ce type de token ; les Scoped Organization Tokens commencent au plan Team. [Procédure officielle](https://docs.sonarsource.com/sonarqube-cloud/managing-your-account/managing-tokens).

Si le dépôt de Saad n'est pas proposé à l'import, le projet manuel permet une analyse Cloud locale sans carte bancaire. Pour la future intégration GitHub, Saad ou un administrateur du dépôt devra autoriser l'application SonarQube Cloud ou configurer les secrets/actions nécessaires. Ne pas essayer de lier le dépôt à l'organisation personnelle de Mehdi en supposant que l'accès collaborateur suffit.

## Commandes locales après obtention des clés

Le projet et ses clés sont connus. Pour permettre à un processus d'audit distinct d'utiliser le token sans l'envoyer dans le chat, saisir le token dans PowerShell avec `Read-Host -AsSecureString`, puis exporter un `PSCredential` chiffré par Windows DPAPI dans `tmp/step04/sonarcloud.credential.xml`. Ce dossier est ignoré par Git. Le fichier est lisible uniquement sous le même compte Windows, sur ce PC ; ne pas le partager ni l'envoyer à un tiers. Après les scans, le retirer de `tmp/` et révoquer le token lorsque l'audit est terminé.

```powershell
New-Item -ItemType Directory -Force tmp/step04 | Out-Null
$secret = Read-Host 'Token SonarQube Cloud' -AsSecureString
[pscredential]::new('sonar', $secret) | Export-Clixml -Path 'tmp/step04/sonarcloud.credential.xml'
Remove-Variable secret
```

Le scanner utilise ensuite `SONAR_TOKEN` dans son processus, sans afficher sa valeur. Les commandes ci-dessous ne constituent pas une preuve d'analyse tant qu'elles n'ont pas été exécutées.

Dans ce workspace, `tmp/step04/run_sonar_scan.ps1` importe le credential chiffré, place le token uniquement dans l'environnement du processus scanner, masque sa valeur dans le journal et efface la variable après l'analyse. La baseline a déjà été analysée. Le dernier candidat est dans `tmp/step04/candidate_git/` au commit local isolé `f054aeb` ; après régénération de la couverture et synchronisation des XML, lancer `powershell -NoProfile -File tmp/step04/run_sonar_scan.ps1 candidate`. Ce script écrit `tmp/step04/sonar_candidate.log`, ignoré par Git. Le scan final a retourné 0 avec `QUALITY GATE STATUS: PASSED`.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check api src scripts tests app.py
.\.venv\Scripts\python.exe -m black --check api src scripts tests app.py
$env:COVERAGE_FILE = 'tmp/step04/.coverage'
.\.venv\Scripts\python.exe -m pytest --cov=. --cov-config=.coveragerc --cov-branch --cov-report=xml:coverage.xml --cov-report=html:tmp/step04/htmlcov --junitxml=pytest-report.xml -rs

Copy-Item coverage.xml tmp/step04/candidate_git/coverage.xml
Copy-Item pytest-report.xml tmp/step04/candidate_git/pytest-report.xml
powershell -NoProfile -File tmp/step04/run_sonar_scan.ps1 candidate
if ($LASTEXITCODE -ne 0) { throw "Scanner ou Quality Gate en échec : $LASTEXITCODE" }
```

La commande ci-dessus analyse le candidat uniquement. Le worktree historique au commit `18cd301` a déjà été analysé avec `sonar.projectVersion=18cd301`. La définition *Previous version* et le Git blame du worktree candidat permettent à Cloud de classer le nouveau code. Les commits locaux ont été autorisés par Mehdi pour ce worktree isolé ; `main` n'a pas été commis ni réinitialisé. Pour les analyses futures, garder l'historique Git complet, synchroniser les XML avec le code candidat et conserver cette baseline. [Documentation de la baseline](https://docs.sonarsource.com/sonarqube-cloud/managing-your-projects/project-analysis/configuring-new-code-calculation), [exigences SCM](https://docs.sonarsource.com/sonarqube-cloud/analyzing-source-code/scanners/scanner-environment/verifying-code-checkout-step).

## Couverture et future CI

La suite finale donne **170 tests réussis, 11 ignorés, 0 échec**. La couverture réelle du nouveau code dans Cloud est **80,0433 %** ; la couverture globale Cloud est **52,8 %**. Le [diagnostic local initial](../reports/mlops_step04_evidence/local_changed_lines_coverage.json) concernait l'état de préparation avant ces tests et ne remplace pas la métrique Cloud. Les fixtures légères ont exercé MLflow, les imports, le dashboard, les PDF et les contrôles de sécurité. La marge au-dessus du seuil de 80 % est faible : régénérer les rapports et relancer le gate après tout changement. Les 11 tests ignorés restent liés aux corpus bruts et à `cv2` absents.

Un runner **GitHub-hosted** peut joindre `sonarcloud.io` et évite le risque d'un runner sur le PC personnel. Le futur workflow devra utiliser `actions/checkout` avec `fetch-depth: 0`, Python 3.11, les dépendances verrouillées, Ruff, Black, Pytest, les deux XML, puis le scanner avec attente du Quality Gate et un contrôle complémentaire `new_violations=0`. Il ne verra les commits locaux isolés qu'après un push autorisé. Le plan Free n'analyse que `main` et les PR vers `main`. Pour un projet lié au dépôt, l'authentification sans token (*secretless analysis*) peut être étudiée ; sinon, un administrateur du dépôt doit créer le secret GitHub `SONAR_TOKEN` sans l'exposer aux PR non fiables. Aucun workflow, runner ou push n'est créé ici. [Guide GitHub Actions SonarQube Cloud](https://docs.sonarsource.com/sonarqube-cloud/analyzing-source-code/ci-based-analysis/github-actions-for-sonarcloud).
