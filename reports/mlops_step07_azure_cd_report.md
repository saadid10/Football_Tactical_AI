# Étape 7 — audit et préparation du Continuous Deployment Azure

Date : 30 décembre 2026. **Verdict : PARTIAL — CD préparé localement, aucun run distant ni version déployée vérifiés.** Le déploiement manuel Azure et son `/health` HTTP 200 sont des informations fournies par Mehdi ; aucun accès à la VM n'a été utilisé dans cet audit.

## État initial et décisions

- Workspace : branche `mlops/ci-cd`, commit local `a22d7e426710e9329a61bf0fe8c7030cd17ef525`. Des modifications documentaires d'étape 6 et des fichiers de preuve non suivis préexistaient ; ils ont été conservés. Aucun commit, push ou merge.
- Étape 6 : [run 52658368805, tentative 2](https://github.com/saadid10/Football_Tactical_AI/actions/runs/52658368805), six jobs verts sur `main` `7231b7a…` (selon preuves locales du rapport d'étape 6). Les six jobs et leurs seuils sont conservés. Le job Docker ne publiait aucune image.
- Infrastructure cible déclarée : VM `vm-football-ai` dans `rg-football-tactical-ai`, volume `football-ai-data`, conteneur `football-tactical-ai`, `.env` sous `/home/azureuser/football-deployment/`, Caddy HTTPS et liaison FastAPI hôte `127.0.0.1:8000`.
- Le nouveau job ne s'active que sur un **push de `main`**, après succès explicite de `code_quality`, `unit_tests`, `sonarqube_cloud`, `mlflow`, `jmeter`, `docker`. PR et lancement manuel gardent les six contrôles mais ne publient ni ne déploient.

## Fichiers préparés

| Fichier | Rôle |
|---|---|
| `.github/workflows/ci-cd.yml` | Publication GHCR de l'image réellement testée, puis job Azure OIDC et Run Command. |
| `Dockerfile` | Label OCI liant le package GHCR au dépôt source. |
| `sonar-project.properties` | Ajoute les nouveaux scripts `deployment/` au périmètre analysé, sans modifier la baseline, les exclusions ou le gate. |
| `deployment/azure/remote_deploy.py` | Précontrôles VM, verrou, sauvegarde SQLite, basculement, vérification HTTPS/champion, rollback automatique. |
| `deployment/azure/remote_rollback.py` | Retour manuel au conteneur précédent avec sauvegarde SQLite préalable. |
| `deployment/azure/check_run_command.py` | Exige le marqueur final exact (commit, digest, SHA du modèle) dans la réponse Azure. |
| `tests/test_azure_deployment.py` | Fixtures synthétiques : arguments immuables, volume/port, backup WAL, succès/échec Azure. |
| `docs/mlops_step07_azure_cd.md` | Configuration Azure/GitHub/GHCR, preuves du premier run, rollback et restauration. |

## Chaîne de confiance et sécurité

L'image est construite une seule fois dans le job Docker, testée via JWT, xG, xT et SQLite, puis retaguée sans rebuild. Le job compare l'image ID avant/après le tag, refuse l'écrasement du tag `sha-<commit>`, pousse avec le `GITHUB_TOKEN` limité à `packages:write`, récupère `image@sha256:…` et revérifie l'image ID après pull. Le job Azure reçoit ce digest exact ainsi que le SHA du champion sorti de MLflow. La VM vérifie le digest et l'ENV `FOOTBALL_AI_CHAMPION_SHA256` avant le basculement, puis exécute `scripts.ci_verify_package` dans le conteneur démarré.

Le script distant échoue si la tête de `main` a changé, si le conteneur actuel ne monte pas `football-ai-data`, si le port n'est pas lié uniquement à `127.0.0.1:8000`, si `.env` ou SQLite manque, ou si l'espace disque est insuffisant. Le verrou `flock` évite les basculements concurrents. La sauvegarde utilise l'API `sqlite3.backup()`, compatible avec les écritures WAL ; elle est validée par `PRAGMA integrity_check` et la présence des comptes. Le conteneur antérieur reste arrêté comme candidat de rollback. Aucun secret n'est transmis à Azure Run Command ; l'authentification GHCR privée est provisionnée **sur la VM** et l'authentification Azure CI utilise OIDC.

La stratégie ne modifie pas Caddy, le certificat, le volume, le `.env`, les modèles historiques, la base MLflow ou les seuils Sonar/JMeter/ML. Les valeurs de production forcent la désactivation des comptes de démonstration et de l'inscription publique. Le port 8000 reste lié au loopback. Le rôle Azure OIDC est attribué seulement à la VM ; Run Command donne néanmoins une capacité d'exécution root sur cette VM, donc la protection de `main` et du workflow est essentielle.

## Contrôles locaux réellement exécutés

| Contrôle | Résultat |
|---|---|
| Structure YAML | 7 jobs lus ; `deploy_azure.needs` contient les 6 jobs attendus. |
| Tests ciblés Azure finaux | **21 passed**, 0 échec ; couverture lignes/branches `deployment/` **81 %** après les derniers contrôles de permissions et de portabilité. |
| Suite Pytest complète avant le dernier ajustement du rollback | **223 passed, 11 skipped, 0 failed**, 3 subtests réussis et 2 avertissements tiers ; 222,26 s. Les 11 ignorés concernent les corpus bruts absents et `cv2`. |
| Ruff, Black et dépendances | **PASS** sur tout le périmètre CI ; Black : 110 fichiers conformes ; `pip check` : aucune dépendance cassée. |
| Azure OIDC / Run Command réel | **NON VÉRIFIÉ** : identité, permissions et premier run à configurer. |
| Publication GHCR réelle | **NON VÉRIFIÉE** : aucun push autorisé. |
| Sauvegarde et rollback sur la VM | **NON VÉRIFIÉS** ; seul un test synthétique SQLite/WAL a été exécuté. |
| Version publique post-déploiement | **NON VÉRIFIÉE** : aucun déploiement automatique réalisé. |

Un premier essai de test local a échoué à l'import de `fcntl` sous Windows ; l'import a été déplacé dans la seule fonction exécutée sur Ubuntu. Un second essai a révélé que `chmod(0600)` n'est pas représenté de la même manière par `stat()` sous Windows ; l'assertion de permissions est maintenant conditionnée à POSIX. Le venv Python 3.11 ne fonctionne qu'hors du sandbox local de cette session ; les vérifications ont été exécutées via ce venv. Après la suite complète, un petit ajustement a fait reprendre au rollback manuel la politique de redémarrage précédente. Son premier contrôle ciblé a donné **19 passés, 1 échec de test** car le message attendu avait changé ; l'assertion a été corrigée. Les contrôles suivants ont aussi renforcé les permissions du credential GHCR et des backups. Le **contrôle ciblé final donne 21 passés, 0 échec, 81 %**. La suite complète n'a pas été répétée après ces ajustements localisés. Aucun run CI distant n'a été lancé.

## Preuves nécessaires avant PASS

1. Identité managée dédiée, credential fédéré `repo:saadid10/Football_Tactical_AI:environment:production`, rôle VM limité et variables GitHub configurés par les administrateurs ; preuve de portée du rôle et des protections de `main`.
2. Package GHCR **privé** créé par le premier push autorisé, avec tag de commit, digest et image ID identique au smoke test Docker ; authentification en lecture seule préparée sur la VM.
3. Run GitHub Actions réel : **7/7 jobs SUCCESS**, gates Sonar, MLflow, JMeter inchangés et `FOOTBALL_DEPLOY_OK` exact. Un échec RBAC ou de précontrôle doit rester FAIL, sans élargissement automatique des permissions.
4. Vérification VM : `docker inspect` doit retourner le digest du job, santé Docker healthy, liaison `127.0.0.1:8000`, volume `football-ai-data`, package champion au SHA CI et fichier d'état correspondant au commit.
5. Vérification HTTPS publique `/health` et `/models`, base SQLite et comptes conservés, backup SQLite valide. Tester un rollback contrôlé en maintenance avant d'affirmer sa fiabilité opérationnelle.

Les commandes exactes et les étapes d'interface sont dans [le guide](../docs/mlops_step07_azure_cd.md). **Ne pas déclarer l'étape 7 PASS avant ces preuves.** Prometheus/Grafana n'ont pas été commencés.

## Reproduction locale et limites

Depuis la racine du dépôt, dans le venv Python 3.11 validé :

```powershell
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m ruff check api src scripts tests performance deployment app.py
.venv\Scripts\python.exe -m black --check api src scripts tests performance deployment app.py
.venv\Scripts\python.exe -m pytest tests/test_azure_deployment.py --cov=deployment --cov-branch --cov-report=term -q
.venv\Scripts\python.exe -m pytest -q -rs
git diff --check
git status --short --branch
```

Dernier contrôle ciblé après le contrôle de disque : **21 passed**, couverture `deployment/` **81 %** (lignes et branches combinées), Ruff et Black PASS. La suite complète **223 passed, 11 skipped** a été exécutée avant les derniers ajustements localisés des scripts et tests Azure ; elle n'a pas été répétée à la fin. `git diff --check` sort avec code 0 ; Git affiche seulement des avertissements de conversion LF/CRLF sur des fichiers texte. Les fichiers préexistants modifiés/non suivis de l'étape 6 et des preuves n'ont pas été supprimés.

La compatibilité effective du rôle RBAC personnalisé, du premier `docker manifest inspect` sur un package GHCR encore absent, de la configuration Docker manuelle réelle et du retour HTTPS depuis la VM **ne peuvent pas être prouvés localement**. Tout échec reste bloquant ; le premier run distant doit confirmer ces hypothèses sans modifier les Quality Gates. Aucun changement n'a été fait dans `models/`, les datasets, le champion MLflow ou la base historique.
