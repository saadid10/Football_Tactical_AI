# Étape 4 — SonarQube Cloud Free : rapport final

**Date :** 29 décembre 2026. **Verdict : PASS pour l'étape 4.** Le Quality Gate Sonar Way du projet `mehdi77-dev_football-tactical-ai` est **OK** après une analyse réelle du commit candidat isolé `f054aeb0528215dcdfa1631551ef3f0a409af9c1`. La couverture du nouveau code est **80,0433 %**, juste au-dessus du seuil de 80 %. Ce résultat valide l'analyse statique locale/Cloud de cette étape ; il ne constitue pas une autorisation de déploiement public. Mehdi réalisera JMeter manuellement, hors de cette mission.

Le [rapport avant le PASS](mlops_step04_evidence/cloud_report_before_gate_pass.md), le [rapport initial de l'option serveur local](mlops_step04_sonarqube_report.md), l'[audit de transition](mlops_step04_cloud_transition.md) et toutes les preuves intermédiaires sont conservés. Les anciennes mentions `PARTIAL` et `NO-GO` décrivent les états antérieurs.

## Architecture, baseline et configuration

- SonarQube Cloud **Free**, organisation `mehdi77-dev`, projet `mehdi77-dev_football-tactical-ai`, [dashboard réel](https://sonarcloud.io/dashboard?id=mehdi77-dev_football-tactical-ai). Aucun serveur SonarQube local, Docker, JDK serveur, abonnement ou carte bancaire.
- Scanner CLI **6.2.1.4610**, Java 21 provisionné par le scanner. Python **3.11.9**. `sonar-project.properties` cible `https://sonarcloud.io`, analyse `api/`, `src/`, `scripts/`, `app.py`, déclare `tests/` comme tests, importe `coverage.xml` et `pytest-report.xml`, et définit `sonar.qualitygate.wait=true`. Exclusions limitées aux environnements, caches, corpus, poids et autres fichiers générés. Aucun seuil, aucune exclusion métier ni définition du nouveau code n'a été changé pour obtenir le PASS.
- Baseline réelle : worktree Git détaché `tmp/step04/baseline_git/` au commit initial `18cd301d8d08ca6352064eaa87a604bba8a03561`, analysé comme `sonar.projectVersion=18cd301`. Définition Cloud du nouveau code : **Previous version**. Le candidat est analysé depuis `tmp/step04/candidate_git/` avec Git blame et des commits **locaux isolés** autorisés. `main` pointe toujours sur `18cd301`. Aucun push.
- Le token reste dans `tmp/step04/sonarcloud.credential.xml`, chiffré par Windows DPAPI, ignoré par Git. Le script de scan le place dans l'environnement du seul processus et masque sa valeur dans le journal. Aucun token ne figure dans les rapports ou la configuration.
- Mesure Cloud : **17 421 lignes de code** (`ncloc`), sous le quota privé Free de 50 000 LOC communiqué par Mehdi. Le quota restant de l'organisation doit être consulté dans l'interface Cloud si d'autres projets sont ajoutés.

## Analyses réelles et blocage automatique

| Révision et étape | Couverture nouveau code | Gate | Sortie scanner |
| --- | ---: | --- | ---: |
| `18cd301`, baseline historique | sans objet | `NONE` | 1 (gate non calculé) |
| `91d7eb5`, premiers tests de reprise | 46,9 % | `ERROR` | 1 |
| `77857ec`, MLflow/imports synthétiques | 62,9 % | `ERROR` | 1 |
| `747db6f`, saison/dashboard synthétiques | 70,1 % | `ERROR` | 1 |
| `4d79c25`, gardes et dashboard | 76,9 % | `ERROR` | 1 |
| `14e340b`, PDF et vérificateur historique | 79,1 % | `ERROR` | 1 |
| `15e0049`, première extension HTTP PDF | 79,4 % | `ERROR` | 1 |
| **`f054aeb`, gardes champion/admin et erreurs PDF** | **80,0433 %** | **`OK`** | **0** |

Les échecs intermédiaires ont réellement bloqué le scanner. Une tentative sur `15e0049` n'a produit aucune analyse à cause d'une erreur DNS temporaire `api.sonarcloud.io` ; le même scan a été relancé sans changement et a produit le résultat 79,4 %. La résolution DNS, TCP 443 et HTTPS ont ensuite été vérifiées. Le PASS final porte sur la même baseline et le même projet Cloud. Aucun projet de démonstration séparé n'a été nécessaire pour établir le blocage : les FAIL du projet réel, sans vulnérabilité artificielle, donnent la preuve du code de sortie non nul. La [preuve du scanner PASS](mlops_step04_evidence/cloud_candidate_scanner_pass.log) montre `QUALITY GATE STATUS: PASSED` et `EXECUTION SUCCESS`.

### Six conditions Sonar Way finales

| Condition sur le nouveau code | Mesure Cloud | Seuil | Statut |
| --- | ---: | ---: | --- |
| Reliability Rating | A | A | OK |
| Security Rating | A | A | OK |
| Maintainability Rating | A | A | OK |
| Coverage | **80,0433 %** (affichage 80,0 %) | ≥ 80 % | OK |
| Duplicated Lines Density | **0,0 %** | ≤ 3 % | OK |
| Security Hotspots Reviewed | **100 %** | 100 % | OK |

L'API Cloud renvoie en outre **`new_violations=0`**, 0 bug, 0 vulnérabilité, 0 code smell et 0 hotspot non traité. Les six problèmes initiaux sont `CLOSED/FIXED`, sans marquage artificiel d'un hotspot comme sûr. Cette vérification de zéro nouvelle anomalie est complémentaire au gate Sonar Way, qui ne l'impose pas directement par ses notes A.

### Mesures détaillées finales

| Mesure | Valeur réelle |
| --- | ---: |
| Couverture nouveau code, lignes + conditions | **80,04326663061114 %** |
| Couverture lignes du nouveau code | 80,23335621139327 % |
| Couverture branches du nouveau code | 79,33673469387755 % |
| Nouvelles lignes exécutables / non couvertes | 1 457 / 288 |
| Nouvelles conditions non couvertes | 81 |
| Couverture globale lignes + conditions | 52,8 % |
| Couverture globale lignes / branches | 55,8 % / 43,3 % |
| Duplication globale / nouveau code | 0,0 % / 0,0 % |
| Complexité cyclomatique / cognitive | 2 825 / 3 857 |
| Dette technique / ratio | 0 minute / 0,0 % |
| Lignes de code analysées | 17 421 |

Le task Cloud final `AaLCcad4pZo8_JfRFJ28` est `SUCCESS`, analysis ID `ae99471a-c6c5-4631-abc8-311e34cacedd`. La [réponse du gate](mlops_step04_evidence/cloud_candidate_gate_pass.json), les [mesures](mlops_step04_evidence/cloud_candidate_measures_pass.json), les [mesures par fichier](mlops_step04_evidence/cloud_candidate_files_pass.json), les [issues](mlops_step04_evidence/cloud_candidate_all_issues_pass.json) et le [task](mlops_step04_evidence/cloud_candidate_task_pass.json) sont des réponses réelles de l'API Cloud. Aucune capture d'écran n'est revendiquée.

## Corrections et tests

Les six anomalies de la première analyse ont été corrigées : secret de probe retiré de `scripts/step03_http_probe.py`, chemins des artefacts confinés dans `src/artifacts.py`, graine de silhouette fixée dans `src/scouting_per90.py`, comparaisons flottantes corrigées dans `src/tactical_autopsy.py` et `src/tactical_simulation.py`. La fonction de contrôle saisonnier a également été corrigée pour lire la chaîne formatée du dashboard ; l'absence du tracking Metrica donne désormais un message contrôlé dans `app.py`. Les modèles et fonctions métier historiques restent en place.

La reprise a ajouté des tests substantiels, sans corpus externe : imports 360° et saison sur fixtures synthétiques, manifestes et splits, entraînements MLflow synthétiques dans SQLite **temporaire** avec gate PASS/FAIL, évaluation EPL synthétique, vérificateurs saisonniers, parcours Streamlit, exports PDF réels, routes PDF HTTP, gardes du champion et du bootstrap administrateur. Les tests négatifs utilisent des copies temporaires. Les sept tests MLflow précédemment présents et les 11 tests ignorés ont été conservés.

Dernière exécution complète : **170 réussis, 11 ignorés, 0 échec, 2 avertissements**, en 165,47 s. Les ignorés correspondent aux corpus StatsBomb/Wyscout bruts ou à `cv2` absent ; ils ne sont pas comptés comme réussis. `pip check` : aucune incompatibilité. Ruff : **0 erreur**. Black : **96 fichiers conformes**. Les rapports `coverage.xml`, `pytest-report.xml` et HTML (`tmp/step04/htmlcov_cloud_iteration9/`) sont réels. Les XML racine et worktree candidat ont des SHA-256 identiques. La [couverture locale détaillée par fichier](mlops_step04_evidence/coverage_pass_by_module.txt) donne **93 % pour `api/`, 54 % pour `src/`, 44 % pour `scripts/`, 45 % pour `app.py` et 53 % pour l'ensemble** (lignes et branches combinées). Le seuil de 80 % concerne seulement le **nouveau code** selon la baseline Cloud, sans dissimuler la couverture historique plus faible.

## Intégrité et limites

Le [contrôle d'intégrité après le PASS](mlops_step04_evidence/integrity_after_gate_pass.json) donne **16/16 SHA-256 identiques** : sept joblib historiques, champion MLflow (`1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870`), base MLflow, CSV, splits et autres artefacts suivis. Aucun champion n'a été réentraîné ou remplacé. `main` et la baseline sont restés au commit initial. Le dernier commit est dans le worktree candidat uniquement. Le serveur API temporaire des tests HTTP a été arrêté.

La marge du gate est étroite (**0,0433 point**). Tout changement ultérieur devra régénérer la couverture et repasser le gate ; ce PASS ne couvre pas de futures modifications. Les modules vidéo, scouting et corpus externes restent partiellement testés ; la couverture globale de 52,8 % ne satisfait pas l'objectif complémentaire de 80 %. Le projet Cloud créé manuellement n'est pas encore lié au dépôt GitHub de Saad, et aucun workflow GitHub Actions n'a été créé. Un runner GitHub hébergé peut joindre SonarQube Cloud ; il faudra un checkout avec historique complet, les dépendances verrouillées, les XML et un secret `SONAR_TOKEN` placé dans les secrets GitHub selon les droits du propriétaire, sans exposer ce secret aux PR non fiables. Aucun runner auto-hébergé sur le PC de Mehdi n'est requis.

## Commandes de reproduction

```powershell
# Depuis C:\Users\Mahdi\Desktop\Football_Tactical_AI
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check api src scripts tests app.py
.\.venv\Scripts\python.exe -m black --check api src scripts tests app.py
$env:COVERAGE_FILE = 'tmp/step04/.coverage_cloud_iteration9'
.\.venv\Scripts\python.exe -m pytest --cov=. --cov-config=.coveragerc --cov-branch --cov-report=xml:coverage.xml --cov-report=html:tmp/step04/htmlcov_cloud_iteration9 --junitxml=pytest-report.xml -rs
# Le worktree candidat f054aeb contient déjà les mêmes sources et tests.
Copy-Item coverage.xml tmp/step04/candidate_git/coverage.xml
Copy-Item pytest-report.xml tmp/step04/candidate_git/pytest-report.xml
powershell -NoProfile -File tmp/step04/run_sonar_scan.ps1 candidate
if ($LASTEXITCODE -ne 0) { throw 'Quality Gate SonarQube Cloud en échec' }
powershell -NoProfile -File tmp/step04/collect_sonar_cloud.ps1 candidate
```

Le fichier DPAPI local doit exister sous le même compte Windows ; **ne jamais afficher le token ni le copier dans Git**. La configuration de `sonar-project.properties` est documentée dans [le guide Cloud](../docs/mlops_step04_sonarqube_cloud.md). Aucune commande JMeter, Docker ou déploiement n'a été lancée à cette étape.
