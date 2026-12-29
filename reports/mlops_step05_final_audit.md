# Étape 5 — Audit final JMeter, non-régression et qualité

**Date :** 29 décembre 2026. **Périmètre :** performance locale, contrat API, intégrité ML, tests Python et SonarQube Cloud Free. Aucun déploiement, push ou commit sur `main`.

## État Git et préservation

- `main` reste sur `18cd301d8d08ca6352064eaa87a604bba8a03561`. Baseline Sonar historique inchangée (`previous_version=18cd301`).
- Référence validée de l'étape 4 : worktree candidat `f054aeb0528215dcdfa1631551ef3f0a409af9c1`. Un seul nouveau commit **local et isolé**, `d1ff81a7b130309baa6950a7e72acf34af1c8145`, porte les changements de l'étape 5 pour l'analyse SCM. Aucun push.
- Le différentiel Python par rapport à `f054aeb` est limité à `api/main.py`, `api/database.py` et `src/tactical_simulation.py`. `src/models_gbdt.py` a été restauré à son contenu de l'étape 4. `performance/check_results.py`, `performance/test.jmx` et les tests `test_step05_*` s'ajoutent ; `sonar-project.properties` inclut le contrôleur sans changer les exclusions ni le gate. La collection Postman du workspace contient la mise à jour de sécurité antérieure ; l'étape 5 n'en change ni les routes ni les payloads.
- Les [16 empreintes historiques](mlops_step05_evidence/integrity_final.json) sont identiques, y compris les sept joblib historiques, le champion MLflow (`1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870`), la base MLflow, CSV et splits : **16/16 PASS**. Les [33 fichiers JMeter déjà manifestés](mlops_step05_evidence/jmeter_files_sha256.json) sont également inchangés ; les [nouveaux fichiers du run final](mlops_step05_evidence/final_files_sha256.json) ont leur propre manifeste.

## Non-régression fonctionnelle et scientifique

| Aspect | Vérification réelle | Résultat |
| --- | --- | --- |
| Routes et contrats FastAPI, JWT, RBAC, watchlist et historiques | Diff de `api/main.py` et suite API/sécurité complète | Seul préchargement du champion ajouté ; tests PASS |
| Champion et modèles historiques | Tests de prédiction et d'intégrité ; 16 SHA-256 | Modèles conservés ; champion vérifié avant chaque appel |
| Cache d'estimateur | Test de réutilisation et corruption avec taille/mtime inchangés | Réutilisation validée, corruption rejetée ; aucune prédiction mise en cache |
| SQLite | Tests de changement/recréation de base et run JMeter final | 400 prédictions persistées, `integrity_check=ok`, WAL et `synchronous=FULL` |
| Streamlit et Postman | `app.py` identique à l'étape 4, collection JSON lisible, routes API stables, suite dashboard/API | Aucune suppression relevée ; pas de test manuel interactif du client |
| Explications SHAP | Comparaison 64/32 sur tirs hors entraînement ; test d'additivité | Probabilités identiques ; champion 32, historiques 64 |

Le passage global de 64 à 32 aurait changé le classement des explications des **GBDT historiques**. La [comparaison calibration/test](mlops_step05_evidence/compare_shap_holdout.jsonl) sur 16 tirs par modèle (WC : 7 calibration/9 test ; EPL : 9 calibration/7 test) a constaté un accord du facteur principal de **93,75 %** pour le champion, **81,25 %** pour le GBDT WC 2022 historique et **62,5 %** pour le GBDT EPL. Aucun renversement de signe significatif selon le seuil de 0,05 log-odds, mais les contributions diffèrent. Le budget **64 est donc restauré pour les modèles historiques** et **32 reste explicite pour le champion**. Les probabilités diffèrent au plus de `4,2e-17` et l'erreur d'additivité au plus de `1,1e-16` sur les tirs étudiés. Les explications du champion restent modifiées par rapport à l'étape 4 ; cette modification scientifique est assumée et mesurée. Les modèles linéaires et xT n'utilisent pas ce calcul SHAP non linéaire. Ce sous-échantillon ne garantit pas la stabilité du rang pour tous les tirs futurs.

La collection Postman utilise encore `wc_2022_360` dans sa requête xG d'exemple ; l'API accepte `mlflow_champion` via le même champ `model_key` si le package validé est configuré. L'interface Streamlit ne propose pas encore explicitement le champion dans son sélecteur ; son code est inchangé par l'étape 5. Cette limite d'interface ne touche pas le scénario JMeter ni les routes FastAPI.

## JMeter et gate de performance

Le scénario [test.jmx](../performance/test.jmx) est inchangé : JMeter 5.6.3, **20 utilisateurs**, **5 s** de montée, **10 itérations**, **20 connexions JWT**, **200 xG** `mlflow_champion`, **200 xT** `wc_2022`, **420 requêtes**. Configuration finale : deux workers Uvicorn préchargés, `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`, SQLite WAL avec `synchronous=FULL`, fond SHAP champion 32 et cache de l'estimateur validé.

| Run | xG P95 | xT P95 | Succès | Gate |
| --- | ---: | ---: | ---: | --- |
| Initial, 1 worker | 1 547,8 ms | 928,3 ms | 420/420 | FAIL P95 |
| Threads numériques à 1, 1 worker | 1 374,5 ms | 815,95 ms | 420/420 | FAIL P95 |
| Threads à 1, 2 workers | 994,9 ms | 648,4 ms | 420/420 | FAIL P95 |
| Fond 32, WAL, 2 workers — run 1 | 421,9 ms | 289,35 ms | 420/420 | PASS |
| Fond 32, WAL, 2 workers — run 2 | 364,9 ms | 158,95 ms | 420/420 | PASS |
| **Confirmation finale après restauration des historiques** | **275,65 ms** | **137,0 ms** | **420/420** | **PASS** |

Chaque run final a **0 % d'erreur** et **400 lignes de journal SQLite**. Les JTL et HTML sont sous `tmp/step05/run_*/`. Les [preuves du gate final](mlops_step05_evidence/gate_final_audit.json) et des [deux runs antérieurs](mlops_step05_evidence/gate_recheck_run1.json) sont issues des rapports réels. Le run final a été rejoué après la dernière correction susceptible d'affecter les performances ; aucun cache des valeurs répétées du benchmark n'est utilisé.

[check_results.py](../performance/check_results.py) impose sans option d'assouplissement les effectifs 20/200/200/420, le P95 JMeter **et** JTL ≤ 500 ms sur xG et xT, et le taux d'erreur ≤ 1 %. Il confronte les compteurs et erreurs JTL aux statistiques HTML. **15 tests synthétiques** couvrent PASS, dépassement, erreurs, données manquantes, latences/compteurs invalides et incohérences. Le [FAIL réel contrôlé](mlops_step05_evidence/gate_fail_control.json) retourne le code 1 ; les runs PASS retournent 0.

## Validation Python

| Contrôle | Résultat |
| --- | --- |
| `pip check` | PASS, aucune dépendance cassée |
| Ruff sur `api src scripts tests performance app.py` | PASS, 0 erreur |
| Black `--check` sur le même périmètre | PASS, 101 fichiers conformes |
| Pytest complet sur le code final exact | **191 PASS, 11 SKIP, 0 FAIL**, 2 avertissements |
| Couverture API lignes / branches | **94,73 % / 79,31 %** |
| Couverture `performance/check_results.py` lignes / branches | **91,84 % / 84,09 %** |
| Couverture globale lignes / branches | **54,14 % / 42,40 %** |

Les 11 tests ignorés concernent les corpus bruts StatsBomb/Wyscout et `cv2` absent ; aucun n'est compté comme réussi. Les [résultats JUnit](../pytest-report.xml), [Cobertura](../coverage.xml), HTML sous `tmp/step05/htmlcov_final_exact/` et le log `tmp/step05/pytest_final_exact.log` proviennent de l'exécution complète finale. La couverture globale reste limitée par les modules métier dépendant de ressources externes ; elle n'est pas présentée comme 80 %. Le seuil Sonar de 80 % porte sur le **nouveau code**.

## SonarQube Cloud Free

Projet existant `mehdi77-dev_football-tactical-ai`, organisation `mehdi77-dev`, gate Sonar Way, baseline historique et `sonar.qualitygate.wait=true` conservés. Le premier scan du commit `d1ff81a` a été traité avec succès côté Cloud mais son gate a **échoué à 79,0824 % de couverture du nouveau code** ; les cinq autres conditions étaient OK (ratings A, duplication 0 %, hotspots revus 100 %) et les nouvelles anomalies étaient 0. Les [métriques](mlops_step05_evidence/sonar_interim_measures.json) et le [gate](mlops_step05_evidence/sonar_interim_gate.json) sont sauvegardés. Ce scan utilisait un XML collecté pendant la dernière correction ; il n'est pas la validation finale.

Le **scan final du même commit** avec les XML exacts a été traité par le task `AaLDkCO3GaXeFWH4PXJq` (analyse `ac4a9c72-f159-4ac1-b533-7d0da6260993`) : scanner **exit 0**, task **SUCCESS**, **Quality Gate OK**. La [réponse du gate](mlops_step05_evidence/sonar_final_gate.json), les [métriques](mlops_step05_evidence/sonar_final_measures.json), les [métriques par fichier](mlops_step05_evidence/sonar_final_files.json), le [task](mlops_step05_evidence/sonar_final_task.json) et le [log](mlops_step05_evidence/sonar_final_scan_console.log) sont conservés. La baseline reste `18cd301` en mode `previous_version`.

| Mesure finale Cloud | Valeur réelle | Condition |
| --- | ---: | --- |
| Couverture du nouveau code | **80,8584 %** | PASS ≥ 80 % |
| Couverture lignes / branches du nouveau code | 81,1750 % / 79,7297 % | Information |
| Duplication du nouveau code | **0,0 %** | PASS ≤ 3 % |
| Nouvelles anomalies (`new_violations`) | **0** | PASS |
| Security / Reliability / Maintainability Rating | **A / A / A** | PASS |
| Nouveaux hotspots revus | **100 %** | PASS |

La liste API des six issues historiques renvoie `CLOSED/FIXED` pour chacune ; elle ne représente **pas** six nouvelles anomalies ouvertes. Aucun seuil, exclusion ou déplacement de baseline n'a été appliqué pour obtenir le PASS. Le premier scan FAIL reste archivé comme preuve d'un blocage effectif par `sonar.qualitygate.wait=true` (code scanner 1).

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check api src scripts tests performance app.py
.\.venv\Scripts\python.exe -m black --check api src scripts tests performance app.py
$env:COVERAGE_FILE = 'tmp/step05/.coverage_final_exact'
.\.venv\Scripts\python.exe -m pytest --cov=. --cov-config=.coveragerc --cov-branch --cov-report=xml:coverage.xml --cov-report=html:tmp/step05/htmlcov_final_exact --junitxml=pytest-report.xml -rs
powershell -NoProfile -File tmp/step05/run_current.ps1 -RunName run_unique -Workers 2 -Wal
.\.venv\Scripts\python.exe performance/check_results.py tmp/step05/run_unique
if ($LASTEXITCODE -ne 0) { throw 'Gate JMeter FAIL' }
# Après copie des XML dans le worktree candidat local ; token lu via DPAPI, jamais affiché :
powershell -NoProfile -File tmp/step04/run_sonar_scan.ps1 candidate
if ($LASTEXITCODE -ne 0) { throw 'Gate SonarQube FAIL' }
powershell -NoProfile -File tmp/step04/collect_sonar_cloud.ps1 candidate
```

## Verdict

**Étape 5 PASS ; GO pour préparer l'étape 6.** Le gate JMeter passe sur trois runs de la configuration finale, le run de confirmation après correction passe, la suite Python et le Quality Gate Cloud réel passent, et les 16 artefacts restent intacts. Ce GO ne vaut pas autorisation de déploiement public ; les contrôles CI/CD, image, sécurité opérationnelle et cloud restent à réaliser ultérieurement. L'étape 6 n'a pas été commencée.
