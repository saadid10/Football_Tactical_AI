# Étape 5 — JMeter 5.6.3 et optimisation des performances

**État final au 29 décembre 2026 : PASS.** Les contrôles JMeter et Python ont passé sur le code final ; le Quality Gate SonarQube Cloud réel a également passé à **80,8584 %** de couverture du nouveau code. Aucun commit sur main, push, travail d'étape 6 ou déploiement.

## Scénario inchangé et preuves initiales

Le plan [test.jmx](../performance/test.jmx) est resté inchangé : 20 utilisateurs, ramp-up 5 s, 10 itérations, 20 connexions JWT, 200 prédictions `mlflow_champion` xG et 200 prédictions `wc_2022` xT. Chaque essai ci-dessous totalise 420 requêtes. Les trois essais initiaux et leurs HTML/JTL sont préservés sous `tmp/step05/` ; le [manifeste SHA-256](mlops_step05_evidence/jmeter_files_sha256.json) enregistre leurs fichiers ainsi que les nouveaux essais.

| Essai réel | Workers | Réglages | xG P95 | xT P95 | Réussites |
| --- | ---: | --- | ---: | ---: | ---: |
| `run_20261229_172112` | 1 | initial | 1 547,8 ms | 928,3 ms | 420/420 |
| `run_optimized_20261229_173005` | 1 | OMP/OPENBLAS/MKL = 1 | 1 374,5 ms | 815,95 ms | 420/420 |
| `run_2workers_20261229_173502` | 2 | mêmes variables | 994,9 ms | 648,4 ms | 420/420 |
| `run_cache_2workers_20261229` | 2 | cache champion vérifié | 832,9 ms | 704,2 ms | 420/420 |
| `run_cache_db_2workers_20261229` | 2 | + initialisation SQLite amortie | 771,55 ms | 429,0 ms | 420/420 |
| `run_prewarm_shap16_2workers_20261229` | 2 | + fond SHAP 16 et préchargement | 507,25 ms | 445,1 ms | 420/420 |
| `run_prewarm_shap32_2workers_20261229` | 2 | + fond SHAP 32 et préchargement, sans WAL | 584,4 ms | 569,0 ms | 420/420 |
| **`run_prewarm_shap32_wal_2workers_20261229`** | **2** | **fond 32, préchargement, SQLite WAL FULL** | **421,9 ms** | **289,35 ms** | **420/420** |
| **`run_prewarm_shap32_wal_repeat_20261229`** | **2** | **configuration identique, répétition** | **364,9 ms** | **158,95 ms** | **420/420** |
| **`run_final_audit_20261229`** | **2** | **champion fond 32, historiques fond 64, WAL FULL** | **275,65 ms** | **137,0 ms** | **420/420** |

Les autres essais intermédiaires, y compris trois et quatre workers, restent aussi sous `tmp/step05/`. Ils ne sont pas déclarés PASS si un endpoint dépasse 500 ms. Le plan JMeter, ses paramètres, ses payloads et les seuils n'ont pas été changés.

## Profilage et modifications appliquées

- [Profil initial](../tmp/step05/profile_initial.txt) : le rechargement du champion coûtait environ **79 ms par requête xG** ; le calcul SHAP exact sur 64 fonds environ **58 ms**. L'inférence xT directe est inférieure à 1 ms. Les appels JWT sont négligeables ; la lecture utilisateur SQLite a une médiane d'environ **1,4 ms**, l'écriture du journal d'environ **6,7 ms** en local. Le P95 xT élevé sous charge reflétait surtout la concurrence et l'attente pendant les calculs xG.
- `src/tactical_simulation.py` réutilise désormais l'estimateur champion désérialisé **par version d'artefact**. `corpus_paths` revérifie le SHA-256 et les métadonnées à chaque requête avant tout usage, y compris si le fichier est corrompu avec taille et mtime inchangés. Aucun cache des valeurs de tir ou des réponses du benchmark.
- `api/database.py` évite de refaire le DDL/seed SQLite à chaque lecture utilisateur et écriture de prédiction, tout en détectant le changement ou la recréation de base temporaire. Le seed des comptes de test utilise `INSERT OR IGNORE` pour éviter une course entre workers. Le mode WAL est **opt-in** avec `FOOTBALL_AI_SQLITE_WAL=1`; le mode `synchronous=FULL` a été vérifié, sans affaiblissement de la durabilité SQLite.
- `api/main.py` vérifie et précharge le champion configuré dans chaque worker avant les requêtes concurrentes. Aucun réentraînement au démarrage. La vérification JWT, les explications SHAP, les réponses xG/xT et la journalisation restent actives.
- L'explication locale du **champion uniquement** utilise un fond SHAP déterministe de **32 tirs**. La valeur par défaut de `src/models_gbdt.py` reste **64** pour les modèles GBDT historiques, les scripts d'entraînement et les autres appels. Les **512 coalitions** des neuf features restent évaluées exactement ; les probabilités finales ne changent pas et l'additivité des contributions reste numérique. Le fond 16 était plus rapide, mais 32 est le plus représentatif des fonds testés respectant le P95 avec WAL.

Sur les **24 mêmes tirs variés de la partition train**, [la comparaison SHAP](mlops_step05_evidence/compare_shap_16_32.jsonl) donne :

| Comparaison | Écart moyen absolu par contribution (log-odds) | Écart maximal | Inversions de signe significatives | Accord du facteur n°1 | Recouvrement moyen top 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 vs 64 | 0,0380 | 0,1476 | 0 / 126 | 83,3 % | 88,9 % |
| 16 vs 32 | 0,0588 | 0,2298 | 2 / 127 | 87,5 % | 87,5 % |

Une contribution est dite significative ici si sa valeur absolue est ≥ 0,05 log-odds dans les deux comparaisons. Les probabilités diffèrent au plus de `5,6e-17`; l'erreur d'additivité est au plus `1,1e-16`. Les contributions et baselines peuvent néanmoins changer avec le choix du fond : ce compromis doit rester documenté comme une modification des explications, même si le xG prédit reste identique.

## Contrôle bloquant et persistance

[check_results.py](../performance/check_results.py) lit `results.jtl` **et** `html/statistics.json`. Il impose exactement 20/200/200 échantillons, 420 au total, vérifie les codes HTTP, les succès, la cohérence des erreurs, un taux d'erreur ≤ 1 % et les P95 JMeter **et** JTL ≤ 500 ms pour xG et xT. Les seuils sont constants, sans option CLI pour les assouplir. Les [15 tests ciblés](../tests/test_step05_results_gate.py) de ce contrôleur ont passé, avec cas PASS, latence FAIL, cardinalité FAIL, taux d'erreur FAIL, données manquantes ou invalides et compteurs incohérents.

Le contrôleur a retourné **code 0** pour [run PASS 1](mlops_step05_evidence/gate_pass_run1.json) et [run PASS 2](mlops_step05_evidence/gate_pass_run2.json), et **code 1** pour un [essai réel FAIL contrôlé](mlops_step05_evidence/gate_fail_control.json) à 584,4 / 569,0 ms. Chaque base des deux runs PASS a `PRAGMA integrity_check=ok`, `journal_mode=wal`, `synchronous=2` (`FULL`) et **400 lignes** dans `prediction_logs`. La journalisation n'a pas été désactivée.

Le [contrôle SHA-256 final](mlops_step05_evidence/integrity_step05.json) retrouve **16/16 artefacts identiques**, dont les sept modèles historiques, le champion MLflow, sa base, les CSV et splits. Les trois rapports initiaux n'ont pas été supprimés ou écrasés. Les nouveaux JTL et HTML sont sous leurs dossiers `tmp/step05/run_*` respectifs.

## Reproduction et tâches restantes

```powershell
# Même plan ; base neuve, uniquement en local. Le script accepte le chemin JMeter 5.6.3.
powershell -NoProfile -ExecutionPolicy Bypass -File tmp/step05/run_current.ps1 -RunName run_unique -Workers 2 -Wal
.\.venv\Scripts\python.exe performance/check_results.py tmp/step05/run_unique
if ($LASTEXITCODE -ne 0) { throw 'Quality Gate performance en échec' }
```

Le script de run règle `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` et `MKL_NUM_THREADS` à 1, injecte le package champion local, active les comptes de démonstration **uniquement dans une base SQLite temporaire**, attend le démarrage des deux workers, puis exécute `performance/test.jmx` en mode non graphique. Il n'ouvre que `127.0.0.1:8000` et arrête les processus de test. Les logs et bases restent sous `tmp/step05/`.

La suite complète sur le code final donne **191 réussites, 11 tests ignorés, aucun échec** ; `pip check`, Ruff et Black passent. `coverage.xml` et `pytest-report.xml` sont régénérés avec couverture des lignes et branches. Le scan Cloud initial a trouvé 79,0824 % de couverture du nouveau code (gate FAIL sur cette seule condition) ; le nouveau scan du même commit avec le XML final exact donne **80,8584 % et Quality Gate PASS**. Les six conditions Sonar Way sont validées, dont 0 nouvelle anomalie, 0 % de duplication et 100 % des hotspots revus. L'étape 5 est **PASS** et l'étape 6 peut être préparée ultérieurement.

## Audit final complémentaire

Le [run de confirmation](mlops_step05_evidence/gate_final_audit.json) avec le plan et les seuils inchangés donne **xG P95 275,65 ms**, **xT P95 137,0 ms**, **20/200/200 requêtes**, **420/420 réussies** et **0 % d'erreur**. Sa base temporaire contient **400 journaux de prédiction**, `integrity_check=ok`, WAL et `synchronous=FULL`. Les deux runs PASS antérieurs passent encore avec le contrôleur renforcé. Les 33 fichiers JMeter du manifeste initial, dont les anciens rapports HTML/JTL et `test.jmx`, ont tous conservé leur SHA-256.

La [comparaison hors entraînement](mlops_step05_evidence/compare_shap_holdout.jsonl) évalue 16 tirs des partitions calibration/test par modèle, sur les fonds 64 et 32 :

| Modèle | Écart moyen absolu des contributions | Écart maximal | Inversions de signe significatives | Accord du facteur n°1 | Recouvrement top 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Champion WC 2022 | 0,0367 | 0,1658 | 0/91 | 93,75 % | 93,75 % |
| GBDT historique WC 2022 | 0,0463 | 0,2015 | 0/93 | 81,25 % | 87,5 % |
| GBDT historique EPL 2015/16 | 0,0835 | 0,1796 | 0/36 | 62,5 % | 100 % |

Les probabilités diffèrent au plus de `4,2e-17` et l'erreur d'additivité au plus de `1,1e-16` sur ces échantillons. Le changement de rang du facteur principal pour EPL justifie la restauration du fond **64** pour les modèles historiques. Le champion seul conserve le fond **32**. Les modèles linéaires xG et xT ne passent pas par cette fonction SHAP non linéaire.

Le contrôleur JMeter possède désormais **15 tests synthétiques positifs et négatifs** : manque de fichiers ou colonnes, latences invalides, compteurs fractionnaires/négatifs/non finis, incohérence entre JTL et statistiques, cardinalité, erreurs et dépassement du P95. Les seuils restent fixes. Le [contrôle final des artefacts](mlops_step05_evidence/integrity_final.json) confirme **16/16 SHA-256 identiques**. Le détail du résultat Sonar et le verdict figurent dans [l'audit final](mlops_step05_final_audit.md).
