# Étape 2 — MLflow Tracking, Registry et validation automatique xG

**Date :** 28 décembre 2026 · **Responsable MLOps :** Mehdi El Meskini · **Référence Git :** `18cd301d8d08ca6352064eaa87a604bba8a03561` · **Verdict : PASS pour l'étape 2 locale.** Le champion est expérimental ; l'audit de l'étape 1 maintient le **NO-GO pour une exposition publique** de l'API. Aucun commit, push, déploiement, téléchargement de corpus brut ni modification des composants métier n'a été effectué.

## 1. État de départ et préservation

Au début de cette étape, `git status --short --branch` montrait `main...origin/main` et uniquement `reports/mlops_step01_audit.md` non suivi, créé lors de l'étape 1. Le dépôt était au commit annoncé. Les sept joblib historiques ont été comparés au manifeste **avant** entraînement, puis recalculés **après chacun des runs PASS et FAIL**. Résultat : **7/7 SHA-256 identiques**. Les nouveaux modèles vivent exclusivement dans `tmp/step02/`, ignoré par Git. Le CSV WC et `split.json` sont restés aux SHA attendus ; ni `models/`, ni les rapports historiques, ni SQLite API historique n'ont été modifiés.

| Joblib historique | SHA-256 avant = après |
|---|---|
| `models/epl_2015_16_xg_gbdt.joblib` | `51397ebb3dad71cd216add47d16db0a7dcccc72bfa5dff07273c5a6a49d99b3f` |
| `models/epl_2015_16_xg_sigmoid.joblib` | `0babdc14ab17181641cf06757d48278b86ac4fdcfa78c284b154ad7ee983b06f` |
| `models/scouting_style.joblib` | `0b1b9c156237ecaa13b4b48f88ccde8240c2e6a19d8332c9fb561ee9301dcd58` |
| `models/wc_2022_xg_360_gbdt.joblib` | `e6d096d37baf35a6b1e463229ba2c5b29de09e7625a8517cb7dfb2088c8558c5` |
| `models/wc_2022_xg_360_sigmoid.joblib` | `cea401f9bc8ab257e19e7f487d744e5fc350450cbad9b496e1ac057df463c5f1` |
| `models/wc_2022_xg_baseline_sigmoid.joblib` | `71ea6f34449da6ad7bef45aff930ec48d92bbde272e9f15cbe00005b04d5ea31` |
| `models/xg_baseline.joblib` | `6cfc15b11e8287f1a9b509fa08a0a38b03dcdbbd1d165b817c7bd2f0fdfd3b30` |

Les versions du code MLOps et du lock ajoutées pendant cette étape expliquent le tag `git_dirty=true` des runs. La liste actuelle des fichiers locaux est donnée par `git status --short` ; le commit de référence est journalisé dans chaque run.

## 2. Architecture locale et dépendances

Le pipeline est dans `scripts/mlops_xg_wc2022.py`, les nouveaux tests dans `tests/test_mlops_xg_wc2022.py`, la documentation de lancement dans `docs/mlops_step02.md`. Les versions **effectivement testées** sont verrouillées dans `requirements-mlops-lock.txt` (99 paquets) : Python 3.11.9, MLflow **3.8.3**, scikit-learn **1.9.1**, numpy **2.4.6**, pandas **2.3.3**, scipy **1.17.1**, joblib **1.6.0**, SQLAlchemy **2.0.45**, matplotlib **3.11.2**. `pip check` : **No broken requirements found**. Aucune dépendance GPU n'a été ajoutée.

Le premier essai de démarrage du serveur a **échoué** avec SQLAlchemy 2.1.10 (`FallbackAsyncAdaptedQueuePool` absent). Le pin 2.0.45 a corrigé cet échec ; ce point est inclus dans le lock. MLflow 3.8.3 impose pandas `<3`, d'où le passage délibéré de pandas 3.1.2 à 2.3.3. scikit-learn 1.9.1, numpy 2.4.6 et joblib 1.6.0 n'ont pas changé. Le serveur MLflow a démarré sur **127.0.0.1:5000** avec backend `tmp/step02/mlflow.db` et artefacts `tmp/step02/artifacts/`. HTTP `/` : **200**. Tracking et Registry ont été utilisés réellement par le script via `MLFLOW_TRACKING_URI=http://127.0.0.1:5000`. Le stockage `tmp/` est local et ignoré : il doit être sauvegardé ou exporté explicitement dans un futur job CI.

Flux : SHA dataset/split/joblib historiques → contrôle des partitions → CV groupée et fit final des trois candidats → runs MLflow avec modèles et graphiques → sélection sur CV **avant** test → test historique du seul gagnant → gate à trois seuils → package en staging → vérification dans un autre processus → modèle MLflow `pyfunc` transportant **les octets du joblib** → Registry → téléchargement et comparaison SHA → alias `champion` → package validé. Le script retourne **0** si tout passe, **2** si le gate rejette ; les erreurs techniques retournent un code non nul.

## 3. Données et protocole figés

Le SHA-256 du CSV vérifié est `ca158ec00879829d8b0f087cb294b9e8c71f98a991ab01650e624b69354f260c`, celui du split `4417d354ca0a1996da75c805cefda9fb21ab99c1c25f31e6403669771f5fbf32`. Chargement réel : **1 453 tirs, 29 colonnes, 64 matchs** ; train **871 tirs / 40 matchs**, calibration **271 / 11**, test **311 / 13**. Identifiants de tirs uniques, labels binaires, colonnes exigées présentes et aucun chevauchement de matchs. Tout écart SHA ou split arrête le pipeline avant désérialisation ou entraînement.

**G4, dans cet ordre :** `distance_to_goal`, `shot_angle_deg`, `is_header`, `is_penalty`. **S9 :** G4 puis `defenders_in_cone`, `nearest_defender_dist`, `opponents_within_3m`, `gk_in_cone`, `gk_dist_to_goal`. Cet ordre correspond aux scripts historiques `src/models_xg.py`, `src/features_360.py` et aux modèles chargés à l'étape 1. Les valeurs spatiales manquantes sont imputées par la médiane **apprise sur les seules lignes d'ajustement** de la logistique S9 ; le GBDT exploite les NaN nativement.

La sélection utilise cinq plis `GroupKFold` par `match_id` **sur le train uniquement**. Pour chaque pli logistique, un `GroupShuffleSplit` interne par match (20 % des matchs du sous-train, `seed=42+numéro de pli`) sépare l'ajustement de la régression et l'ajustement sigmoid avec `FrozenEstimator`. Les prédictions hors pli sont donc issues d'un modèle non ajusté ni calibré sur les matchs validés. Le GBDT non calibré ajuste les matchs du sous-train de chaque pli. L'estimateur final est ajusté sur les 40 matchs train ; pour les logistiques, le sigmoid final utilise exclusivement les 11 matchs de calibration externes. Les scores `calibration_fit_in_sample` sont étiquetés comme tels et **ne servent ni à la sélection ni à un argument de généralisation**. Le test est évalué après choix, seulement pour le candidat gagnant.

Hyperparamètres fixés avant le test : logistiques `C=1.0`, `lbfgs`, `max_iter=1000`, graine 42 ; GBDT monotone S9 `max_depth=3`, `learning_rate=0.05`, `max_iter=120`, `min_samples_leaf=12`, `l2_regularization=1.5`, `early_stopping=False`, graine 42. Les contraintes de monotonie sont celles de `src/models_gbdt.py`. La méthode de calibration est `sigmoid` pour les deux logistiques et `none` pour le GBDT. Le score CV des logistiques porte sur les modèles **calibrés dans chaque pli**, celui du GBDT sur le modèle non calibré déployable. Les hyperparamètres GBDT sont une configuration fixée pour cette expérience, sans recherche sur le test.

## 4. Résultats des trois entraînements réels

Expérience MLflow : **`Football-Tactical-AI-xG-WC2022`**, ID **1**. Chaque candidat possède son propre run, avec paramètres, versions, tailles des partitions, temps d'entraînement, latence unitaire indicative (20 prédictions séquentielles sur une ligne), modèle joblib, SHA, ordre des features, JSON d'évaluation et figures ROC/calibration/distribution calculées sur prédictions hors pli. Les métriques de calibration brute et celles ajustées sur calibration sont nommées séparément. Les métriques `test_*` ne sont présentes que sur le run choisi.

| Candidat / run ID | AUC CV | Brier CV | Log-loss CV | Brier calibration brute | Brier calibration ajustée* | Fit final | Latence locale | Joblib |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistique G4 sigmoid / `cf8be655fc5c47159445fcdde266e3aa` | 0,77203 | 0,08413 | 0,29425 | 0,09538 | 0,09124 | 0,046 s | 2,16 ms | 2 548 o |
| Logistique S9 sigmoid / `e909ddbdc3ce46369a5c077c00c8a36b` | 0,77218 | 0,08433 | 0,29589 | 0,09460 | 0,08941 | 0,045 s | 2,76 ms | 3 253 o |
| **GBDT S9 monotone** / `71ce8d5d115149f3b0e79e29c708c94c` | **0,78986** | **0,08239** | **0,28954** | 0,09715 | sans calibration | 0,133 s | 2,31 ms | 119 744 o |

\* Score de calibration sigmoid **sur les mêmes 271 tirs qui ont servi à ajuster le sigmoid**, donc descriptif et optimiste ; il n'est pas comparé au score de holdout GBDT. La durée CV a été respectivement **0,270 s**, **0,192 s** et **0,506 s** hors temps de démarrage Python/MLflow et graphiques. Les latences ci-dessus ne sont pas des latences HTTP ni des percentiles de charge.

**Règle préétablie :** minimiser Brier hors pli ; à égalité, minimiser log-loss, puis maximiser AUC, puis trier le nom. Le GBDT a été choisi avec Brier CV 0,08239. Aucun choix alternatif n'est permis après examen du test. La graine et les données identiques ont reproduit le même SHA lors de l'épreuve négative ; cela est constaté sur ce poste, pas une garantie binaire universelle entre OS ou versions de bibliothèques.

## 5. Gate, Registry et identité du modèle

L'artefact GBDT **rechargé depuis son joblib** a été évalué sur les **311 tirs test historiques** :

| Métrique | Observé | Seuil | Résultat |
|---|---:|---:|---|
| ROC-AUC | **0,8018518519** | ≥ 0,78 | PASS |
| Brier | **0,0866986706** | ≤ 0,095 | PASS |
| Log-loss | **0,3080419903** | ≤ 0,320 | PASS |

Les trois conditions passent simultanément. SHA-256 du modèle évalué : **`1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870`**. MLflow Registry : **`FootballTacticalXG-WC2022`**, **version 1**, run `71ce8d5d115149f3b0e79e29c708c94c`, alias local **`champion`**. Les tags de version contiennent le run ID, le SHA du joblib, le SHA du CSV, les features, les métriques et `quality_gate=PASS`. Le modèle `pyfunc` Registry charge le joblib inclus comme artefact ; la prédiction depuis `models:/FootballTacticalXG-WC2022/1` a été comparée à celle du joblib évalué. Après téléchargement du Registry, le joblib avait le **même SHA** que le modèle évalué et le package exporté. Le test dans un **nouveau processus Python** a reproduit la probabilité attendue à tolérance absolue `1e-12`.

Package validé, uniquement en cas de succès : `tmp/step02/validated/71ce8d5d115149f3b0e79e29c708c94c/`, avec exactement `model.joblib`, `model.sha256`, `model_metadata.json`, `training_metrics.json`, `validation_report.json`. Le preprocessing du GBDT est interne à l'estimateur (gestion native des NaN) ; l'entrée attend un `DataFrame` avec les neuf colonnes **S9 dans l'ordre déclaré**, valeurs numériques, indicateurs binaires pour `is_header`, `is_penalty`, `gk_in_cone`. Les nouveaux artefacts ne remplacent pas les fichiers sous `models/`. Un test ponctuel a fourni cet artefact à `src/tactical_simulation.py` par substitution **en mémoire** du chemin du seul GBDT : résultat `xg_probability=0,16364` et **9 facteurs d'explication** ; le modèle API par défaut n'a pas changé.

**Épreuve de rejet réelle :** second lancement avec `--gate-max-brier 0.01`, seuil artificiellement durci pour le contrôle. Trois nouveaux runs ont été entraînés ; le gagnant du train avait Brier test 0,086699 et le gate a écrit `brier_score: 0.086699 > 0.010000`. **Code de sortie du pipeline : 2.** Les runs de cette épreuve sont `7b0df20adaf84bd1964f1aa5bfe93a84` (G4), `9e883db94f8e414fbb8167d13b40d5ea` (S9) et `a63c6be700fd41179ca5d83f018f9a01` (GBDT). Vérification après rejet par `MlflowClient` : **6 runs au total, 1 seule version Registry, alias champion toujours version 1 / run `71ce8d5d115149f3b0e79e29c708c94c`, aucun second package validé**. Les autres candidats n'ont pas été essayés sur le test pour contourner l'échec.

## 6. Tests, lint et preuves

`tests/test_mlops_xg_wc2022.py` : **16 tests PASS**, couvrant inventaire réel et SHA, CSV altéré synthétique, features, chevauchement synthétique, colonne absente, métriques, rejets de métriques (seuil, absence, NaN, hors plage), acceptation, mauvais SHA, sélection déterministe, absence de promotion et recharge joblib dans un nouveau processus. Les fixtures négatives sont **synthétiques**. Suite complète finale après l'installation MLflow : **86 collectés, 75 PASS, 11 SKIP, 0 FAIL**, ~50 s. Les 11 ignorés restent ceux de l'étape 1 (corpus bruts et `cv2` absents) ; ils ne sont pas comptés comme réussites. Couverture combinée `api`+`src` : **2 432/5 025 lignes = 48,40 %** (affiché 48 %) ; le nouveau script n'était pas inclus dans ce total de couverture. JUnit et XML de couverture : `tmp/step02/final_junit.xml`, `tmp/step02/final_coverage.xml`. `ruff check` et `black --check --fast` sur les **deux nouveaux fichiers Python** : **PASS**. Aucun reformatage global du projet.

Preuves locales réelles : [dashboard](mlops_step02_evidence/mlflow_dashboard.png), [comparaison des six runs](mlops_step02_evidence/mlflow_runs.png), [run champion avec métriques, paramètres et gate PASS](mlops_step02_evidence/mlflow_gate_pass.png), [run rejeté et gate FAIL](mlops_step02_evidence/mlflow_gate_fail.png), [Registry version 1](mlops_step02_evidence/mlflow_registry.png), [gate PASS JSON](mlops_step02_evidence/gate_pass.json), [gate FAIL JSON](mlops_step02_evidence/gate_fail.json). La capture Registry présente un dialogue d'accueil MLflow ; la version est visible derrière lui. L'alias et l'intégrité du téléchargement ont été vérifiés par l'API MLflow, pas déduits de l'image. Une capture exploitable de l'onglet des artefacts n'a pas été obtenue ; les artefacts ont été lus/téléchargés par l'API et vérifiés sur disque. Les courbes et distributions dans `tmp/step02/artifacts/` proviennent des probabilités réellement calculées.

## 7. Commandes de reproduction

Les commandes complètes de lancement sont dans [`../docs/mlops_step02.md`](../docs/mlops_step02.md). Résumé PowerShell depuis la racine du dépôt, dans deux terminaux :

```powershell
# Terminal 1 : serveur local, backend SQLite et artefacts dédiés
New-Item -ItemType Directory -Force tmp/step02 | Out-Null
$mlopsPath = (Resolve-Path tmp/step02).Path.Replace('\', '/')
.\.venv\Scripts\python.exe -m mlflow server `
  --backend-store-uri "sqlite:///$mlopsPath/mlflow.db" `
  --default-artifact-root "file:///$mlopsPath/artifacts" `
  --no-serve-artifacts --host 127.0.0.1 --port 5000 --workers 1
```

```powershell
# Terminal 2 : installation verrouillée, entraînement, gate et contrôles
.\.venv\Scripts\python.exe -m pip install -r requirements-mlops-lock.txt
.\.venv\Scripts\python.exe -m pip check
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
.\.venv\Scripts\python.exe -m scripts.mlops_xg_wc2022
.\.venv\Scripts\python.exe -m scripts.mlops_xg_wc2022 --gate-max-brier 0.01
$LASTEXITCODE  # 2 attendu pour l'épreuve négative
.\.venv\Scripts\python.exe -c "from mlflow import MlflowClient; v=MlflowClient().get_model_version_by_alias('FootballTacticalXG-WC2022','champion'); print(v.version, v.run_id, v.tags['model_sha256'])"
```

Un nouveau lancement réussi crée une **nouvelle version** et peut déplacer l'alias local `champion` après toutes les vérifications. Le résultat exact ci-dessus correspond à l'exécution auditée, pas à une promesse de chiffres identiques sur tout poste. Les rapports locaux restent dans `tmp/step02/`, hors Git.

## 8. Limites et verdict

Le test WC a déjà été étudié dans le projet et lors de l'étape 1 : il s'agit ici d'un **contrôle de non-régression**, pas d'un nouvel échantillon indépendant. La CV utilise 40 matchs, avec calibration interne sur une fraction des matchs de chaque pli pour les logistiques ; cette réduction du sous-train peut jouer sur leur comparaison au GBDT. Le score de calibration ajustée est in-sample. La discrimination et la calibration hors tournoi, ainsi que l'équité entre compétitions, restent à évaluer sur données indépendantes. Les seuils 0,78/0,095/0,320 sont propres à ce gate xG WC et ne s'appliquent ni à l'EPL, ni à xT, ni au scouting.

L'API publique reste interdite tant que les défauts d'authentification et de comptes de démonstration de l'étape 1 ne sont pas corrigés. Le Registry et l'alias sont locaux ; aucune promotion API, Docker ou cloud n'a eu lieu. **Verdict étape 2 : PASS local.** Les exigences entraînement réel, tracking, choix automatique sans test, gate, Registry, identité SHA, export et tests ont été exécutées. Les onze tests dépendants de ressources externes restent ignorés ; ils ne bloquent pas le périmètre CPU xG de cette étape.
