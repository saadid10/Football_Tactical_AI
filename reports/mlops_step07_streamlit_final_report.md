# Étape 7 — Préparation du déploiement Streamlit + FastAPI sur Azure

**Statut : PARTIAL.** Préparation locale effectuée sur `mlops/streamlit-cd` ; aucun commit, push, build Docker local, publication GHCR, changement Caddy ou déploiement Azure dans cette intervention. Le backend manuel puis automatique déjà en production n'a pas été modifié sur la VM. Le PASS de l'extension exige un véritable run distant à 7 jobs, les deux conteneurs healthy, les digests/champion contrôlés et les parcours Streamlit vérifiés dans le navigateur.

## Audit du Capstone et des données

L'application principale est `app.py` avec le thème `.streamlit/config.toml` et les onglets xG/xT, tactique, scouting, PDF, SkillCorner unifié et studio vidéo. `skillcorner_dashboard.py` est un deuxième point d'entrée autonome conservé. La plupart des analyses appellent directement `src/` et les modèles historiques ; seuls les modes HTTP xG/xT passent par FastAPI avec JWT. Le studio vidéo peut lire des clips préanalysés et leur JSON ; le traitement brut YOLO/ByteTrack demande une pile PyTorch/CV et des poids absents, dont le fonctionnement sur 4 Go de RAM n'est pas démontré.

Recherche locale en lecture seule dans le Bureau, Downloads, Documents, anciens dossiers `data` et ZIP pertinents : aucun corpus brut StatsBomb WC/EPL, Metrica, Wyscout, SkillCorner ni clip vidéo exploitable retrouvé. Le ZIP de documentation examiné ne contient pas ces données. Le contrôle d'inventaire local constate **531 chemins manquants** : 530 fichiers à empreinte documentée et le catalogue SkillCorner. Les fichiers par match SkillCorner s'ajoutent quand le catalogue est fourni. Aucun fichier privé n'a été copié vers Git ou GHCR.

| Origine | Fichiers attendus | Récupération |
| --- | ---: | --- |
| StatsBomb WC 2022 | 129 | Script, commit source fixé et SHA-256 du manifeste historique |
| StatsBomb EPL 2015/16 | 381 | Script, même commit source fixé et SHA-256 du manifeste historique |
| Prototype StatsBomb | 12 | Script, URL historique + SHA-256 |
| Metrica | 4 | Script, URL historique + SHA-256 avec normalisation de fins de ligne documentée |
| Wyscout | 4 | Script, URL Figshare + SHA-256 ; ZIP des matchs extrait avec noms contrôlés |
| SkillCorner, clips, poids vidéo | Pas de manifeste SHA fiable | Récupération manuelle et validation de provenance, chemins dans le [guide](../docs/mlops_step07_streamlit_azure.md) |

Le README du projet indique 20 matchs SkillCorner ; le [dépôt officiel SkillCorner/opendata](https://github.com/SkillCorner/opendata/blob/master/README.md) consulté le 30 décembre 2026 en indique 10. L'écart doit être clarifié à partir du catalogue original ; aucune donnée manquante n'est reconstruite.

Les tailles historiques totalisent **2 029 101 940 octets** pour WC, EPL et les sources du prototype, hors SkillCorner, extraction et marge disque. L'appel à blanc du script a retourné `{"downloaded": 0, "extracted": 0, "missing": 530, "verified": 0}` avec code 1, attendu sans données. **Aucun téléchargement public volumineux n'a été lancé localement.** Le mode `--fetch` ne sera utilisé qu'une fois sur la VM, puis seulement pour reprendre des fichiers manquants. L'inventaire strict bloque le déploiement UI si les ressources requises ne sont pas présentes.

## Modifications locales préparées

| Fichier | Objet |
| --- | --- |
| `Dockerfile.streamlit`, `requirements-frontend.txt`, `.dockerignore` | Image CPU Streamlit non-root, thème et code existants, healthcheck `/_stcore/health`, exclusions des corpus/clips/poids et installation des dépendances légères. |
| `src/dashboard_api.py`, `app.py` | URL FastAPI interne configurée par `FOOTBALL_AI_API_BASE_URL` pour les modes HTTP xG/xT, sans toucher aux autres calculs ou au design. |
| `deployment/azure/bootstrap_public_data.py`, `data_inventory.py` | Récupération explicite, réexécutable et vérifiée des 530 sources publiques ; inventaire profond des corpus et détection de pointeurs LFS SkillCorner. |
| `deployment/azure/remote_deploy.py`, `remote_rollback.py`, `check_run_command.py` | Vérification des deux digests, précontrôle Caddy 401, montages privés, réseau interne, staging UI, contrôles de santé, sauvegarde SQLite préexistante et rollback de la paire. |
| `deployment/azure/Caddyfile.streamlit.example` | Exemple de routage HTTPS API/UI et authentification de l'interface ; aucune modification de la configuration Caddy en production. |
| `.github/workflows/ci-cd.yml` | Six gates existants conservés. Le job Docker construit et smoke teste aussi Streamlit avant de publier les deux images testées. Le job Azure reçoit les deux digests. Aucun déploiement sur PR. |
| `tests/test_dashboard_api_url.py`, `tests/test_azure_public_data.py`, `tests/test_azure_streamlit_deployment.py` | Tests réseau-free des URL, SHA, idempotence, ZIP, Caddy, montages, basculement et rollback. |
| `README.md`, `HANDOVER_MLOPS.md`, `docs/mlops_step07_azure_cd.md`, `docs/mlops_step07_streamlit_azure.md` | Reprise, commandes et subject OIDC numérique réellement observé. |

Le workflow conserve les seuils et jobs Ruff/Black, Pytest/couverture, SonarCloud, MLflow, JMeter, Docker et Azure. Les tags `sha-<commit>` ne sont pas écrasés. Les deux références transmises à Azure sont des digests `sha256`. Le package GHCR Streamlit doit rester privé et lisible par l'identité de téléchargement GHCR déjà provisionnée sur la VM. Aucun secret n'a été ajouté au dépôt.

## Validation effectuée

- `pip check` : **PASS**, aucune dépendance cassée dans le venv local.
- Ruff sur `api src scripts tests performance deployment app.py` : **PASS**.
- Black `--check` sur le même périmètre : **PASS** après formatage limité aux fichiers modifiés.
- YAML du workflow analysé localement : **7 jobs**, dépendances Docker/Cloud intactes.
- Suite complète finale avec couverture et JUnit : **252 passed, 11 skipped, 0 failed**, 3 subtests passed, 2 avertissements tiers ; durée 140,47 s. Rapports sous `tmp/step07/coverage.xml` et `tmp/step07/pytest-report.xml`. Couverture globale XML : **56,66 % lignes**, **45,59 % branches** ; les nouveaux modules `bootstrap_public_data`, `data_inventory`, `remote_deploy`, `remote_rollback`, `dashboard_api` ont respectivement **89,21 %**, **87,00 %**, **85,71 %**, **82,69 %**, **100 %** de couverture des lignes. Les 11 ignorés concernent les corpus bruts absents et `cv2` non installé dans le venv CPU.
- Tests ciblés après les derniers ajouts : **49 passed**, 0 échec. Couverture lignes+branches ciblée `deployment.azure` et `src.dashboard_api` : **83 %** ; `bootstrap_public_data.py` 88 %, `data_inventory.py` 84 %, `remote_deploy.py` 82 %, `remote_rollback.py` 77 %, `dashboard_api.py` 100 %. Ce 83 % **n'est pas** une mesure Sonar du nouveau code. Les métriques Sonar du prochain run restent inconnues.
- Inventaire historique comparé au manifeste de l'étape 5 : **13/13 artefacts ML/données inchangés**, comprenant sept modèles, champion, base MLflow, CSV et splits. **15/16** entrées de l'inventaire complet concordent : le rapport texte `mlops_step03_security_quality_report.md` a le SHA actuel `ff70157ab2a971ad34f21dde297ea099ae7e0df89f3d8d341037427a509115a0`, déjà discordant de l'empreinte archivée `9fcd64750280c44eb53eb23fc701f6f2ed3620dcc1d66e58e20ae03e44c0e85b`. Ce rapport n'a pas été modifié pour masquer l'écart.
- Moteur Docker local : **indisponible** (`docker_engine` absent) ; pas de build, mesure de RAM, smoke UI Docker ou test Caddy local réel. La VM n'a pas été interrogée dans cette intervention.

## Limitations et risques avant le premier CD complet

1. **Données** : les corpus publics doivent être initialisés une seule fois sur la VM ; SkillCorner demande une récupération séparée avec les vrais fichiers LFS. Les clips personnels et poids vidéo ne sont pas publiés. Sans ces éléments, le script UI refuse de remplacer le backend actuel. Le traitement vidéo brut n'est pas empaqueté dans l'image CPU légère ; disponibilité non validée sur 4 Go.
2. **Caddy** : le fichier réel n'a pas été lu. L'exemple doit être fusionné après sauvegarde et revue. L'interface doit demander une authentification avant tout basculement ; les routes API historiques doivent continuer à répondre. Le passage initial de `/` à Streamlit peut nécessiter une courte fenêtre de maintenance.
3. **Docker/GHCR** : compatibilité Linux et taille des deux images non mesurées localement. Le nouveau package GHCR privé et les droits `read:packages` de la VM doivent être vérifiés. Un échec après publication du premier package laisse un tag immutable ; il faut diagnostiquer et utiliser un nouveau commit, pas écraser le tag.
4. **Ressources** : la VM 2 vCPU/4 Go reste non mesurée pour deux conteneurs. Le nombre de workers FastAPI doit rester maîtrisé ; vérifier `docker stats`, le disque et les temps de démarrage avant de déclarer une capacité acceptable.
5. **Quality Gates** : aucun run Sonar/JMeter/MLflow distant n'a encore exécuté cette extension. Le seuil de 80 % de couverture du nouveau code et les autres gates restent inchangés ; un échec bloque légitimement la publication/déploiement.
6. **Sécurité** : Caddy Basic auth protège les fonctions Python Streamlit directes ; le JWT existant protège les routes API. Il s'agit de deux niveaux d'authentification distincts. Le script Azure Run Command est privilégié sur la VM, donc branche `main`, workflow et environnement `production` doivent rester protégés.

## Commandes de reproduction et preuves restantes

```powershell
.venv\Scripts\python.exe -m deployment.azure.bootstrap_public_data --root tmp\step07\private-corpora
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m ruff check api src scripts tests performance deployment app.py
.venv\Scripts\python.exe -m black --check api src scripts tests performance deployment app.py
.venv\Scripts\python.exe -m pytest --cov=. --cov-config=.coveragerc --cov-branch --cov-report=xml:tmp/step07/coverage.xml --junitxml=tmp/step07/pytest-report.xml -q -rs
```

Sur Azure : suivre le [guide détaillé](../docs/mlops_step07_streamlit_azure.md) pour préparer les corpus publics, apporter SkillCorner/clips séparément, vérifier l'espace disque, sauvegarder Caddy, activer la protection de l'UI et confirmer les droits GHCR. Après autorisation explicite de commit/PR/merge, recueillir le run 7/7, les deux digests, SHA du champion, sauvegarde SQLite, `docker inspect`/health, HTTP API et UI, RAM/disque et test visuel des parcours. Démontrer ensuite un changement de texte visible dans `app.py` mergé sur `main`, sans reconstruction manuelle de conteneur.

**Verdict : PARTIAL.** Le backend actuel reste la version de production validée. L'étape 7 complète attend les données, le Caddy réel, un run CI/CD et les contrôles sur la VM et dans le navigateur. Prometheus/Grafana (étape 8) n'a pas été commencé.


## Mise a jour GHCR

Cette mise a jour remplace la strategie du nouveau package prive.
Les deux images utilisent le package public existant :
`ghcr.io/saadid10/football_tactical_ai`.
Tags distincts : `sha-<commit>` et `streamlit-sha-<commit>`.
Les digests doivent etre differents.
Aucun secret ni corpus prive ne doit etre publie.


## Validation locale complementaire

- Build Docker Streamlit : PASS, 493.8 secondes.
- Image : 1.24 Go, contenu 282 Mo.
- Conteneur Streamlit : healthy, HTTP 200.
- Interface originale affichee.
- Chargement complet bloque par les corpus absents.
- Aucun deploiement distant valide.

## Azure preparation validation

- Public datasets: 530 files downloaded and verified.
- SkillCorner: actual catalogue contains 20 matches.
- Strict data inventory: 0 missing, 0 corrupt, exit code 0.
- Caddy 2.6.2 requires basicauth instead of basic_auth.
- Existing gzip compression preserved.
- HTTPS UI without credentials: 401.
- FastAPI health: 200.
- Swagger: 200.
- Public metrics: 404.
- Streamlit production deployment still pending.

