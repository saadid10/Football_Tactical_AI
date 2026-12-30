# Étape 7 — Streamlit sur la VM Azure existante

**État : préparation locale.** Le backend déjà en production continue de servir les routes API. Aucun déploiement frontend, build Docker local ou run GitHub distant n'a encore été validé pour cette extension.

## Architecture prévue

- `football-tactical-ai` : FastAPI existant, modèle champion CI vérifié, SQLite sur le volume `football-ai-data`, hôte `127.0.0.1:8000`.
- `football-tactical-ai-ui` : l'**app.py existant**, thème `.streamlit/config.toml` inchangé, hôte `127.0.0.1:8501`, utilisateur du conteneur UID 10001. La communication HTTP facultative utilise `FOOTBALL_AI_API_BASE_URL=http://football-tactical-ai:8000` sur le réseau Docker privé `football-ai-internal`. Les analyses locales du dashboard utilisent directement `src/`, les sept modèles historiques et les corpus montés sur la VM.
- Caddy : garde les routes API historiques vers 8000. Le reste va à Streamlit via WebSocket, sous authentification Basic initiale. Le JWT et les rôles de l'API restent en vigueur pour les routes API. Cette protection Caddy est indispensable car les fonctions Python directes de Streamlit ne passent pas toutes par le JWT.
- Données : `/home/azureuser/football-deployment/corpora` reste **hors Git et GHCR**. Les corpus sont montés en lecture seule ; `sample-data/clips` est monté séparément en écriture pour UID 10001. Aucun déploiement ordinaire ne télécharge les données.

Le fichier [Caddyfile.streamlit.example](../deployment/azure/Caddyfile.streamlit.example) est un **exemple**, pas une copie du fichier actuellement en service sur la VM. Sauvegarder puis comparer `/etc/caddy/Caddyfile`, en conservant ses paramètres TLS, journaux et sécurité. Le changement de route `/` remplace la page d'accueil API par Streamlit ; `/health`, `/models`, `/docs`, `/openapi.json` et les autres préfixes API restent routés vers FastAPI. La route `/metrics` reste fermée publiquement.

## Corpus publics : script réexécutable

Le script [bootstrap_public_data.py](../deployment/azure/bootstrap_public_data.py) lit **sans les modifier** `docs/data_sources.json`, `reports/wc_2022/corpus_manifest.json` et `reports/epl_2015_16/corpus_manifest.json`. Il récupère 530 fichiers attendus : WC 2022 (catalogue, 64 événements, 64 fichiers 360), EPL 2015/16 (catalogue, 380 événements), prototype StatsBomb (12), Metrica (4), Wyscout (4). Les fichiers StatsBomb sont demandés à un commit source fixé dans les manifestes. Les autres URL historiques sont validées par SHA-256. Le ZIP Wyscout des matchs est extrait uniquement après vérification de son empreinte, avec des noms plats autorisés.

Le mode par défaut ne télécharge rien et renvoie un code non nul si des fichiers manquent. `--fetch` est **explicite** : il saute les fichiers déjà corrects, écrit les nouveaux octets dans un fichier temporaire, contrôle le SHA-256 puis les place atomiquement. Il s'arrête sans remplacer un fichier existant corrompu. Une source historique devenue indisponible ou modifiée nécessite une analyse humaine ; ne jamais changer l'empreinte de référence pour forcer le succès. Le script ne lance aucun entraînement.

Sur la VM, une fois ce code intégré dans `main` et avec l'accès console existant de `azureuser` :

```bash
cd /home/azureuser/football-deployment
df -h .
sudo install -d -o azureuser -g azureuser -m 755 corpora
git clone --depth 1 --branch main https://github.com/saadid10/Football_Tactical_AI.git "$HOME/football-ai-source-bootstrap"
cd "$HOME/football-ai-source-bootstrap"
python3 -m deployment.azure.bootstrap_public_data --root /home/azureuser/football-deployment/corpora
python3 -m deployment.azure.bootstrap_public_data --root /home/azureuser/football-deployment/corpora --fetch
python3 -m deployment.azure.bootstrap_public_data --root /home/azureuser/football-deployment/corpora
```

Le deuxième appel peut demander longtemps et environ **2,03 Go de données sources** d'après les tailles des manifestes, plus les fichiers SkillCorner et la marge disque. Il est sans effet sur les runs CD ultérieurs. Vérifier l'espace libre avant de le lancer. Un téléchargement interrompu peut être repris avec la même commande ; les fichiers valides sont sautés. La vérification stricte complète, après ajout manuel de SkillCorner, se fait depuis le checkout :

```bash
python3 -m deployment.azure.data_inventory --root /home/azureuser/football-deployment/corpora --deep --strict --summary
sudo install -d -o azureuser -g azureuser -m 755 /home/azureuser/football-deployment/corpora/sample-data
sudo install -d -o 10001 -g 10001 -m 700 /home/azureuser/football-deployment/corpora/sample-data/clips
```

**Important :** `data_inventory` vérifie les empreintes StatsBomb/Wyscout/Metrica disponibles, puis la présence et le format des fichiers SkillCorner ; il n'existe pas de manifeste SHA-256 historique SkillCorner dans ce projet. Le retour à zéro de l'inventaire est un prérequis du déploiement UI. Conserver la provenance et calculer un inventaire SHA local séparé pour les apports manuels.

## Ressources à fournir manuellement

La recherche en lecture seule dans le Bureau, Downloads, Documents, autres dossiers `data` et archives ZIP visibles n'a retrouvé **aucun** des corpus ou clips bruts. Le ZIP de documentation examiné ne contient pas les médias. Si Mehdi a une autre sauvegarde, copier **directement sur la VM** avec un canal privé déjà autorisé, jamais dans Git/GHCR :

| Ressource | Chemin sur la VM (sous `corpora/`) | Motif |
| --- | --- | --- |
| SkillCorner Open Data | `data/corpora/skillcorner_open_data/data/matches.json` et, pour chaque ID du catalogue, `matches/<id>/<id>_match.json`, `<id>_tracking_extrapolated.jsonl`, `<id>_dynamic_events.csv`, `<id>_phases_of_play.csv` | [Dépôt officiel SkillCorner/opendata](https://github.com/SkillCorner/opendata) avec fichiers LFS, sans manifeste SHA historique dans ce projet ; obtenir les vrais objets LFS, pas des pointeurs. |
| Vidéos et résultats de tracking personnels | `sample-data/clips/` (`.mp4` et JSON de tracking associés) ; éventuel `sample-data/wydad_tracking.json` | Aucun lien public ni empreinte fiable ; contenu potentiellement privé. |
| Poids vidéo YOLO/Soccana | `models/yolov8m.pt`, `models/soccana_pitch_keypoints.pt`, `models/soccana_det.pt` | Aucun SHA figé dans le projet ; origine et licence à confirmer. Le traitement vidéo YOLO/ByteTrack demande en plus Torch, Ultralytics, OpenCV et FFmpeg. L'image CPU légère ne les installe pas ; le code et les écrans sont conservés, mais ce traitement ne peut pas être déclaré opérationnel sur la VM 4 Go sans validation de ressources. |

Les écrans xG/xT, scouting, tactique, PDF et lectures de clips préanalysés restent dans `app.py`. Le dashboard SkillCorner **autonome** `skillcorner_dashboard.py` est conservé dans l'image, mais le processus de production sert `app.py` qui contient déjà l'onglet SkillCorner unifié. Ne pas présenter le traitement vidéo brut comme validé.

Le README local décrit **20 matchs SkillCorner**, tandis que le README officiel consulté le 30 décembre 2026 en annonce **10**. L'inventaire utilise les IDs réellement présents dans `matches.json` ; il ne fabrique aucun match manquant. Si Mehdi possède le lot original de 20, il doit fournir cette copie avec sa provenance et ses empreintes. Pour le dépôt officiel actuel, après vérification des conditions d'utilisation et de l'espace disque, récupérer manuellement le dépôt et les objets LFS, puis copier `data/` vers le chemin privé ci-dessus et relancer `data_inventory --deep --strict --summary`. Ne pas copier le dépôt LFS dans le repository de l'application.

## Préparation Caddy avant le premier déploiement UI

Le backend en production fonctionne déjà. Ne pas remplacer son fichier Caddy à l'aveugle. Dans la session d'administration de la VM, sauvegarder et examiner :

```bash
sudo cp -p /etc/caddy/Caddyfile "/etc/caddy/Caddyfile.pre-streamlit.$(date -u +%Y%m%dT%H%M%SZ)"
sudo cat /etc/caddy/Caddyfile
caddy version
```

Intégrer les routes de l'exemple après revue. Stocker `FOOTBALL_UI_USER` et **un hash** de mot de passe, jamais le mot de passe, dans un fichier d'environnement Caddy lisible par root seul. Générer le hash de façon interactive avec `caddy hash-password` (sans argument de mot de passe en clair). Relier ce fichier à l'unité systemd Caddy avec un drop-in `EnvironmentFile`, puis exécuter `sudo caddy validate --config /etc/caddy/Caddyfile` et `sudo systemctl reload caddy`. Vérifier `curl -I https://football-tactical-ai-mahdi.austriaeast.cloudapp.azure.com/` = **401 sans identifiants** et `curl -fsS .../health` = 200. Ne publier ni le hash ni les identifiants dans Git ou les preuves. Le premier basculement `/` vers Streamlit nécessite une courte fenêtre où la route UI peut être indisponible jusqu'au premier déploiement ; les routes API restent actives.

Pour créer le fichier protégé sans faire apparaître le mot de passe dans la ligne de commande ou l'historique du shell :

```bash
read -rsp 'Mot de passe UI Caddy : ' FOOTBALL_UI_PASSWORD; printf '\n'
FOOTBALL_UI_HASH="$(printf '%s' "$FOOTBALL_UI_PASSWORD" | caddy hash-password)"
unset FOOTBALL_UI_PASSWORD
printf 'FOOTBALL_UI_USER=mehdi\nFOOTBALL_UI_PASSWORD_HASH=%s\n' "$FOOTBALL_UI_HASH" | \
  sudo tee /etc/caddy/football-ai-ui.env >/dev/null
unset FOOTBALL_UI_HASH
sudo chown root:root /etc/caddy/football-ai-ui.env
sudo chmod 600 /etc/caddy/football-ai-ui.env
sudo systemctl edit caddy
```

Dans l'éditeur `systemctl edit`, placer uniquement ce drop-in :

```ini
[Service]
EnvironmentFile=/etc/caddy/football-ai-ui.env
```

Puis :

```bash
sudo systemctl daemon-reload
sudo caddy validate --config /etc/caddy/Caddyfile
sudo systemctl reload caddy
curl -sS -o /dev/null -w '%{http_code}\n' https://football-tactical-ai-mahdi.austriaeast.cloudapp.azure.com/
curl -fsS https://football-tactical-ai-mahdi.austriaeast.cloudapp.azure.com/health
```

## Pipeline et validation distante

Les six premiers jobs et leurs gates restent en place. Le job Docker construit et smoke teste **les deux images** avant publication GHCR. Chaque image est publiée sous `sha-<commit>` non écrasable, puis retrouvée par digest. Le job Azure n'est actif que sur un push `main` et reçoit les deux digests et le SHA du champion. Le script refuse un commit obsolète, des corpus manquants, un Caddy public sans authentification, un port non local ou un digest incorrect. Le volume et `.env` existants ne sont pas recréés. SQLite est sauvegardé de façon cohérente avant changement ; les deux conteneurs précédents restent disponibles pour rollback. La restauration de SQLite est **séparée** pour éviter d'effacer des écritures récentes.

Le propriétaire du dépôt doit vérifier que le nouveau package GHCR `football-tactical-ai-streamlit` reste privé, que `GITHUB_TOKEN` a `packages:write` dans le job Docker et que la lecture GHCR déjà provisionnée sur la VM couvre **les deux** packages. L'OIDC Azure existant fonctionne ; son subject numérique observé est `repo:saadid10@169562054/Football_Tactical_AI@1470401290:environment:production`. Ne pas recréer l'identité ni ajouter de secret Azure permanent. Protéger `main`, les workflows et l'environnement `production`, car Run Command exécute le script avec privilèges sur la VM.

Après le premier run : relever les sept jobs, les deux digests, les tailles images, `docker stats --no-stream`, `df -h`, le statut healthy des deux conteneurs, `/_stcore/health` local, `/health` et `/models` HTTPS, le challenge 401 sur `/`, puis le rendu et les parcours UI dans le navigateur. Vérifier qu'aucun port 8000/8501 n'est public. Pour démontrer le CD, modifier ultérieurement un texte visible dans `app.py` sur une PR, faire valider tous les jobs puis merger sur `main` ; constater la nouvelle version UI sans commande Docker manuelle. Aucun de ces contrôles distants n'a encore été réalisé pour Streamlit.

Le premier push peut rester bloqué si la récupération manuelle SkillCorner ou la préparation Caddy n'est pas terminée. Le backend existant reste alors inchangé. Le [rapport de préparation](../reports/mlops_step07_streamlit_final_report.md) consigne les résultats locaux et les limites.


## Mise a jour GHCR

Cette mise a jour remplace la strategie du nouveau package prive.
Les deux images utilisent le package public existant :
`ghcr.io/saadid10/football_tactical_ai`.
Tags distincts : `sha-<commit>` et `streamlit-sha-<commit>`.
Les digests doivent etre differents.
Aucun secret ni corpus prive ne doit etre publie.
