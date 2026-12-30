# Étape 7 — déploiement continu Azure VM

Statut : **préparé localement, non déployé**. Le premier run distant doit prouver le résultat. Le workflow conserve les six contrôles de l'étape 6 et ajoute `deploy_azure` après eux. Les pull requests et `workflow_dispatch` ne publient ni ne déploient. Seul un push sur `main` peut publier le conteneur testé puis lancer le déploiement.

## Chaîne de confiance

1. Le job Docker construit `football-tactical-ai:ci` avec le joblib qui a passé le gate MLflow. Il teste ce conteneur (JWT, xG, xT, SQLite).
2. Il retague **le même image ID** sous `ghcr.io/saadid10/football_tactical_ai:sha-<40 caractères du commit>` et refuse un tag déjà présent. Il pousse puis relit le digest et l'image ID. La VM tire uniquement `image@sha256:…`, jamais un tag mutable.
3. `deploy_azure` attend explicitement les six jobs. Il obtient un jeton Azure éphémère par OIDC pour l'environnement GitHub `production` et appelle Azure VM **Run Command**. Aucun SSH public et aucune clé privée ne sont requis.
4. Le script distant vérifie que le commit est toujours la tête de `main`, l'ancien montage `football-ai-data`, la liaison `127.0.0.1:8000`, le `.env`, l'espace disque et le SHA du champion embarqué. Il réalise une sauvegarde SQLite via `sqlite3.backup()`, puis bascule les conteneurs. Il vérifie Docker health, `/health` et `/models` localement et en HTTPS public, ainsi que le package champion. En cas d'échec après le basculement, il restaure le conteneur précédent et retourne une erreur.

Le script ne modifie ni Caddy, ni le `.env`, ni le volume, ni les comptes. Il force `FOOTBALL_AI_ENV=production`, les comptes de démonstration et l'inscription publique à `0`. L'image utilise le nombre de workers donné dans le `.env` (1 par défaut) ; ne pas supposer que le P95 local sera identique sur la VM.

## Configuration Azure par Mehdi ou un administrateur Azure

Exécuter ces commandes dans **Azure Cloud Shell Bash** après `az login` et sélection de l'abonnement Azure for Students. Elles créent une seule identité managée dédiée dans le resource group existant ; elles ne créent pas de VM et ne changent pas la région. Les identifiants Azure affichés sont des IDs, pas des secrets. La création d'une identité et d'un rôle personnalisé exige les droits Azure adéquats.

```bash
az account show --query '{name:name,id:id}' -o json
SUB_ID="$(az account show --query id -o tsv)"
RG=rg-football-tactical-ai
VM=vm-football-ai
IDENTITY=id-football-ai-cd
VM_ID="$(az vm show -g "$RG" -n "$VM" --query id -o tsv)"
RG_ID="$(az group show -n "$RG" --query id -o tsv)"
az identity create -g "$RG" -n "$IDENTITY" --location austriaeast
CLIENT_ID="$(az identity show -g "$RG" -n "$IDENTITY" --query clientId -o tsv)"
PRINCIPAL_ID="$(az identity show -g "$RG" -n "$IDENTITY" --query principalId -o tsv)"
TENANT_ID="$(az account show --query tenantId -o tsv)"
az identity federated-credential create -g "$RG" --identity-name "$IDENTITY" \
  --name github-production --issuer https://token.actions.githubusercontent.com \
  --subject 'repo:saadid10@169562054/Football_Tactical_AI@1470401290:environment:production' \
  --audiences api://AzureADTokenExchange
```

Créer le rôle limité à l'invocation Run Command et à la lecture de **cette VM**. La documentation Azure Linux mentionne `runCommands/write` pour l'invocation ; la référence RBAC distingue également `runCommand/action`. Ces deux opérations spécifiques sont autorisées, mais **aucun rôle Contributor** n'est donné. L'attribution ci-dessous porte uniquement sur `VM_ID`, même si la définition du rôle est disponible dans le resource group. Après le premier run, vérifier les opérations Azure effectivement utilisées et retirer celle qui serait inutile.

```bash
cat > /tmp/football-ai-run-command-role.json <<EOF
{
  "Name": "Football AI VM Run Command",
  "IsCustom": true,
  "Description": "Invoke deployment script on the existing Football AI VM only",
  "Actions": [
    "Microsoft.Compute/virtualMachines/read",
    "Microsoft.Compute/virtualMachines/runCommands/write",
    "Microsoft.Compute/virtualMachines/runCommand/action"
  ],
  "NotActions": [],
  "DataActions": [],
  "NotDataActions": [],
  "AssignableScopes": ["$RG_ID"]
}
EOF
az role definition create --role-definition /tmp/football-ai-run-command-role.json
az role assignment create --assignee-object-id "$PRINCIPAL_ID" \
  --assignee-principal-type ServicePrincipal \
  --role 'Football AI VM Run Command' --scope "$VM_ID"
az role assignment list --assignee "$PRINCIPAL_ID" --scope "$VM_ID" -o table
```

Le subject ci-dessus reflète le format immuable **réellement observé** pour ce dépôt. L'identité fédérée du backend fonctionne déjà en production : ne pas la recréer pour ajouter Streamlit. Avant tout changement d'identité, contrôler la valeur actuelle via `gh api repos/saadid10/Football_Tactical_AI/actions/oidc/customization/sub` et la configuration Azure existante.

Le rôle Run Command permet de lancer un script **en root sur cette VM** : protéger strictement `main`, les workflows et l'environnement `production`. Le projet public ne doit jamais envoyer une PR non fiable sur un runner auto-hébergé local. L'agent Azure VM doit être opérationnel et la VM doit pouvoir accéder à Azure, GitHub, GHCR et au domaine public en HTTPS sortant. Azure Run Command limite la sortie renvoyée ; le marqueur final `FOOTBALL_DEPLOY_OK` est exigé par le job.

## Configuration GitHub par le propriétaire du dépôt

Dans `saadid10/Football_Tactical_AI` :

1. **Settings → Environments → New environment**, nom exact `production`. Dans *Deployment branches and tags*, choisir *Selected branches and tags* et ajouter seulement `main`. Ne pas imposer de reviewer obligatoire si l'objectif est un déploiement entièrement automatique ; appliquer la revue des PR et la protection de branche sur `main`.
2. Dans l'environnement `production`, ajouter trois **Variables** : `AZURE_CLIENT_ID=$CLIENT_ID`, `AZURE_TENANT_ID=$TENANT_ID`, `AZURE_SUBSCRIPTION_ID=$SUB_ID`. Il n'y a **aucun client secret** Azure. Éviter de placer ces valeurs dans le code même si ce sont des identifiants non secrets.
3. Conserver le secret Actions `SONAR_TOKEN` existant. Autoriser `GITHUB_TOKEN` avec `packages: write` pour le job Docker ; le YAML demande cette permission seulement pour ce job. Vérifier la politique Actions et la protection de `main` avec le propriétaire, car Mehdi n'a pas forcément les droits admin du dépôt.
4. Après le premier push GHCR, vérifier que le package `football_tactical_ai` est **privé**, relié au repository, et que le workflow a le droit d'écriture sur ce package. Ne pas rendre l'image publique.

Le `LABEL org.opencontainers.image.source` du Dockerfile relie l'image au dépôt lors de la publication. `GITHUB_TOKEN` est fourni temporairement par GitHub Actions ; aucun PAT de publication n'est nécessaire dans les secrets GitHub.

## Accès en lecture au package privé sur la VM

**Avant le premier push déclenchant le CD**, préparer une seule fois l'authentification GHCR sur la VM depuis une session d'administration existante et sûre (Azure Bastion, console ou accès déjà autorisé). Le `docker login` peut être effectué avant la création du package ; vérifier ensuite que le compte possède l'accès en lecture au package privé. Aucun port SSH supplémentaire n'est à ouvrir. Utiliser un PAT **classic** dédié avec seulement `read:packages`, possédé par un compte qui aura accès au package. Ne jamais le coller dans un ticket, le chat, un workflow, Azure Run Command ou le `.env`. Le fichier Docker de connexion n'est qu'encodé en base64 : il doit rester lisible par root seul.

```bash
sudo install -d -o root -g root -m 700 /home/azureuser/football-deployment/ghcr-auth
read -rsp 'GHCR read-only token: ' GHCR_READ_TOKEN; printf '\n'
printf '%s' "$GHCR_READ_TOKEN" | sudo env DOCKER_CONFIG=/home/azureuser/football-deployment/ghcr-auth \
  docker login ghcr.io -u '<compte GitHub autorisé>' --password-stdin
unset GHCR_READ_TOKEN
sudo chmod 600 /home/azureuser/football-deployment/ghcr-auth/config.json
sudo test -f /home/azureuser/football-deployment/.env
sudo docker volume inspect football-ai-data --format '{{.Mountpoint}}'
sudo docker inspect football-tactical-ai --format '{{json .HostConfig.PortBindings}}'
```

Le dernier contrôle doit montrer seulement `127.0.0.1:8000`. Si la configuration réelle de la VM diffère du contrat, le script **échouera avant de toucher au conteneur** ; examiner la situation et adapter le script après revue, sans changer la VM à l'aveugle. Le premier lancement exige aussi au moins 1 Gio libre sur les systèmes de fichiers du déploiement et du volume SQLite, et suffisamment de place pour deux copies de la base plus 512 Mio. Si le conteneur actuel a été créé avec Docker Compose, éviter de relancer l'ancien `docker compose up` sans revoir sa configuration : il pourrait recréer un conteneur à partir de l'ancienne image.

## Premier run et preuves à relever

Après revue du changement et autorisation de commit/push, merger la PR vers `main` ou pousser un commit approuvé. Le push déclenchera automatiquement les sept jobs. Vérifier dans GitHub Actions : six gates verts, image ID testé = image ID publié, digest `sha256:…`, job Azure vert et marqueur final. Puis relever sur la VM et en HTTPS :

```bash
sudo docker inspect football-tactical-ai --format '{{.Config.Image}} {{.State.Health.Status}} {{json .HostConfig.PortBindings}}'
sudo docker exec football-tactical-ai python -m scripts.ci_verify_package \
  --package /opt/app/champion --expected-sha '<SHA modèle du job MLflow>'
sudo docker volume inspect football-ai-data --format '{{.Mountpoint}}'
curl -fsS https://football-tactical-ai-mahdi.austriaeast.cloudapp.azure.com/health
curl -fsS https://football-tactical-ai-mahdi.austriaeast.cloudapp.azure.com/models
sudo cat /home/azureuser/football-deployment/last-deployment.json
```

Ne pas afficher le `.env`, les enregistrements utilisateurs ou les tokens dans les preuves. La valeur `Config.Image` doit être exactement le digest produit par le job Docker. Vérifier aussi que le port public 8000 reste fermé et que Caddy sert le certificat HTTPS.

## Rollback et restauration SQLite

Un échec de démarrage, de santé, de modèle ou de version durant le déploiement déclenche le retour automatique au conteneur précédent et fait échouer le job. Le conteneur précédent reste arrêté sous le nom `football-tactical-ai-previous` après un succès. Une sauvegarde SQLite cohérente est déposée sous `football-deployment/backups/` avec permissions `0600` ; `last-deployment.json` en indique le chemin. Le rollback **ne restaure pas la base** automatiquement afin de ne pas effacer les écritures récentes.

Pour un retour manuel à la version précédente, examiner d'abord le digest courant. Depuis un checkout local accessible par Azure Cloud Shell, créer le wrapper shell puis appeler Run Command :

```bash
cat > /tmp/football-rollback.sh <<'SH'
#!/bin/sh
python3 - "$1" <<'PY_ROLLBACK'
SH
cat deployment/azure/remote_rollback.py >> /tmp/football-rollback.sh
printf '\nPY_ROLLBACK\n' >> /tmp/football-rollback.sh
az vm run-command invoke -g rg-football-tactical-ai -n vm-football-ai \
  --command-id RunShellScript --scripts @/tmp/football-rollback.sh \
  --parameters '<digest GHCR actuellement déployé>'
```

`remote_rollback.py` est du Python ; le wrapper shell est requis pour Azure Run Command. Ne lancer qu'après avoir vérifié le digest.

Si une **restauration des données** est nécessaire, choisir explicitement la sauvegarde et planifier l'interruption d'écriture : arrêter l'API, archiver les fichiers courants `football_ai.db`, `football_ai.db-wal` et `football_ai.db-shm` hors du volume, copier la sauvegarde choisie avec l'API SQLite `backup()` dans `football_ai.db`, vérifier `PRAGMA integrity_check`, redonner la propriété à l'UID 10001, puis redémarrer et tester comptes, historiques et `/health`. Ne jamais remettre une base sauvegardée en place pendant que l'API écrit. Conserver l'archive des données avant restauration ; une restauration remplace les écritures survenues depuis le snapshot. Cette opération reste **manuelle** et n'est pas déclenchée par le pipeline.

## Sources officielles

- [Azure OIDC depuis GitHub Actions](https://learn.microsoft.com/en-us/azure/developer/github/connect-from-azure-openid-connect)
- [Identité managée et credential fédéré GitHub](https://learn.microsoft.com/en-us/azure/active-directory/workload-identities/workload-identity-federation-create-trust-user-assigned-managed-identity)
- [Run Command Linux et permissions](https://learn.microsoft.com/en-us/azure/virtual-machines/linux/run-command)
- [Azure CLI Run Command](https://learn.microsoft.com/en-us/cli/azure/vm/run-command)
- [GHCR et permissions de package](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry)
- [Environnements GitHub](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments)
