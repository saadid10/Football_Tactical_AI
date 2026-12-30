"""Update the existing Markdown and LaTeX progress report from evaluated artifacts.

No new document is opened. Compile the saved .tex with the desktop editor.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/rapport_avancement_capstone_2026_11_11"


def french(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def escape(text):
    mapping = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "→": r"\ensuremath{\rightarrow}",
        "×": r"\ensuremath{\times}",
        "’": "'",
        "–": "--",
        "—": "---",
    }
    return "".join(mapping.get(c, c) for c in text)


def inline(text):
    output = []
    for token in re.split(r"(`[^`]+`|\*\*[^*]+\*\*)", text):
        if token.startswith("`") and token.endswith("`"):
            output.append(r"\texttt{" + escape(token[1:-1]) + "}")
        elif token.startswith("**") and token.endswith("**"):
            output.append(r"\textbf{" + escape(token[2:-2]) + "}")
        else:
            output.append(escape(token))
    return "".join(output)


def latex_body(markdown):
    lines = markdown.splitlines()
    output, environment, i = [], None, 0
    while i < len(lines):
        line = lines[i]
        numbered = bool(re.match(r"^\d+\. ", line))
        desired = "enumerate" if numbered else "itemize" if line.startswith("- ") else None
        if environment and desired != environment:
            output.append("\\end{" + environment + "}")
            environment = None
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                row = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in row):
                    rows.append(row)
                i += 1
            count = len(rows[0])
            if any(len(row) != count for row in rows):
                raise ValueError("Inconsistent column count in report table.")
            widths = [0.22, 0.34, 0.34] if count == 3 else [0.90 / count] * count
            columns = "".join(r">{\raggedright\arraybackslash}p{" + str(w) + r"\textwidth}" for w in widths)
            header = " & ".join(r"\textbf{" + inline(c) + "}" for c in rows[0]) + r" \\"
            output.extend(
                [
                    r"\begin{longtable}{" + columns + "}",
                    r"\toprule",
                    header,
                    r"\midrule\endfirsthead",
                    r"\toprule",
                    header,
                    r"\midrule\endhead",
                    r"\midrule\multicolumn{" + str(count) + r"}{r}{\small Suite à la page suivante}\endfoot",
                    r"\bottomrule\endlastfoot",
                ]
            )
            output.extend(" & ".join(inline(c) for c in row) + r" \\" for row in rows[1:])
            output.append(r"\end{longtable}")
            continue
        if line.startswith("### "):
            output.append(r"\subsection{" + inline(line[4:]) + "}")
        elif line.startswith("## "):
            output.append(r"\section{" + inline(line[3:]) + "}")
        elif desired:
            if environment is None:
                environment = desired
                output.append("\\begin{" + environment + "}")
            content = re.sub(r"^\d+\.\s*", "", line) if numbered else line[2:]
            output.append(r"\item " + inline(content))
        else:
            output.append(inline(line))
        i += 1
    if environment:
        output.append("\\end{" + environment + "}")
    return "\n".join(output)


def generate():
    report = json.loads((ROOT / "reports/xg_evaluation.json").read_text(encoding="utf-8"))
    inventory = report["inventory"]
    scouting_path = ROOT / "reports/scouting_model.json"
    scouting = json.loads(scouting_path.read_text(encoding="utf-8")) if scouting_path.is_file() else None
    xt_path = ROOT / "reports/xt_model.json"
    xt = json.loads(xt_path.read_text(encoding="utf-8")) if xt_path.is_file() else None
    audit_path = ROOT / "reports/progress_audit_2026_11_23.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else None
    lr, balanced, constant = (
        report["metrics"][name] for name in ["logistic", "logistic_balanced", "constant_train_prevalence"]
    )
    match_rows = "\n".join(f"| {m['match_id']} | {m['label'].replace('|', ':')} |" for m in report["matches"])
    body = f"""## Présentation et problématique

Football Tactical AI est un projet Capstone consacré à l'analyse de données de football. Il associe ingénierie des données, apprentissage automatique et restitution dans une interface interactive.

La problématique est : **comment transformer des données hétérogènes de matchs en indicateurs permettant de comprendre la qualité des occasions et l'organisation collective ?**

Le système vise à assister un analyste ou un entraîneur. Le prototype actuel permet l'exploration des matchs, l'estimation de la réussite des tirs, l'étude des échanges entre joueurs et la consultation de fiches de scouting. Les recommandations tactiques automatisées restent une perspective.

## Objectifs et périmètre

Les objectifs du projet sont de standardiser les données, construire un modèle Expected Goals (xG), visualiser les actions et préparer l'analyse offensive avancée et le profilage des joueurs.

Le **xG** est une probabilité estimée de but pour un tir. Un xG de 0,20 représente une estimation de 20 %, sans garantir le résultat. Le **xT** (Expected Threat) valorise les zones du terrain et les déplacements du ballon, y compris sans tir immédiat. Une première version descriptive sur grille 12 × 8 a été implémentée le 23 novembre.

Le périmètre réalisé est distingué des extensions futures dans ce rapport. Les constats reposent sur les fichiers locaux et sur l'exécution des traitements. Le cahier des charges original (six pages, novembre 2026) a été lu le 23 novembre. La conformité reste partielle, comme détaillé ci-dessous.

## Données intégrées et contrôles

| Source | Volume constaté | Utilisation actuelle |
|---|---|---|
| StatsBomb | {inventory['matches']} matchs, {inventory['events']:,} événements | Catalogue, tirs, passes et entraînement xG |
| Tirs hors séances de tirs au but | {inventory['shots_evaluated']} tirs, {inventory['goals']} buts | Apprentissage et validation groupée |
| Wyscout | {inventory['players']:,} joueurs, {inventory['teams']} équipes | Recherche et consultation des fiches |
| Metrica | Deux matchs au format CSV pris en charge | Positions des équipes et du ballon |
| Metrica, match 3 | Fichiers dans un autre format | Adaptateur restant à développer |
| StatsBomb 360 | {inventory['statsbomb_360_files']} fichier JSON dans le dossier attendu | Intégration ultérieure |

Le taux de buts dans les tirs exploités est de **{french(inventory['goals'] / inventory['shots_evaluated'] * 100, 1)} %**. Il décrit ce corpus et ne constitue pas une moyenne générale du football. Les buts contre son camp ne sont pas des tirs marqués de la cible étudiée.

Le corpus, initialement constitué de cinq matchs, contient désormais les rencontres suivantes. Les libellés sont issus du catalogue local et non des commentaires du script de téléchargement.

| Identifiant | Rencontre et date dans le catalogue |
|---|---|
{match_rows}

L'identifiant du match est conservé dans chaque événement et chaque tir. Les séances de tirs au but sont exclues. Le nettoyage des quatre variables du modèle a écarté **{inventory['shots_dropped']} tir** dans cette exécution. Les empreintes SHA-256 des fichiers d'événements et du modèle sont conservées avec les résultats pour identifier le corpus évalué.

## Architecture et fonctionnalités réalisées

Le pipeline suit le parcours : **JSON/CSV → DataFrames Pandas → extraction des variables → apprentissage et évaluation → dashboard Streamlit**.

### Chargement et standardisation

`src/data_loader.py` construit le catalogue StatsBomb, aplatit les événements et extrait les positions des actions. `src/wyscout_loader.py` charge les joueurs et les équipes ; une conversion de coordonnées y est disponible. Les événements des cinq championnats Wyscout sont désormais lus en streaming depuis l'archive locale et agrégés en profils de saison, sans charger simultanément tous les événements en mémoire.

`src/tracking_loader.py` charge une frame Metrica et convertit les positions vers le référentiel commun. Les deux fichiers CSV Home/Away sont requis ; une frame inexistante est signalée. Une position de ballon manquante reste manquante, sans être remplacée par le centre du terrain.

Le référentiel spatial est **120 × 80 unités**. Les conversions sont : Wyscout, x × 1,2 et y × 0,8 ; Metrica, x × 120 et y × 80. Ces unités ne sont pas assimilées directement à des mètres. L'harmonisation des sens d'attaque et l'alignement temporel entre fournisseurs demandent des vérifications supplémentaires.

### Variables et modèle xG

`src/features.py` calcule la distance au centre du but, l'angle d'ouverture entre les poteaux, l'indicateur de tête et l'indicateur de penalty. La cible est `is_goal`, égale à 1 pour un tir marqué et à 0 sinon. Le contexte de jeu est extrait mais n'entre pas encore dans les quatre variables du modèle.

Le modèle principal est une **régression logistique sans pondération des classes**. Ce choix conserve la fréquence observée des buts dans l'objectif d'apprentissage. La calibration reste une propriété à mesurer, pas une garantie de l'algorithme. L'ancienne variante à classes équilibrées est conservée comme comparaison.

### Interface d'analyse

Le dashboard propose cinq onglets : catalogue et standardisation ; carte des tirs et xG ; réseau de passes et tracking ; recherche Wyscout ; synthèse d'avancement et métriques.

Le réseau de passes peut être pondéré par le nombre d'échanges ou par la somme des gains xT positifs, avec un seuil de trois passes pour afficher un lien. Les contributions xT signées restent visibles dans le tableau par joueur. Les positions des joueurs correspondent aux moyennes des positions de départ de leurs passes réussies ; elles ne décrivent pas à elles seules une formation tactique permanente. Le visualiseur Metrica propose les deux matchs CSV, indépendamment du match StatsBomb sélectionné. Sa navigation actuelle reste limitée aux premières frames proposées.

La source du xG est explicitée : modèle local lorsqu'il existe, sinon xG StatsBomb s'il est disponible. Aucune probabilité constante n'est inventée en l'absence de ces sources. Les métriques sont chargées depuis un fichier et masquées lorsque les empreintes du modèle ou des événements ne correspondent plus à l'évaluation.

## Protocole d'évaluation reproductible

La validation principale utilise **Leave-One-Match-Out**, soit {len(report['folds'])} plis pour {inventory['matches']} matchs. À chaque pli :

1. Un match entier est retiré de l'entraînement.
2. Les modèles apprennent sur les autres matchs uniquement.
3. Tous les tirs du match retiré sont prédits.
4. Une référence constante utilise uniquement le taux de buts du pli d'entraînement.

Chaque tir reçoit ainsi une seule prédiction hors match. Les métriques présentées ci-dessous sont calculées sur l'ensemble de ces prédictions, et non sur les prédictions du modèle final réentraîné. Les modèles et variables de cette comparaison sont fixés, sans recherche d'hyperparamètres.

Après l'évaluation, un modèle est réentraîné sur tout le corpus pour alimenter le dashboard. Les prédictions de ce modèle sur les matchs déjà présents sont des prédictions sur des données vues à l'entraînement ; elles sont distinguées des métriques hors match.

L'API GroupKFold introduite pendant l'amélioration du projet est conservée pour des expériences complémentaires. Son export utilise un fichier distinct. Les résultats officiels de cette version proviennent de Leave-One-Match-Out ; les chiffres des deux protocoles ne doivent pas être mélangés.

## Résultats et interprétation

| Variante | ROC-AUC | Brier Score | Log-Loss |
|---|---:|---:|---:|
| Logistique sans pondération | {french(lr['roc_auc'])} | {french(lr['brier_score'])} | {french(lr['log_loss'])} |
| Logistique à classes équilibrées | {french(balanced['roc_auc'])} | {french(balanced['brier_score'])} | {french(balanced['log_loss'])} |
| Constante du pli d'entraînement | {french(constant['roc_auc'])} | {french(constant['brier_score'])} | {french(constant['log_loss'])} |

Une ROC-AUC plus élevée indique un meilleur classement des tirs marqués et non marqués. Des Brier Score et Log-Loss plus faibles indiquent des erreurs probabilistes plus petites.

La logistique sans pondération obtient un Brier inférieur d'environ **{french((1 - lr['brier_score'] / constant['brier_score']) * 100, 1)} %** à celui de la référence constante sur ce corpus. Sa Log-Loss est également inférieure à celle du modèle constant. Les deux variantes logistiques sont évaluées avec exactement les mêmes partitions.

La constante est recalculée dans chaque pli : elle n'est donc pas identique pour tous les tirs de l'évaluation agrégée. Son AUC agrégée peut différer de 0,5 ; elle sert ici surtout de référence pour les erreurs probabilistes.

Une courbe de calibration descriptive, utilisant quatre groupes de probabilités, est exportée dans `reports/xg_calibration.png`. Avec seulement {inventory['goals']} buts, elle ne suffit pas à démontrer une calibration robuste. La validation croisée constitue une évaluation interne exploratoire ; un test final externe reste nécessaire.

## Avancement, vérifications et livrables

| Composant | État de cette version | Suite |
|---|---|---|
| Ingestion StatsBomb | Exécutée sur {inventory['matches']} matchs | Étendre et diversifier le corpus |
| Wyscout : fiches et événements de saison | Agrégats calculés sur cinq championnats | Validation et enrichissement des indicateurs |
| Standardisation et variables | Conversions et caractéristiques implémentées | Vérifier les conventions spatiales |
| Baseline xG | Modèle exporté, comparaison et validation hors match | Confirmer sur de nouvelles données |
| Notebook | Cellules exécutées, sorties enregistrées | Enrichir l'analyse exploratoire |
| Dashboard | Parcours fonctionnels contrôlés automatiquement | Vérification visuelle avant soutenance |
| xT sur grille 12 × 8 | Implémentation descriptive, carte et contributions | Validation empirique indépendante |
| Voronoï | Cellules bornées et parts de surface affichées | Validation tactique et modèles dynamiques éventuels |
| Clustering et similarité | Groupes statistiques et recherche cosinus implémentés | Validation des rôles et des recommandations |
| SHAP | Non implémenté | Explications locales et globales |

Les tests automatisés contrôlent la séparation des matchs, le calcul de la constante sans les étiquettes de test, la présence obligatoire de `match_id`, la gestion d'un pli de test à une classe et la reproduction des métriques à partir du CSV exporté.

Les contrôles fonctionnels Streamlit couvrent les matchs et les équipes, les deux matchs de tracking, les limites de frames proposées, la recherche littérale et nominative, l'absence du modèle et le rejet de métriques périmées. Ils vérifient le fonctionnement programmatique et ne remplacent pas une revue visuelle complète de la mise en page.

Les principaux livrables sont : `reports/xg_evaluation.json`, `reports/xg_oof_predictions.csv`, `reports/xg_calibration.png`, `models/xg_baseline.joblib`, le notebook exécuté, le dashboard et le présent rapport. Le fichier historique `metrics_xg.json` est régénéré à partir de la même évaluation.

## Limites et risques maîtrisés

- Le corpus reste petit et concentré sur la Coupe du monde 2022 ; les résultats ne démontrent pas la généralisation à d'autres compétitions.
- La séparation par match limite le partage des séquences d'un même match entre apprentissage et test, mais des équipes et joueurs reviennent dans plusieurs matchs.
- Le modèle n'utilise encore que quatre variables et ne modélise pas la pression défensive ou la position du gardien.
- Les données StatsBomb, Wyscout et Metrica ne décrivent pas nécessairement les mêmes matchs ou périodes ; aucune fusion individuelle entre fournisseurs n'est revendiquée.
- Le xT est un prototype descriptif ; Voronoï et le scouting sont exploratoires ; SHAP reste à développer.

## Plan de travail proposé

| Priorité | Actions | Livrable attendu |
|---|---|---|
| 1 | Étendre vers 300+ matchs, intégrer 360 et les agrégats saisonniers | Couverture des sources du cahier |
| 2 | Réserver 20 % des matchs pour test, calibrer sur le développement et préparer Understat | Évaluation indépendante |
| 3 | Enrichir les variables puis comparer d'autres modèles avec le même protocole | Comparaison reproductible |
| 4 | Confirmer le xT et Voronoï, adapter le tracking 3, calculer vitesse et densité | Analyse spatiale complète |
| 5 | Valider les groupes de style et les similarités ; ajouter SHAP | Scouting interprétable |
| 6 | Finaliser la documentation et répéter la démonstration | Prototype et soutenance préparés |

Ce planning est une proposition à adapter au calendrier réel. Un pourcentage global d'achèvement ne serait pas justifié sans pondération des tâches et critères d'acceptation.

## Répartition des rôles annoncée

Selon le README, Saad-Eddine ID HAISSOUN prend en charge l'ingénierie des données et l'architecture ; Ziad ZARHOUN, la modélisation et les métriques ; Mahdi ELMESKINI, le dashboard et les visualisations. Cette répartition correspond à l'organisation annoncée, sans constituer un audit individuel des contributions.

## Présentation orale proposée

« Notre projet Capstone, Football Tactical AI, transforme les données de football en indicateurs utiles à l'analyse des matchs. Nous avons développé un pipeline de chargement et de standardisation ainsi qu'un dashboard interactif.

Le corpus contient désormais {inventory['matches']} matchs, {inventory['events']:,} événements et {inventory['shots_evaluated']} tirs hors séances de tirs au but. Le prototype permet d'explorer les occasions, les réseaux de passes, les positions Metrica et les fiches Wyscout.

Nous avons aussi fiabilisé l'évaluation du modèle xG : chaque match est évalué avec un modèle entraîné sur les autres matchs. La régression logistique obtient une AUC d'environ {french(lr['roc_auc'], 3)} et un Brier d'environ {french(lr['brier_score'], 3)}, meilleur que la référence constante sur ce corpus.

Notre prochain objectif est de confirmer ces résultats sur davantage de données, puis de valider les groupes de style et de compléter l'explicabilité SHAP. Le travail réalisé constitue un prototype analytique fonctionnel avec une première validation reproductible. »

## Questions à préparer

**Pourquoi la régression logistique ?** Pour disposer d'une référence simple, interprétable et reproductible avant d'étudier des modèles plus complexes.

**Pourquoi séparer les matchs ?** Des tirs d'un même match partagent un contexte. Retirer un match entier donne une estimation plus pertinente que mélanger ses tirs entre apprentissage et évaluation.

**Le modèle est-il définitivement validé ?** Il dispose d'une validation interne hors match. La robustesse et la généralisation restent à confirmer avec un corpus plus large et un test externe.

**Pourquoi les métriques ont-elles changé ?** Le corpus a augmenté, la pondération du modèle a changé et l'évaluation se fait désormais sur des matchs retirés de l'entraînement. Les anciens chiffres ne sont pas directement comparables.

**Quel est l'apport du projet ?** L'intégration des données, la construction et l'évaluation des indicateurs, puis leur restitution dans une interface. Le projet applique des méthodes connues et ne revendique pas encore une nouvelle méthode scientifique.

**Que montrer au professeur ?** Le catalogue, une carte de tirs, un réseau de passes, une frame Metrica, les filtres Wyscout et le tableau de validation. Préciser que Metrica provient d'un autre jeu de matchs.

## Reproduction et sources internes

Les résultats numériques sont issus de `reports/xg_evaluation.json`, des prédictions hors match et du catalogue local. Les fonctionnalités sont documentées par `app.py` et les modules de `src/`. La répartition des rôles vient du README.

Depuis la racine du projet, avec l'environnement Python activé :

1. Exécuter `python -m scripts.evaluate_xg` pour régénérer l'évaluation et le modèle.
2. Exécuter `python -m scripts.train_xt`, `python -m scripts.build_scouting`, puis `python -m scripts.generate_notebook --execute` pour conserver les sorties du notebook.
3. Exécuter `python -m unittest discover -s tests -v` pour vérifier les invariants de validation.
4. Exécuter `python scripts/check_dashboard.py` pour les contrôles fonctionnels Streamlit.
5. Exécuter `python -m scripts.generate_progress_report` pour mettre à jour ce rapport.
6. Exécuter `python -m streamlit run app.py` pour la démonstration.

Les traitements utilisent les données déjà présentes ; les téléchargements ne sont pas nécessaires à cette reproduction locale. Les métriques et limites doivent être réexaminées après toute modification du corpus ou de l'algorithme.
"""
    if xt is not None:
        xt_section = f"""## Expected Threat ajouté le 23 novembre

Le modèle discrétise le terrain en 96 zones. Il estime les probabilités de tir, de but conditionnel au tir et de transition réussie, puis résout une équation de Bellman par itération. Les passes ratées restent dans le dénominateur et donnent une valeur future nulle. Les tirs au but sont exclus. Les coups de pied arrêtés sont inclus dans cette première version et doivent être étudiés séparément si le protocole l'exige.

Le corpus fournit **{xt['actions_used']} actions**, dont **{xt['move_attempts']} tentatives de déplacement** et **{xt['successful_moves']} déplacements réussis**. Les 96 zones sont observées. L'algorithme converge en **{xt['iterations']} itérations**, avec un résidu inférieur à un milliardième. Cette convergence est une vérification numérique, pas une validation prédictive indépendante.

Le dashboard affiche la carte xT, les contributions nettes par joueur sur le match sélectionné et un réseau de passes pondéré par les gains xT positifs. Les exports sont `reports/xt_model.json`, `reports/xt_scored_moves.csv` et `reports/xt_player_totals.csv`. La méthode de référence est le tutoriel officiel mplsoccer « Expected threat » ; son URL est conservée dans le modèle exporté et dans `src/models_xt.py`.

"""
        body = body.replace(
            "## Protocole d'évaluation reproductible", xt_section + "## Protocole d'évaluation reproductible"
        )
    if scouting is not None:
        scouting_section = f"""## Profils de saison, clustering et similarité ajoutés

Les événements des cinq championnats 2017/18 sont parcourus en streaming. **{scouting['events_processed']} événements** produisent **{scouting['total_profiles']} profils joueur/championnat** pour **{scouting['unique_players']} joueurs distincts**. Un joueur transféré entre championnats peut disposer de plusieurs profils. Les clubs observés viennent des événements et ne sont pas assimilés au club actuel indiqué dans la fiche biographique.

Le modèle utilise douze mesures de style : part de passes, précision des passes, parts de passes vers l'avant et progressives, centres, tirs, duels défensifs, duels aériens, accélérations, position moyenne longitudinale, largeur et présence dans le dernier tiers. Les parts sont calculées sur les événements observés et ne sont pas des mesures par 90 minutes. Une passe progressive correspond ici à une progression d'au moins dix points de pourcentage sur l'axe d'attaque, pas à une distance en mètres.

Les profils éligibles excluent les gardiens et requièrent au moins {scouting['min_events']} événements, {scouting['min_matches']} matchs et les douze caractéristiques renseignées. **{scouting['eligible_profiles']} profils, correspondant à {scouting['eligible_unique_players']} joueurs distincts**, satisfont ces conditions. Les informations biographiques (âge, nationalité, identité) ne servent pas au clustering.

Les variables sont standardisées avant KMeans. Le nombre de groupes est choisi dans une plage fixée de trois à huit, à l'aide de la silhouette interne. Le résultat est **{scouting['selected_k']} groupes**, avec une silhouette de **{french(scouting['silhouette'], 3)}**. Ce score est une mesure de séparation interne et ne démontre pas que les groupes correspondent à des rôles tactiques reconnus.

La similarité cosinus compare les vecteurs standardisés. Le joueur cible est exclu dans tous ses championnats et un filtre permet de restreindre la recherche au même groupe. Les résultats sont des rapprochements statistiques exploratoires, sans validation de recrutement ni correction du niveau des ligues. Les valeurs négatives ne sont pas transformées en scores positifs.

Les exports sont `reports/player_season_profiles.csv`, `reports/scouting_profiles.csv`, `reports/scouting_model.json` et `models/scouting_style.joblib`. Les empreintes relient les profils aux événements, aux fiches et au modèle exporté. SHAP n'est pas implémenté dans cette version.

## Contrôle géométrique par Voronoï

Chaque frame Metrica peut être divisée en cellules attribuées au joueur le plus proche. Les polygones sont bornés aux dimensions du terrain et les parts de surface Home/Away sont affichées. Des tests vérifient que les cellules couvrent exactement le terrain, restent dans ses limites et gèrent les positions dupliquées.

Ce modèle représente une occupation géométrique instantanée dans les unités normalisées utilisées. Il n'utilise ni vitesse, ni orientation, ni temps d'interception et ne doit donc pas être présenté comme une probabilité dynamique de contrôle du ballon.

"""
        body = body.replace("## Limites et risques maîtrisés", scouting_section + "## Limites et risques maîtrisés")
    if audit is not None:
        rows = "\n".join(
            f"| Module {m['module']} : {m['name']} | {french(m['completion_percent'], 0)} % |" for m in audit["modules"]
        )
        audit_section = f"""## Confrontation au cahier des charges et avancement estimé

Source : `Cahier_des_charges_Projet_Football_IADATA.pdf`, six pages, fourni le 23 novembre. Les exigences fonctionnelles figurent aux pages 3 et 4, la validation à la page 5 et le planning à la page 6.

**Estimation de revue : environ 60 à 65 % (calcul de la grille : {french(audit["weighted_completion_percent"], 1)} %).** Les quatre modules reçoivent chacun 25 % du poids ; les critères sont pondérés également à l'intérieur de chaque module. Cette grille est choisie pour l'audit, pas imposée par l'encadrant. Elle ne représente ni une note académique ni la précision d'un modèle. Le détail et les preuves sont conservés dans `reports/progress_audit_2026_11_23.json`.

| Module | Estimation interne |
|---|---:|
{rows}

Le module 4 dispose maintenant de statistiques de saison, d'un clustering exploratoire et d'un moteur cosinus. La pertinence des rôles et des remplaçants n'a pas encore été validée par un analyste et SHAP reste absent. Les poids et critères de la grille précédente sont conservés ; seules les réalisations constatées ont changé. Les éléments déjà utilisables dans le dashboard sont transversaux et ne sont pas comptés une seconde fois.

| Exigence du cahier | État actuel | Écart à combler |
|---|---|---|
| StatsBomb événements et 360, 300+ matchs (p. 4) | 10 matchs et aucun fichier 360 | Élargir le corpus et exploiter les instantanés 360 |
| Tracking : 3 matchs complets (p. 4) | Deux formats CSV lus ; navigation limitée dans l'interface | Adapter le troisième format et étendre la navigation |
| Agrégats saisonniers pour 2 500+ joueurs (p. 4) | 2 568 joueurs observés, 2 618 profils joueur/championnat | Enrichir les indicateurs ; seuils de participation pour le modèle |
| Distance, angle, vitesse et densité adverse (p. 3) | Distance et angle calculés | Ajouter vitesse et densité à partir de positions adaptées |
| Réseaux volume et xT, Voronoï (p. 4) | Deux pondérations et cellules Voronoï disponibles | Valider l’interprétation tactique et les cas d’usage |
| Split 80/20, CV et calibration (p. 5) | CV groupée ; courbe descriptive | Réserver un test par matchs et calibrer sans fuite |
| Benchmark Understat (p. 4) | Absent | Définir des populations et mesures comparables |
| Clustering, cosinus, explications locales/globales (p. 4) | Clustering et cosinus opérationnels ; SHAP absent | Valider les rôles/recommandations puis développer SHAP |

Le cahier parle d'un référentiel de 120 × 80 « mètres » alors que le code utilise les unités normalisées StatsBomb. Cette différence doit être explicitée et ne justifie pas de calculer des vitesses physiques à partir de ces coordonnées sans conversion adaptée.

Le planning prévoit dix semaines, dont S1–2 pour la collecte, S3–5 pour les features et modèles, S6–7 pour clustering/XAI, S8–9 pour le dashboard et S10 pour les tests et la soutenance. L'état actuel couvre des éléments des phases 1 à 4, dont un premier module de profilage, tout en conservant des écarts de données, d'explicabilité et de validation. Sans date de démarrage ou de soutenance confirmée, un retard calendaire précis n'est pas calculé.

"""
        body = body.replace("## Plan de travail proposé", audit_section + "## Plan de travail proposé")
    # French number grouping inside prose and cells.
    for number in [inventory["events"], inventory["players"]]:
        body = body.replace(f"{number:,}", f"{number:,}".replace(",", " "))
    REPORT.with_suffix(".md").write_text(
        "# Rapport d'avancement — Football Tactical AI\n\n"
        "**Capstone · Version consolidée du 23 novembre 2026**\n\n" + body,
        encoding="utf-8",
    )
    # Retain the open document's existing packages, layout, title and author block.
    existing = REPORT.with_suffix(".tex").read_text(encoding="utf-8")
    preamble = existing.split(r"\begin{document}")[0]
    preamble = preamble.replace("11 novembre 2026", "23 novembre 2026")
    abstract = (
        "Ce rapport présente un prototype d'analyse du football associant données, modèle xG et dashboard. "
        f"Le corpus contient {inventory['matches']} matchs et {inventory['shots_evaluated']} tirs. "
        "L'évaluation retire un match entier de l'entraînement à chaque pli. "
        "Les réalisations, résultats exploratoires et fonctionnalités futures sont distingués."
    )
    rendered = preamble + "\\begin{document}\n\\maketitle\n\\begin{abstract}\n" + escape(abstract)
    rendered += "\n\\end{abstract}\n\\tableofcontents\n\\newpage\n" + latex_body(body) + "\n\\end{document}\n"
    REPORT.with_suffix(".tex").write_text(rendered, encoding="utf-8")
    print("Updated existing report:", REPORT.with_suffix(".tex"))


if __name__ == "__main__":
    generate()
