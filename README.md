# ⚽ Football Tactical AI
### Système d'Aide à la Décision Tactique au Football
**Projet de 5ème Année · Ingénierie IA & Data Science (IADATA)**

---

## 👥 Équipe de Projet
- **Saad-Eddine ID HAISSOUN** : Ingénierie des données, architecture pipeline, coordination et standardisation.
- **Ziad ZARHOUN** : Modélisation prédictive (Expected Goals xG, Expected Threat xT) et métriques d'évaluation.
- **Mahdi ELMESKINI** : Dashboard interactif (Streamlit), visualisations spatiales (mplsoccer), profilage & scouting (Clustering + XAI SHAP).

---

## 🏗️ Structure du Projet

```text
Football_Tactical_AI/
│
├── open-data/              # Dataset StatsBomb (Events ; 360 non disponible localement) - [Ignoré par Git]
├── sample-data/            # Dataset Metrica Sports (Tracking 25 FPS) - [Ignoré par Git]
├── wyscout_data/           # Dataset public Wyscout / Figshare (Scouting) - [Ignoré par Git]
│
├── src/                    # Code source modulaire
│   ├── __init__.py
│   └── data_loader.py      # Pipeline de chargement et standardisation JSON -> DataFrame
│
├── data/
│   └── processed/          # Tables nettoyées et CSV exportés
│
├── models/                 # Modèles xG et clustering ; grille xT exportée dans reports/
├── notebooks/              # Expérimentations EDA et prototypage
├── reports/                # Rapports et métriques
├── docs/                   # Documentation technique
│
├── app.py                  # Application Dashboard Streamlit
├── requirements.txt        # Dépendances Python du projet
└── README.md               # Présentation et guide de démarrage
```

---

## 🚀 Guide de Démarrage Rapide

**Pour un autre membre de l'équipe :** suivre
[`docs/installation_equipe.md`](docs/installation_equipe.md). Les données et modèles
ignorés par Git se récupèrent avec `python -m scripts.setup_project --download-data`
après création de l'environnement et installation des dépendances.

### 1. Activer l'environnement virtuel
Sous Windows (Invite de commandes CMD) :
```cmd
venv\Scripts\activate.bat
```
Ou sous PowerShell :
```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Installer les dépendances
```cmd
python -m pip install -r requirements.txt
```

### 3. Tester le pipeline de données
```cmd
python -m src.data_loader
```

### 4. Reproduire l’évaluation xG (sans téléchargement)
```powershell
python -m scripts.evaluate_xg
python -m scripts.train_xt
python -m scripts.build_scouting
python -m scripts.generate_notebook --execute
python -m unittest discover -s tests -v
python scripts/check_dashboard.py
python -m scripts.generate_progress_report
```
Le premier script produit `reports/xg_evaluation.json`, les prédictions hors match en CSV,
un graphique de calibration et le modèle local. `scripts.generate_notebook --execute`
exécute les cellules du notebook et conserve leurs sorties. La validation retire un match
entier de l’entraînement à chaque pli.

### 5. Lancer le Dashboard Streamlit
```cmd
python -m streamlit run app.py
```
Le tableau de bord s'ouvrira automatiquement à l'adresse : `http://localhost:8501`.

---

## 📊 Modules Fonctionnels (Cahier des Charges)
1. **Module 1 : Ingénierie & standardisation** (Extraction JSON, normalisation grille 120×80, variables géométriques).
2. **Module 2 : Modélisation prédictive des actions** (xG supervisé, xT chaîne de Markov grille 12×8).
3. **Module 3 : Analyse spatiale & collective** (Réseaux de passes xT, Pitch Control Voronoï via Tracking Metrica).
4. **Module 4 : Profilage & explicabilité** (Clustering tactique non supervisé, similarité cosinus, explicabilité locale/globale SHAP).


## État réel du prototype — 23 novembre 2026

- Corpus StatsBomb local utilisé pour xG, xT et réseaux de passes : **10 matchs, 38 998 événements, 221 tirs hors séances de tirs au but, 27 buts**.
- Wyscout : **3 603 fiches joueurs et 142 équipes** ; événements des cinq championnats 2017/18 déjà exploités pour les profils de saison (**3 071 395 événements, 2 568 joueurs distincts**).
- Metrica : **2 matchs CSV pris en charge**, match 3 présent dans un autre format.
- Aucun fichier StatsBomb 360 dans le dossier local attendu ; module non intégré.
- Développés : loaders, conversions, variables géométriques, baseline xG, shot maps,
  réseaux de passes par volume ou xT positif, visualiseur de tracking et filtres joueurs ;
  xT 12 × 8 descriptif, carte et contributions signées par joueur.
- Ajoutés : statistiques de saison, clustering exploratoire, similarité cosinus et cellules Voronoï.
- À compléter : SHAP, validation indépendante, couverture des sources, vitesse et densité adverse.

### Évaluation hors match (10 plis, leave-one-match-out)

| Variante | ROC-AUC | Brier | Log-Loss |
|---|---:|---:|---:|
| Logistique sans pondération | 0,7565 | 0,0889 | 0,3194 |
| Ancienne logistique équilibrée | 0,7481 | 0,1749 | 0,5514 |
| Constante calculée sur l’entraînement | 0,3464 | 0,1081 | 0,3752 |

Le modèle sans pondération améliore le Brier et la Log-Loss face à la constante sur ce corpus.
Les résultats sont exploratoires sur un petit corpus, sans test externe final.
Le modèle de l’interface est réentraîné sur tout le corpus après la validation ; ses prédictions
sur les matchs déjà présents ne sont pas des prédictions hors échantillon.
Les métriques affichées sont lues depuis le JSON et associées aux empreintes du modèle et des événements.
L’API GroupKFold reste disponible pour des expériences complémentaires ; son export est séparé
(`metrics_xg_groupkfold.json`). Les chiffres de ce README viennent du protocole principal Leave-One-Match-Out.
La commande de démonstration est détaillée dans `docs/demo_professeur.md`.

Les quatre modules fonctionnels ci-dessus décrivent le périmètre cible, pas des fonctionnalités toutes terminées.
Le rapport actualisé est dans `reports/rapport_avancement_capstone_2026_11_11.tex`.

## Confrontation au cahier original (23 novembre 2026)

Le cahier original de six pages a été fourni et comparé au code. L'avancement est estimé
à **environ 60–65 % (grille : 62,5 %)** sur les quatre modules à poids égal. Il s'agit d'une grille
de revue, pas d'une note officielle ni de la précision du modèle. Le détail des critères
et les preuves sont dans `reports/progress_audit_2026_11_23.json` et dans le rapport LaTeX actualisé.

Écarts importants : seulement 10 matchs face à l'objectif 300+, pas de 360,
pas de vitesse de progression/densité adverse, pas d'adaptateur pour le troisième tracking,
pas encore de benchmark Understat,
de test final 80/20 réservé ou de calibration apprise. Les 3 603 fiches Wyscout ne sont pas
équivalentes à 3 603 profils de performance. Le clustering et la similarité cosinus sont
fonctionnels à titre exploratoire ; SHAP reste à développer.

### Ajout concret de ce jour : Expected Threat

`python -m scripts.train_xt` ajuste un modèle descriptif 12 × 8 aux actions locales et exporte
`reports/xt_model.json`, `reports/xt_scored_moves.csv`, `reports/xt_player_totals.csv` et `reports/xt_heatmap.png`.
Les passes ratées restent comptées dans les tentatives. Seuls les déplacements réussis sont notés,
avec une contribution signée xT(arrivée) − xT(départ). Les coups de pied arrêtés sont inclus.
Le modèle converge sur 20 492 actions ; cette convergence n'est pas une validation prédictive.
Le dashboard montre une carte, les contributions du match et un réseau pondéré par les gains positifs.

La méthode suit le tutoriel officiel mplsoccer :
[Expected threat](https://mplsoccer.readthedocs.io/en/latest/gallery/tutorials/plot_xt.html).

Priorités suivantes : étendre le corpus, réserver le test final, compléter les features,
valider les groupes/similarités et ajouter SHAP.
Le planning du cahier est de 10 semaines ; un pourcentage n'est pas une preuve de respect de ce calendrier.

### Profilage et occupation spatiale ajoutés

`python -m scripts.build_scouting` parcourt les cinq championnats 2017/18 dans l'archive locale,
sans téléchargement et sans extraction. 3 071 395 événements lus produisent des statistiques pour
2 568 joueurs (2 618 profils joueur/championnat). Le modèle utilise 1 867 profils éligibles
(1 854 joueurs) : joueurs de champ, au moins 300 événements et 5 matchs, 12 mesures renseignées.
Les mesures sont des fréquences/parts d'événements, pas des statistiques par 90 minutes.

StandardScaler + KMeans forment 3 groupes (silhouette interne 0,289). Ce sont des styles statistiques
exploratoires, pas des rôles tactiques validés. Le moteur cosinus recherche des profils comparables
en excluant toutes les lignes du joueur cible. Les gardiens sont exclus du modèle.
Les fichiers de métadonnées relient par SHA-256 les profils, le modèle et les sources.

Dans l'onglet tracking, les cellules Voronoï sont bornées au terrain et les surfaces Home/Away
s'additionnent à 100 %. Le modèle est statique, sans vitesse ni temps d'interception.
Les cas symétriques, doublons de positions, bornes et partitions aléatoires sont testés.

Vérification du 23 novembre : 19 tests unitaires réussis, 84 contrôles généraux sans échec,
parcours Streamlit testés, rapport LaTeX compilé. Le détail du fonctionnement et les limites
restent dans le rapport et `docs/demo_professeur.md`.

## Sources originales et couverture par module

Les **10 matchs** concernent le corpus StatsBomb actuellement chargé pour les modèles
xG/xT et les réseaux de passes, pas toutes les données du projet. Wyscout contient déjà
les saisons 2017/18 de Premier League, La Liga, Bundesliga, Ligue 1 et Serie A ; ses
catalogues locaux totalisent **1 826 matchs** et ses événements alimentent le profilage.
Ces matchs Wyscout ne sont pas utilisés par la version actuelle du modèle xG StatsBomb
et ne remplacent pas l'objectif de couverture StatsBomb du cahier des charges.

La provenance est le fournisseur ou la publication d'origine ; GitHub et Figshare
sont des plateformes de diffusion. Les sources retenues sont :

- [StatsBomb Open Data, dépôt publié par Hudl](https://github.com/hudl/open-data) : événements et fichiers 360 pour les matchs sélectionnés par le fournisseur.
- [Metrica Sports Sample Data, dépôt du fournisseur](https://github.com/metrica-sports/sample-data) : trois matchs de démonstration, dont deux au format CSV pris en charge localement.
- [Wyscout, publication scientifique et description des données](https://pmc.ncbi.nlm.nih.gov/articles/PMC6817871/) et [collection Figshare des auteurs](https://figshare.com/collections/Soccer_match_event_dataset/4415000) : événements des championnats et métadonnées.

Audit du 23 novembre : 10 fichiers d'événements StatsBomb et 38 998 événements
recomptés ; empreintes SHA-256 des sources et sorties du profilage conformes à
`reports/scouting_model.json`. Les catalogues distants StatsBomb de Premier League
2015/16 et La Liga 2015/16 listent chacun 380 matchs. C'est une piste d'extension :
leurs fichiers d'événements n'ont pas encore été importés ni contrôlés localement.
Le catalogue Bundesliga 2023/24 vérifié contient 34 matchs, pas une saison complète.

Le détail de l'inventaire, les limites et la prochaine étape figurent dans
[`docs/sources_et_couverture.md`](docs/sources_et_couverture.md).
