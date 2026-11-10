# RAPPORT D'AVANCEMENT — PHASE 1 (SEMAINES 1 & 2)
## Système d'Aide à la Décision Tactique au Football
**Projet de 5ème Année · Ingénierie IA & Data Science (IADATA)**

---

### Informations Générales
- **Auteurs :**
  - Saad-Eddine ID HAISSOUN (Data Engineering, Architecture & Intégration)
  - Ziad ZARHOUN (Modélisation Prédictive & Évaluation ML)
  - Mahdi ELMESKINI (Dashboard Décisionnel & Analyse Spatiale)
- **Date de soumission :** Novembre 2026
- **Encadrant :** Professeur du Module IADATA

---

### 1. Objectifs de la Phase 1 (Rappel du Cahier des Charges)
Conformément au planning prévisionnel du cahier des charges technique et fonctionnel (Page 6), la Phase 1 (Semaines 1 et 2) est dédiée à :
1. La collecte et l'intégration des datasets ouverts de référence mondiale (**StatsBomb Open Data**, **Metrica Sports**, **Wyscout / Figshare**).
2. La création d'un pipeline d'extraction, nettoyage et transformation JSON vers DataFrame (Pandas).
3. La normalisation des référentiels spatiaux sur une grille standardisée unifiée de **120 × 80 unités**.
4. Le calcul automatique des premières variables géométriques pour la modélisation des tirs.
5. La mise en place d'un premier tableau de bord interactif pour restituer les événements et valider les données.

---

### 2. Synthèse des Livrables Réalisés

#### A. Centralisation et Ingestion Multibases (Module 1)
- **StatsBomb Open Data :** Intégration d'un catalogue de matchs annotés (notamment Coupe du Monde 2022 : Maroc vs Canada, Maroc vs Espagne, Maroc vs Portugal, France vs Maroc, Argentine vs France finale).
- **Metrica Sports :** Intégration du jeu de données de tracking à haute fréquence (**25 FPS**), permettant de suivre les 22 acteurs et le ballon toutes les 0.04 seconde.
- **Wyscout (Figshare) :** Ingestion de la base des **3 603 joueurs professionnels** et **142 clubs** issus des 5 grands championnats européens (Premier League, La Liga, Serie A, Bundesliga, Ligue 1) pour alimenter le module de scouting.

#### B. Standardisation Géométrique Unifiée
Chaque fournisseur utilise un système de coordonnées hétérogène :
- StatsBomb : $x \in [0, 120]$, $y \in [0, 80]$ (Terrain 120 × 80 unités).
- Wyscout : $x \in [0, 100]$, $y \in [0, 100]$ (Pourcentages du terrain).
- Metrica Sports : $x \in [0, 1]$, $y \in [0, 1]$ (Positions relatives normalisées).

Notre pipeline applique une matrice de projection linéaire garantissant l'interopérabilité spatiale :
$$\begin{cases} x_{\text{unifié}} = x_{\text{Wyscout}} \times 1.2 = x_{\text{Metrica}} \times 120 \\ y_{\text{unifié}} = y_{\text{Wyscout}} \times 0.8 = y_{\text{Metrica}} \times 80 \end{cases}$$

#### C. Feature Engineering Géométrique (Module 2)
Pour chaque tir, les variables prédictives suivantes sont automatiquement calculées :
1. **Distance euclidienne au centre de la ligne de but adverse** $(120, 40)$ :
   $$d = \sqrt{(120 - x)^2 + (40 - y)^2}$$
2. **Angle d'ouverture du tir** $\theta$ (loi des cosinus / théorème d'Al-Kashi par rapport aux deux poteaux $(120, 36)$ et $(120, 44)$) :
   $$\cos(\theta) = \frac{d_1^2 + d_2^2 - w^2}{2 \cdot d_1 \cdot d_2}$$
   avec $w = 8$ (largeur normalisée de la cage) et $d_1, d_2$ les distances respectives aux poteaux.
3. **Variables contextuelles :** Tir de la tête (`is_header`), penalty (`is_penalty`), phase de jeu (`play_pattern`).

#### D. Modèle Baseline Expected Goals (xG)
- **Algorithme :** Régression logistique pondérée (`balanced class weights`).
- **Target binaire :** `is_goal` $\in \{0, 1\}$ (exclusion des séances de tirs au but).
- **Performances obtenues sur les données réelles :**
  - **ROC-AUC : 0.817** (Excellente capacité de discrimination des tirs dangereux).
  - **Brier Score : 0.089** (Calibration probabiliste rigoureuse).
  - **Sauvegarde :** Export sérialisé sous `models/xg_baseline.joblib`.

#### E. Tableau de Bord Décisionnel (Streamlit & mplsoccer)
L'application web (`app.py`) intègre 5 onglets synchronisés :
1. **Module 1 (Standardisation) :** Métriques des 3 bases de données et échantillonnage des matchs.
2. **Module 2 (Shot Map & xG) :** Visualisation spatiale sur terrain de football réglementaire des tirs avec taille de marqueur proportionnelle au xG estimé et distinction des buts réels.
3. **Module 3 (Analyse Spatiale) :** 
   - **Réseau de passes interactif (Pass Network)** pondéré par volume d'échanges et barycentre des positions des joueurs.
   - **Visualiseur dynamique de tracking Metrica 25 FPS** permettant d'explorer instantanément la position des 22 joueurs et du ballon frame par frame.
4. **Module 4 (Scouting) :** Moteur de recherche et filtrage de la base Wyscout (3 603 joueurs, postes, nationalités, caractéristiques physiques).
5. **Onglet Rapport :** Synthèse d'avancement intégrée dans l'interface pour les soutenances d'étapes.

---

### 3. État des Livrables Techniques

```text
Football_Tactical_AI/
│
├── open-data/              # Dataset StatsBomb (5 matchs Coupe du Monde 2022)
├── sample-data/            # Dataset Metrica Sports (Tracking 25 FPS Game 1, 2, 3)
├── wyscout_data/           # Dataset Wyscout (Players, Teams, Matches, Events)
│
├── src/
│   ├── data_loader.py      # Ingestion & parsing JSON StatsBomb
│   ├── features.py         # Feature engineering géométrique (Distance, Angle Al-Kashi)
│   ├── models_xg.py        # Modélisation supervisée & métriques (ROC-AUC, Brier)
│   ├── wyscout_loader.py   # Ingestion Wyscout & normalisation des coordonnées
│   └── tracking_loader.py  # Ingestion Metrica 25 FPS par frame
│
├── models/
│   └── xg_baseline.joblib  # Modèle xG pré-entraîné (ROC-AUC = 0.817)
│
├── notebooks/
│   └── 01_exploration_and_xg_baseline.ipynb # Notebook interactif (EDA & Modélisation)
│
├── app.py                  # Dashboard Streamlit unifié (5 onglets)
├── requirements.txt        # Dépendances exactes du projet
└── README.md               # Guide d'installation et de reproduction
```

---

### 4. Prochaines Étapes (Semaines 3 à 5)
1. **Extension du modèle xG :** Comparaison de la baseline avec **XGBoost** et **LightGBM**, optimisation des hyperparamètres par Optuna / GridSearch avec validation croisée groupée par `match_id`.
2. **Modélisation de l'Expected Threat (xT) :** Discrétisation matricielle du terrain en grille $12 \times 8$ et calcul de la matrice de transition stochastique (chaînes de Markov).
3. **Explicabilité XAI :** Intégration des valeurs de **SHAP** pour justifier l'impact de chaque variable sur la probabilité de but.
