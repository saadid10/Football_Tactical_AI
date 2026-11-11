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
├── wyscout_data/           # Dataset Wyscout / FBref (Scouting) - [Ignoré par Git]
│
├── src/                    # Code source modulaire
│   ├── __init__.py
│   └── data_loader.py      # Pipeline de chargement et standardisation JSON -> DataFrame
│
├── data/
│   └── processed/          # Tables nettoyées et CSV exportés
│
├── models/                 # Modèle xG entraîné (xT et clustering à développer)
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
python -m scripts.generate_notebook --execute
python -m unittest discover -s tests -v
python scripts/check_dashboard.py
python -m scripts.generate_progress_report
```
Le premier script produit `reports/xg_evaluation.json`, les prédictions hors match en CSV,
un graphique de calibration et le modèle local. Le second exécute les cellules du notebook
et conserve leurs sorties. La validation retire un match entier de l’entraînement à chaque pli.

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


## État réel du prototype — 11 novembre 2026

- Corpus local : **10 matchs, 38 998 événements, 221 tirs hors séances de tirs au but, 27 buts**.
- Wyscout : **3 603 joueurs et 142 équipes**, consultation des fiches et filtres.
- Metrica : **2 matchs CSV pris en charge**, match 3 présent dans un autre format.
- Aucun fichier StatsBomb 360 dans le dossier local attendu ; module non intégré.
- Développés : loaders, conversions, variables géométriques, baseline xG, shot maps,
  réseaux de passes par volume, visualiseur de tracking et filtres joueurs.
- À développer : xT, Pitch Control/Voronoï, clustering, similarité et SHAP.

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
