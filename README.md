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
├── open-data/              # Dataset StatsBomb (Events & 360) - [Ignoré par Git]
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
├── models/                 # Modèles entraînés (xG, xT, Clustering)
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

### 4. Lancer le Dashboard Streamlit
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
