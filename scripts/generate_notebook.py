import json
from pathlib import Path

notebook_data = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# ⚽ Football Tactical AI — Module 2 : Expected Goals (xG) Baseline\n",
    "**Projet 5ème Année IADATA** | *Auteurs : Saad-Eddine ID HAISSOUN, Ziad ZARHOUN, Mahdi ELMESKINI*\n",
    "\n",
    "Ce notebook implémente la première version (baseline) du modèle **Expected Goals (xG)** selon la méthodologie **CRISP-DM** décrite dans le cahier des charges :\n",
    "1. **Acquisition & Exploration (EDA)** des événements StatsBomb.\n",
    "2. **Feature Engineering Géométrique** : calcul de la distance au but et de l'angle d'ouverture du tir sur le référentiel $120 \\times 80$.\n",
    "3. **Entraînement supervisé** : Modèle de régression logistique.\n",
    "4. **Évaluation probabiliste** : ROC-AUC, Brier Score, Log-Loss et courbe de calibration.\n",
    "5. **Benchmark** : comparaison avec le xG officiel de StatsBomb."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Configuration pour Google Colab (optionnel) ou Exécution Locale\n",
    "import sys\n",
    "from pathlib import Path\n",
    "\n",
    "# Si exécuté sous Colab, cloner le projet ou installer les dépendances\n",
    "try:\n",
    "    import google.colab\n",
    "    IN_COLAB = True\n",
    "    print(\"💻 Exécution détectée sous Google Colab.\")\n",
    "    !pip install -q mplsoccer pandas numpy matplotlib scikit-learn seaborn\n",
    "except ImportError:\n",
    "    IN_COLAB = False\n",
    "    print(\"🖥️ Exécution en local (VS Code / JupyterLab).\")\n",
    "\n",
    "# Ajouter la racine du projet au sys.path\n",
    "ROOT = Path.cwd().resolve()\n",
    "if ROOT.name == \"notebooks\":\n",
    "    ROOT = ROOT.parent\n",
    "if str(ROOT) not in sys.path:\n",
    "    sys.path.append(str(ROOT))\n",
    "\n",
    "print(f\"Racine du projet : {ROOT}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from mplsoccer import Pitch\n",
    "\n",
    "from src.data_loader import load_match_catalog, load_events\n",
    "from src.features import extract_shots_features\n",
    "from src.models_xg import prepare_xg_dataset, train_baseline_xg, evaluate_xg_model, save_model\n",
    "\n",
    "print(\"✅ Tous les modules importés avec succès !\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Chargement et Agrégation des Tirs de plusieurs matchs"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Charger le catalogue des matchs disponibles\n",
    "catalog = load_match_catalog()\n",
    "print(f\"Nombre de matchs avec événements : {len(catalog)}\")\n",
    "display(catalog[[\"match_id\", \"competition\", \"season\", \"label\"]])\n",
    "\n",
    "# Collecter les tirs pour tous les matchs disponibles\n",
    "all_shots_list = []\n",
    "for mid in catalog[\"match_id\"]:\n",
    "    events_df = load_events(mid)\n",
    "    shots_df = extract_shots_features(events_df)\n",
    "    if not shots_df.empty:\n",
    "        all_shots_list.append(shots_df)\n",
    "\n",
    "dataset_shots = pd.concat(all_shots_list, ignore_index=True)\n",
    "print(f\"Total des tirs extraits : {len(dataset_shots)}\")\n",
    "print(f\"Total des buts marqués : {dataset_shots['is_goal'].sum()} (Taux de conversion : {dataset_shots['is_goal'].mean()*100:.1f}%)\")\n",
    "dataset_shots.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Analyse Exploratoire : Distance et Angle vs Probabilité de But"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
    "\n",
    "# Distance au but\n",
    "sns.boxplot(data=dataset_shots, x=\"is_goal\", y=\"distance_to_goal\", ax=axes[0], palette=[\"#3b82f6\", \"#eab308\"])\n",
    "axes[0].set_title(\"Distribution de la Distance au But\")\n",
    "axes[0].set_xticklabels([\"Non But (0)\", \"But (1)\"])\n",
    "axes[0].set_ylabel(\"Distance (Unités StatsBomb)\")\n",
    "\n",
    "# Angle de tir\n",
    "sns.boxplot(data=dataset_shots, x=\"is_goal\", y=\"shot_angle_deg\", ax=axes[1], palette=[\"#3b82f6\", \"#eab308\"])\n",
    "axes[1].set_title(\"Distribution de l'Angle d'Ouverture du Tir\")\n",
    "axes[1].set_xticklabels([\"Non But (0)\", \"But (1)\"])\n",
    "axes[1].set_ylabel(\"Angle (Degrés)\")\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Entraînement du Modèle Baseline (Régression Logistique)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Préparation des données (X et y)\n",
    "X, y, clean_df = prepare_xg_dataset(dataset_shots)\n",
    "print(\"Variables utilisées :\", list(X.columns))\n",
    "\n",
    "# Entraînement de la baseline\n",
    "model = train_baseline_xg(X, y)\n",
    "\n",
    "# Coefficients appris par le modèle\n",
    "coeffs = pd.DataFrame({\n",
    "    \"Feature\": X.columns,\n",
    "    \"Coefficient\": model.coef_[0]\n",
    "}).sort_values(by=\"Coefficient\", ascending=False)\n",
    "print(\"\\n--- Poids des variables dans le modèle ---\")\n",
    "display(coeffs)\n",
    "\n",
    "# Sauvegarder le modèle entraîné\n",
    "saved_path = save_model(model, \"xg_baseline.joblib\")\n",
    "print(f\"\\nModèle sauvegardé dans : {saved_path}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Évaluation et Métriques du Modèle"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "metrics, predicted_probs = evaluate_xg_model(model, X, y)\n",
    "\n",
    "print(\"=== Métriques d'Évaluation du Modèle xG ===\")\n",
    "print(f\"ROC-AUC     : {metrics['roc_auc']:.4f}\")\n",
    "print(f\"Brier Score : {metrics['brier_score']:.4f}\")\n",
    "print(f\"Log-Loss    : {metrics['log_loss']:.4f}\")\n",
    "\n",
    "# Ajouter les prédictions au DataFrame pour comparaison\n",
    "clean_df[\"custom_xg\"] = predicted_probs\n",
    "\n",
    "if \"shot.statsbomb_xg\" in clean_df.columns:\n",
    "    comparison_df = clean_df[[\"player.name\", \"distance_to_goal\", \"shot_angle_deg\", \"is_goal\", \"custom_xg\", \"shot.statsbomb_xg\"]]\n",
    "    print(\"\\n--- Comparaison : Notre Modèle xG vs StatsBomb xG ---\")\n",
    "    display(comparison_df.head(10))\n",
    "    \n",
    "    # Corrélation entre notre modèle et StatsBomb\n",
    "    corr = comparison_df[\"custom_xg\"].corr(comparison_df[\"shot.statsbomb_xg\"])\n",
    "    print(f\"\\nCorrélation de Pearson avec StatsBomb xG : {corr:.4f}\")"
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

ROOT = Path(__file__).resolve().parents[1]
notebook_path = ROOT / "notebooks" / "01_exploration_and_xg_baseline.ipynb"
with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(notebook_data, f, indent=1)

print(f"Jupyter Notebook créé avec succès dans : {notebook_path}")
