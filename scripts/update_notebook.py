import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
nb_path = ROOT / "notebooks" / "01_exploration_and_xg_baseline.ipynb"

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for cell in nb["cells"]:
    src = "".join(cell.get("source", []))
    if "evaluate_xg_model" in src:
        cell["source"] = [
            "from src.models_xg import train_and_export_pipeline\n",
            "\n",
            "# Entraînement complet avec validation croisée GroupKFold par match\n",
            "model, metrics, m_path, met_path = train_and_export_pipeline(dataset_shots)\n",
            "\n",
            "print('=== Métriques Scientifiques Rigoureuses du Modèle xG ===')\n",
            "print(f\"Tirs totaux : {metrics['n_samples']} | Buts : {metrics['n_goals']} (Taux : {metrics['goal_rate']*100:.1f}%)\")\n",
            "print(f\"\\n[In-Sample / Apprentissage]\")\n",
            "print(f\"ROC-AUC       : {metrics['in_sample_roc_auc']:.4f}\")\n",
            "print(f\"Brier Score   : {metrics['in_sample_brier_score']:.4f}\")\n",
            "print(f\"Log-Loss      : {metrics['in_sample_log_loss']:.4f}\")\n",
            "print(f\"\\n[Out-of-Fold / Validation Croisée GroupKFold (Matchs non vus)]\")\n",
            "print(f\"CV ROC-AUC    : {metrics['cv_roc_auc']:.4f}\")\n",
            "print(f\"CV Brier Score: {metrics['cv_brier_score']:.4f} (Baseline constante : {metrics['constant_baseline_brier']:.4f})\")\n",
            "print(f\"CV Log-Loss   : {metrics['cv_log_loss']:.4f}\")\n"
        ]

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Notebook updated successfully!")
