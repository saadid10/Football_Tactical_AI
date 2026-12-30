"""Build a reproducible xG notebook; --execute records real cell outputs."""

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "source": text.splitlines(keepends=True),
        "outputs": [],
    }


def generate(execute=False):
    cells = [
        markdown(
            "# Football Tactical AI — xG et validation par match\n"
            "Baseline reproductible : les tirs d'un même match restent dans le même pli.\n"
            "Comparaison prédéfinie : logistique sans pondération, ancienne variante équilibrée et constante d'entraînement."
        ),
        code("""from pathlib import Path
import sys
import pandas as pd
ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data_loader import load_match_catalog, load_events
from src.features import extract_shots_features
from scripts.evaluate_xg import run_pipeline
print("Racine :", ROOT)
"""),
        markdown("## 1. Catalogue et exploration des tirs"),
        code("""catalog = load_match_catalog().sort_values("match_id")
print(catalog[["match_id", "label"]].to_string(index=False))
shots = pd.concat([extract_shots_features(load_events(int(mid))) for mid in catalog.match_id], ignore_index=True)
print(f"Tirs : {len(shots)} | Buts : {shots.is_goal.sum()} | Matchs : {shots.match_id.nunique()}")
print(shots.groupby("is_goal")[["distance_to_goal", "shot_angle_deg"]].agg(["count", "mean"]).round(3).to_string())
"""),
        markdown(
            "## 2. Validation leave-one-match-out\n"
            "Chaque pli apprend sur tous les autres matchs et prédit les tirs du match retiré. "
            "La constante utilise exclusivement le taux de buts des matchs d'entraînement. "
            "Le modèle exporté est ensuite réentraîné sur tout le corpus et reste distinct des modèles de validation."
        ),
        code("""report = run_pipeline()
print(pd.DataFrame(report["metrics"]).T.round(4).to_string())
for fold in report["folds"]:
    assert not set(fold["train_match_ids"]) & set(fold["test_match_ids"])
    print("Apprentissage :", fold["train_match_ids"], "| Evaluation :", fold["test_match_ids"], "| Tirs test :", fold["test_shots"])
print("Inventaire :", report["inventory"])
"""),
        markdown(
            "## 3. Prédictions traçables et limites\n"
            "La calibration est descriptive (quatre groupes de probabilités). "
            "Le corpus est trop petit pour affirmer une calibration ou une généralisation robustes. "
            "Cette validation croisée ne constitue pas un test externe final."
        ),
        code("""predictions = pd.read_csv(ROOT / "reports/xg_oof_predictions.csv")
print(predictions.head(10).round(4).to_string(index=False))
print("Métriques et empreintes : reports/xg_evaluation.json")
print("Graphique : reports/xg_calibration.png")
print("Modèle déployé :", report["deployment_model"]["path"])
"""),
        markdown(
            "![Calibration hors match](../reports/xg_calibration.png)\n\n"
            "Suite du projet : élargir le corpus, confirmer les résultats, puis développer xT, profilage et explicabilité."
        ),
    ]
    if execute:
        namespace = {"__name__": "__main__"}
        old_cwd = Path.cwd()
        try:
            os.chdir(ROOT)
            for count, cell in enumerate((c for c in cells if c["cell_type"] == "code"), 1):
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer):
                    exec(compile("".join(cell["source"]), f"notebook-cell-{count}", "exec"), namespace)
                cell["execution_count"] = count
                cell["outputs"] = [
                    {"output_type": "stream", "name": "stdout", "text": buffer.getvalue().splitlines(keepends=True)}
                ]
        finally:
            os.chdir(old_cwd)
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": sys.version.split()[0]},
        },
        "nbformat": 4,
        "nbformat_minor": 2,
    }
    target = ROOT / "notebooks/01_exploration_and_xg_baseline.ipynb"
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Notebook {'executed and ' if execute else ''}saved: {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    generate(parser.parse_args().execute)
