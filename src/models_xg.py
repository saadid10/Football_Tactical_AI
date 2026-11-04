import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import train_test_split
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


def prepare_xg_dataset(shots_df: pd.DataFrame):
    """
    Prepare la matrice de features X et le vecteur cible y
    pour l'entrainement du modele Expected Goals (xG).
    """
    # Features geometriques de base
    features = ["distance_to_goal", "shot_angle_deg", "is_header", "is_penalty"]
    
    # Nettoyage des valeurs manquantes eventuelles
    clean_df = shots_df.dropna(subset=features + ["is_goal"]).copy()
    
    X = clean_df[features]
    y = clean_df["is_goal"]
    
    return X, y, clean_df


def train_baseline_xg(X: pd.DataFrame, y: pd.Series):
    """
    Entraine un modele de regression logistique servant de baseline
    pour estimer la probabilite de marquer selon la geometrie du tir.
    """
    model = LogisticRegression(class_weight="balanced", random_state=42)
    model.fit(X, y)
    return model


def evaluate_xg_model(model, X: pd.DataFrame, y: pd.Series):
    """
    Calcule les metriques cles de validation recommandees dans le cahier des charges :
    - ROC-AUC : discrimination
    - Log-Loss : penalite probabiliste
    - Brier Score : calibration
    """
    probs = model.predict_proba(X)[:, 1]
    
    metrics = {
        "roc_auc": roc_auc_score(y, probs) if len(np.unique(y)) > 1 else np.nan,
        "log_loss": log_loss(y, probs),
        "brier_score": brier_score_loss(y, probs)
    }
    return metrics, probs


def save_model(model, filename: str = "xg_baseline.joblib"):
    """Sauvegarde le modele entraine dans le dossier models."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODELS_DIR / filename
    joblib.dump(model, save_path)
    return save_path
