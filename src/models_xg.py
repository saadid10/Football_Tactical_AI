import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FEATURE_COLUMNS = ["distance_to_goal", "shot_angle_deg", "is_header", "is_penalty"]


def prepare_xg_dataset(shots_df: pd.DataFrame):
    """
    Prepare la matrice de features X, le vecteur cible y et les groupes (match_id)
    pour l'entrainement et la validation croisee du modele xG.
    """
    features = FEATURE_COLUMNS
    
    clean_df = shots_df.dropna(subset=features + ["is_goal"]).copy()
    
    X = clean_df[features]
    y = clean_df["is_goal"].astype(int)
    if "match_id" not in clean_df or clean_df["match_id"].isna().any():
        raise ValueError("match_id est requis : aucun repli vers une séparation par tir.")
    groups = clean_df["match_id"]
    
    return X, y, groups, clean_df


def train_baseline_xg(X: pd.DataFrame, y: pd.Series, class_weight=None):
    """
    Entraine une regression logistique standard (sans ponderation artificielle des classes)
    La calibration doit etre mesuree ; elle n'est pas garantie par cet algorithme.
    """
    model = LogisticRegression(solver="lbfgs", class_weight=class_weight, random_state=42, max_iter=1000)
    model.fit(X, y)
    return model


def evaluate_with_group_kfold(X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_splits: int = 5):
    """
    Evalue le modele en validation croisee par groupe de matchs (GroupKFold).
    Garantit une evaluation sans fuite de donnees (Out-of-Fold / Hors echantillon).
    """
    if not 2 <= n_splits <= groups.nunique():
        raise ValueError("Le nombre de plis doit etre compris entre 2 et le nombre de matchs.")
    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros(len(y))
    constant_preds = np.zeros(len(y))
    
    for train_idx, val_idx in gkf.split(X, y, groups):
        if y.iloc[train_idx].nunique() < 2:
            raise ValueError("Deux classes sont requises dans chaque pli d'entrainement.")
        m = train_baseline_xg(X.iloc[train_idx], y.iloc[train_idx])
        oof_preds[val_idx] = m.predict_proba(X.iloc[val_idx])[:, 1]
        constant_preds[val_idx] = y.iloc[train_idx].mean()
        
    cv_metrics = {
        "cv_roc_auc": float(roc_auc_score(y, oof_preds)),
        "cv_brier_score": float(brier_score_loss(y, oof_preds)),
        "cv_log_loss": float(log_loss(y, oof_preds, labels=[0, 1])),
        "constant_baseline_brier": float(brier_score_loss(y, constant_preds)),
        "constant_baseline_log_loss": float(log_loss(y, constant_preds, labels=[0, 1])),
        "protocol": f"GroupKFold(n_splits={n_splits}) by match_id",
        "n_samples": int(len(y)),
        "n_goals": int(y.sum()),
        "goal_rate": float(y.mean())
    }
    return cv_metrics, oof_preds


def train_and_export_pipeline(shots_df: pd.DataFrame):
    """
    Execute l'entrainement complet, l'evaluation in-sample et cross-validation,
    sauvegarde le modele (.joblib) et exporte le fichier de metriques reproductibles (.json).
    """
    X, y, groups, clean_df = prepare_xg_dataset(shots_df)
    
    # 1. Modele final entraine sur tout le corpus
    final_model = train_baseline_xg(X, y)
    in_sample_probs = final_model.predict_proba(X)[:, 1]
    
    # 2. Evaluation hors-echantillon (Cross-Validation GroupKFold)
    cv_metrics, oof_probs = evaluate_with_group_kfold(X, y, groups, n_splits=min(5, len(groups.unique())))
    
    # Metriques in-sample
    in_sample_metrics = {
        "in_sample_roc_auc": float(roc_auc_score(y, in_sample_probs)),
        "in_sample_brier_score": float(brier_score_loss(y, in_sample_probs)),
        "in_sample_log_loss": float(log_loss(y, in_sample_probs))
    }
    
    all_metrics = {**in_sample_metrics, **cv_metrics}
    
    # 3. Sauvegarde du modele
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "xg_baseline.joblib"
    joblib.dump(final_model, model_path)
    
    # 4. Sauvegarde des metriques
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    # This optional GroupKFold experiment has a separate filename from the
    # canonical leave-one-match-out report produced by scripts.evaluate_xg.
    metrics_path = REPORTS_DIR / "metrics_xg_groupkfold.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
        
    return final_model, all_metrics, model_path, metrics_path


def evaluate_xg_model(model, X, y):
    """Evaluate supplied rows; callers must specify whether these are held out."""
    probabilities = model.predict_proba(X)[:, 1]
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)) if y.nunique() > 1 else None,
        "log_loss": float(log_loss(y, probabilities, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, probabilities)),
    }, probabilities


def save_model(model, filename="xg_baseline.joblib"):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / filename
    joblib.dump(model, path)
    return path
