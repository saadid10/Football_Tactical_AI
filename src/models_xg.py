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


def prepare_xg_dataset(shots_df: pd.DataFrame):
    """
    Prepare la matrice de features X, le vecteur cible y et les groupes (match_id)
    pour l'entrainement et la validation croisee du modele xG.
    """
    features = ["distance_to_goal", "shot_angle_deg", "is_header", "is_penalty"]
    
    clean_df = shots_df.dropna(subset=features + ["is_goal"]).copy()
    
    X = clean_df[features]
    y = clean_df["is_goal"].astype(int)
    groups = clean_df["match_id"] if "match_id" in clean_df.columns else pd.Series(range(len(clean_df)))
    
    return X, y, groups, clean_df


def train_baseline_xg(X: pd.DataFrame, y: pd.Series):
    """
    Entraine une regression logistique standard (sans ponderation artificielle des classes)
    afin de produire des probabilites bien calibrees (Brier Score faible).
    """
    model = LogisticRegression(solver="lbfgs", random_state=42)
    model.fit(X, y)
    return model


def evaluate_with_group_kfold(X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_splits: int = 5):
    """
    Evalue le modele en validation croisee par groupe de matchs (GroupKFold).
    Garantit une evaluation sans fuite de donnees (Out-of-Fold / Hors echantillon).
    """
    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros(len(y))
    
    for train_idx, val_idx in gkf.split(X, y, groups):
        m = LogisticRegression(solver="lbfgs", random_state=42)
        m.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof_preds[val_idx] = m.predict_proba(X.iloc[val_idx])[:, 1]
        
    cv_metrics = {
        "cv_roc_auc": float(roc_auc_score(y, oof_preds)),
        "cv_brier_score": float(brier_score_loss(y, oof_preds)),
        "cv_log_loss": float(log_loss(y, oof_preds)),
        "constant_baseline_brier": float(brier_score_loss(y, np.full_like(y, y.mean(), dtype=float))),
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
    metrics_path = REPORTS_DIR / "metrics_xg.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
        
    return final_model, all_metrics, model_path, metrics_path
