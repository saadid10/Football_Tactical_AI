"""Shared tactical simulation ('What-If') and inference service for xG, SHAP, and xT.

Used by both the Streamlit dashboard (`app.py`) and the FastAPI backend (`api/`),
ensuring identical feature calculations, model loading, and SHAP decompositions.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
import os
import unicodedata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data_loader import STATSBOMB, load_events, load_match_catalog
from src.explainability import (
    explain_cosine_pair,
    explain_linear_xg,
    explain_scouting_cluster,
    format_xg_feature_value,
    summarize_xg_contributions,
    verify_training_background_file,
)
from src.features import (
    GOAL_X,
    GOAL_Y_CENTER,
    calculate_distance_to_goal,
    calculate_shot_angle,
    extract_shots_features,
)
from src.features_360 import FEATURE_COLUMNS_360, extract_360_shot_context
from src.models_gbdt import explain_nonlinear_xg_shapley
from src.models_xg import FEATURE_COLUMNS
from src.models_xt import PITCH_LENGTH, PITCH_WIDTH, grid_cells, prepare_xt_actions, score_xt_moves
from src.scouting import STYLE_FEATURES, load_scouting_bundle, similar_players
from src.season_corpus import CORPUS as SEASON_CORPUS, REPORTS as SEASON_REPORTS
from src.wyscout_loader import decode_wyscout_text

ROOT = Path(__file__).resolve().parents[1]
WC2022_CORPUS = ROOT / "data" / "corpora" / "wc_2022"
WC2022_REPORTS = ROOT / "reports" / "wc_2022"

SHAP_FEATURE_LABELS_FR: dict[str, str] = {
    "distance_to_goal": "Distance au but",
    "shot_angle_deg": "Angle du tir",
    "is_header": "Tir de la tête",
    "is_penalty": "Penalty",
    "defenders_in_cone": "Défenseurs dans le cône",
    "nearest_defender_dist": "Distance au défenseur le plus proche",
    "opponents_within_3m": "Défenseurs visibles à ≤ 3 unités (hors gardien)",
    "gk_in_cone": "Gardien dans le cône",
    "gk_dist_to_goal": "Distance du gardien au but",
}

STYLE_FEATURE_LABELS_FR: dict[str, str] = {
    "pass_share": "Part de passes",
    "pass_accuracy": "Précision des passes",
    "forward_pass_share": "Passes vers l'avant",
    "progressive_pass_share": "Passes progressives (Δx ≥ 10 pts)",
    "cross_share": "Part de centres",
    "shot_share": "Part de tirs",
    "defensive_duel_share": "Duels défensifs",
    "aerial_duel_share": "Duels aériens",
    "acceleration_share": "Accélérations",
    "mean_start_x": "Hauteur moyenne des actions",
    "wide_share": "Actions dans les couloirs",
    "final_third_share": "Actions dans le dernier tiers",
}

SHOT_PRESETS: dict[str, dict[str, Any]] = {
    "Face au but · Surface (108, 40)": {
        "x": 108.0,
        "y": 40.0,
        "is_header": False,
        "is_penalty": False,
        "defenders_in_cone": 1,
        "nearest_defender_dist": 2.4,
        "opponents_within_3m": 1,
        "gk_in_cone": True,
        "gk_dist_to_goal": 2.2,
    },
    "Point de penalty · Tir au but (108, 40)": {
        "x": 108.0,
        "y": 40.0,
        "is_header": False,
        "is_penalty": True,
        "defenders_in_cone": 0,
        "nearest_defender_dist": 9.5,
        "opponents_within_3m": 0,
        "gk_in_cone": True,
        "gk_dist_to_goal": 0.4,
    },
    "Angle fermé · Côté droit (111, 53)": {
        "x": 111.0,
        "y": 53.0,
        "is_header": False,
        "is_penalty": False,
        "defenders_in_cone": 2,
        "nearest_defender_dist": 1.6,
        "opponents_within_3m": 2,
        "gk_in_cone": True,
        "gk_dist_to_goal": 1.8,
    },
    "Tête au second poteau (113, 45)": {
        "x": 113.0,
        "y": 45.0,
        "is_header": True,
        "is_penalty": False,
        "defenders_in_cone": 2,
        "nearest_defender_dist": 1.1,
        "opponents_within_3m": 2,
        "gk_in_cone": True,
        "gk_dist_to_goal": 1.5,
    },
    "Frappe lointaine · 25m axe (95, 40)": {
        "x": 95.0,
        "y": 40.0,
        "is_header": False,
        "is_penalty": False,
        "defenders_in_cone": 3,
        "nearest_defender_dist": 2.8,
        "opponents_within_3m": 1,
        "gk_in_cone": True,
        "gk_dist_to_goal": 3.0,
    },
}


def normalize_text(value: Any) -> str:
    """Case-insensitive and accent-insensitive string normalizer."""
    decomposed = unicodedata.normalize("NFKD", str(value or ""))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold().strip()


def corpus_paths(corpus_key: str) -> dict[str, Any]:
    """Resolve data root, xG model path, metrics path, and xT path for a corpus key."""
    key = corpus_key.strip().lower()
    if key == "mlflow_champion":
        from src.champion_artifact import verify_champion

        model_path, _ = verify_champion()
        return {
            "corpus_key": "wc_2022",
            "model_id": "mlflow_champion",
            "label": "Mondial 2022 · Champion MLflow local validé",
            "data_root": WC2022_CORPUS,
            "model_path": model_path,
            "baseline_model_path": ROOT / "models" / "wc_2022_xg_baseline_sigmoid.joblib",
            "metrics_path": WC2022_REPORTS / "xg_evaluation.json",
            "xt_path": WC2022_REPORTS / "xt_model.json",
            "uses_360": True,
            "is_nonlinear": True,
        }
    if key in ("demo", "demonstration", "echantillon"):
        return {
            "corpus_key": "demo",
            "label": "Échantillon LOMO · Mondial 2022 (10 matchs)",
            "data_root": STATSBOMB,
            "model_path": ROOT / "models" / "xg_baseline.joblib",
            "baseline_model_path": None,
            "metrics_path": ROOT / "reports" / "xg_evaluation.json",
            "xt_path": ROOT / "reports" / "xt_model.json",
            "uses_360": False,
        }
    if key in ("wc_2022", "wc_2022_360", "wc2022", "wc2022_360"):
        return {
            "corpus_key": "wc_2022",
            "label": "Mondial 2022 · 64 matchs + StatsBomb 360",
            "data_root": WC2022_CORPUS,
            "model_path": ROOT / "models" / "wc_2022_xg_360_sigmoid.joblib",
            "baseline_model_path": ROOT / "models" / "wc_2022_xg_baseline_sigmoid.joblib",
            "metrics_path": WC2022_REPORTS / "xg_evaluation.json",
            "xt_path": WC2022_REPORTS / "xt_model.json",
            "uses_360": True,
        }
    if key in ("wc_2022_baseline", "wc2022_baseline"):
        return {
            "corpus_key": "wc_2022_baseline",
            "label": "Mondial 2022 · 64 matchs (géométrique sans 360)",
            "data_root": WC2022_CORPUS,
            "model_path": ROOT / "models" / "wc_2022_xg_baseline_sigmoid.joblib",
            "baseline_model_path": None,
            "metrics_path": WC2022_REPORTS / "xg_evaluation.json",
            "xt_path": WC2022_REPORTS / "xt_model.json",
            "uses_360": False,
        }
    if key in ("wc_2022_360_gbdt", "wc_2022_gbdt", "wc2022_gbdt"):
        return {
            "corpus_key": "wc_2022",
            "model_id": "wc_2022_360_gbdt",
            "label": "Mondial 2022 · Gradient Boosting Monotone + 360",
            "data_root": WC2022_CORPUS,
            "model_path": ROOT / "models" / "wc_2022_xg_360_gbdt.joblib",
            "baseline_model_path": ROOT / "models" / "wc_2022_xg_baseline_sigmoid.joblib",
            "metrics_path": WC2022_REPORTS / "xg_evaluation.json",
            "gbdt_benchmark_path": WC2022_REPORTS / "xg_gbdt_benchmark.json",
            "xt_path": WC2022_REPORTS / "xt_model.json",
            "uses_360": True,
            "is_nonlinear": True,
        }
    if key in ("epl_2015_16_gbdt", "epl_gbdt", "season_gbdt"):
        return {
            "corpus_key": "epl_2015_16",
            "model_id": "epl_2015_16_gbdt",
            "label": "Premier League 2015/16 · Gradient Boosting Monotone (380 matchs)",
            "data_root": SEASON_CORPUS,
            "model_path": ROOT / "models" / "epl_2015_16_xg_gbdt.joblib",
            "baseline_model_path": None,
            "metrics_path": SEASON_REPORTS / "xg_evaluation.json",
            "gbdt_benchmark_path": SEASON_REPORTS / "xg_gbdt_benchmark.json",
            "xt_path": SEASON_REPORTS / "xt_model.json",
            "uses_360": False,
            "is_nonlinear": True,
        }
    if key in ("epl_2015_16", "epl", "season"):
        return {
            "corpus_key": "epl_2015_16",
            "label": "Premier League 2015/16 · 380 matchs",
            "data_root": SEASON_CORPUS,
            "model_path": ROOT / "models" / "epl_2015_16_xg_sigmoid.joblib",
            "baseline_model_path": None,
            "metrics_path": SEASON_REPORTS / "xg_evaluation.json",
            "xt_path": SEASON_REPORTS / "xt_model.json",
            "uses_360": False,
            "is_nonlinear": False,
        }
    raise ValueError(
        f"Corpus ou modèle inconnu '{corpus_key}'. Valeurs acceptées : demo, wc_2022, wc_2022_360, wc_2022_360_gbdt, wc_2022_baseline, epl_2015_16, epl_2015_16_gbdt."
    )


@lru_cache(maxsize=8)
def _cached_joblib(path_str: str, mtime_ns: int):
    return joblib.load(path_str)


@lru_cache(maxsize=4)
def _cached_champion_model(path_str: str, mtime_ns: int, size: int, expected_sha: str):
    """Reuse a verified estimator while the public artifact version is unchanged."""
    from src.champion_artifact import load_champion

    return load_champion(Path(path_str).parent)


@lru_cache(maxsize=8)
def _cached_json(path_str: str, mtime_ns: int) -> dict[str, Any]:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def load_xg_model_and_background(model_key: str) -> tuple[Any, pd.DataFrame, list[str], dict[str, Any]]:
    """Load the verified xG model, its training SHAP background, and feature list."""
    cfg = corpus_paths(model_key)
    model_path: Path = cfg["model_path"]
    if not model_path.is_file():
        raise FileNotFoundError(f"Modèle xG introuvable : {model_path.name}")
    if cfg.get("model_id") == "mlflow_champion":
        model_stat = model_path.stat()
        model = _cached_champion_model(
            str(model_path),
            model_stat.st_mtime_ns,
            model_stat.st_size,
            os.environ.get("FOOTBALL_AI_CHAMPION_SHA256", "").lower(),
        )
    else:
        model = _cached_joblib(str(model_path), model_path.stat().st_mtime_ns)
    metrics_path: Path = cfg["metrics_path"]
    evaluation = _cached_json(str(metrics_path), metrics_path.stat().st_mtime_ns) if metrics_path.is_file() else {}

    uses_360 = bool(cfg["uses_360"])
    feature_cols = list(FEATURE_COLUMNS_360 if uses_360 else FEATURE_COLUMNS)

    if cfg["corpus_key"] in ("wc_2022", "wc_2022_baseline"):
        bg_path = WC2022_REPORTS / "shots_features_360.csv"
        expected_sha = evaluation.get("output_files_sha256", {}).get("shots_features_360.csv")
        if expected_sha:
            verify_training_background_file(bg_path, expected_sha)
        bg = _load_csv_partition(str(bg_path), bg_path.stat().st_mtime_ns, tuple(feature_cols))
    elif cfg["corpus_key"] == "epl_2015_16":
        bg_path = SEASON_REPORTS / "shots_features.csv"
        expected_sha = evaluation.get("output_files_sha256", {}).get("shots_features.csv")
        if expected_sha:
            verify_training_background_file(bg_path, expected_sha)
        bg = _load_csv_partition(str(bg_path), bg_path.stat().st_mtime_ns, tuple(feature_cols))
    else:
        bg = _load_demo_background(str(cfg["data_root"]), tuple(feature_cols))

    return model, bg, feature_cols, cfg


@lru_cache(maxsize=6)
def _load_csv_partition(path_str: str, mtime_ns: int, columns: tuple[str, ...]) -> pd.DataFrame:
    df = pd.read_csv(path_str)
    if "partition" in df.columns:
        df = df.loc[df["partition"].eq("train")]
    return df.loc[:, list(columns)].reset_index(drop=True)


@lru_cache(maxsize=2)
def _load_demo_background(data_root_str: str, columns: tuple[str, ...]) -> pd.DataFrame:
    cat = load_match_catalog(Path(data_root_str))
    frames = []
    for mid in cat["match_id"]:
        ev = load_events(int(mid), Path(data_root_str))
        sh = extract_shots_features(ev)
        if not sh.empty:
            frames.append(sh)
    if not frames:
        return pd.DataFrame(columns=list(columns))
    return pd.concat(frames, ignore_index=True).loc[:, list(columns)].reset_index(drop=True)


def validate_360_consistency(
    defenders_in_cone: int | None,
    nearest_defender_dist: float | None,
    opponents_within_3m: int | None,
) -> None:
    """Validate domain consistency of 360 defensive pressure parameters."""
    if nearest_defender_dist is not None and opponents_within_3m is not None:
        if nearest_defender_dist <= 3.0 and opponents_within_3m == 0:
            raise ValueError(
                f"Incohérence tactique 360 : le défenseur le plus proche est à {nearest_defender_dist:.2f} u (≤ 3.0 u), "
                "donc 'opponents_within_3m' doit être ≥ 1."
            )
        if nearest_defender_dist > 3.0 and opponents_within_3m > 0:
            raise ValueError(
                f"Incohérence tactique 360 : 'opponents_within_3m' vaut {opponents_within_3m}, "
                f"mais le défenseur le plus proche est à {nearest_defender_dist:.2f} u (> 3.0 u)."
            )
    if defenders_in_cone is not None and defenders_in_cone > 0 and nearest_defender_dist is not None:
        if math.isclose(nearest_defender_dist, 0.0, abs_tol=1e-9) and (
            opponents_within_3m is not None and opponents_within_3m == 0
        ):
            raise ValueError("Incohérence tactique 360 : un défenseur à distance 0 doit être compté à ≤ 3 unités.")


def simulate_shot_xg(
    x: float,
    y: float,
    is_header: bool = False,
    is_penalty: bool = False,
    model_key: str = "wc_2022_360",
    defenders_in_cone: int | None = 1,
    nearest_defender_dist: float | None = 2.4,
    opponents_within_3m: int | None = 1,
    gk_in_cone: bool | None = True,
    gk_dist_to_goal: float | None = 2.2,
) -> dict[str, Any]:
    """Simulate a shot at (x, y) and return xG probability, geometry, and exact SHAP."""
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Les coordonnées (x, y) doivent être des nombres finis.")
    if not (0.0 <= x <= PITCH_LENGTH and 0.0 <= y <= PITCH_WIDTH):
        raise ValueError(f"Coordonnées hors terrain StatsBomb : ({x}, {y}). Attendu : x ∈ [0, 120], y ∈ [0, 80].")
    if is_header and is_penalty:
        raise ValueError("Incohérence tactique : un penalty réglementaire ne peut pas être tiré de la tête.")
    if is_penalty and not (106.0 <= float(x) <= 110.0 and 38.0 <= float(y) <= 42.0):
        raise ValueError(
            f"Incohérence tactique : un penalty réglementaire se tire depuis le point de penalty (108, 40), reçu ({x}, {y})."
        )

    model, background, feature_cols, cfg = load_xg_model_and_background(model_key)
    uses_360 = bool(cfg["uses_360"])

    if uses_360:
        if is_penalty and (
            (defenders_in_cone is not None and defenders_in_cone > 0)
            or (opponents_within_3m is not None and opponents_within_3m > 0)
        ):
            raise ValueError(
                "Incohérence tactique 360 : lors d'un penalty réglementaire, aucun défenseur de champ ne peut être dans le cône ni à ≤ 3 unités."
            )
        validate_360_consistency(defenders_in_cone, nearest_defender_dist, opponents_within_3m)

    s_x = pd.Series([float(x)], dtype=float)
    s_y = pd.Series([float(y)], dtype=float)
    distance = float(calculate_distance_to_goal(s_x, s_y).iloc[0])
    angle_deg = float(calculate_shot_angle(s_x, s_y).iloc[0])

    row_data: dict[str, Any] = {
        "distance_to_goal": distance,
        "shot_angle_deg": angle_deg,
        "is_header": 1.0 if is_header else 0.0,
        "is_penalty": 1.0 if is_penalty else 0.0,
    }
    if uses_360:
        row_data.update(
            {
                "defenders_in_cone": float(defenders_in_cone) if defenders_in_cone is not None else np.nan,
                "nearest_defender_dist": float(nearest_defender_dist) if nearest_defender_dist is not None else np.nan,
                "opponents_within_3m": float(opponents_within_3m) if opponents_within_3m is not None else np.nan,
                "gk_in_cone": (1.0 if gk_in_cone else 0.0) if gk_in_cone is not None else np.nan,
                "gk_dist_to_goal": float(gk_dist_to_goal) if gk_dist_to_goal is not None else np.nan,
            }
        )

    obs_df = pd.DataFrame([row_data])[feature_cols]
    is_nonlinear = bool(cfg.get("is_nonlinear", False))
    if is_nonlinear:
        shap_exp = explain_nonlinear_xg_shapley(
            model,
            background,
            obs_df,
            feature_names=feature_cols,
            max_background=32 if cfg.get("model_id") == "mlflow_champion" else 64,
        )
        xg_prob = float(shap_exp.predicted_probability)
        baseline_prob = float(shap_exp.baseline_probability)
    else:
        shap_exp = explain_linear_xg(model, background, obs_df, feature_names=feature_cols)
        xg_prob = float(shap_exp.predicted_probability)
        baseline_prob = float(1.0 / (1.0 + math.exp(-shap_exp.baseline_log_odds)))

    xg_without_360: float | None = None
    base_path = cfg.get("baseline_model_path")
    if uses_360 and base_path is not None and Path(base_path).is_file():
        base_model = _cached_joblib(str(base_path), Path(base_path).stat().st_mtime_ns)
        xg_without_360 = float(base_model.predict_proba(obs_df[FEATURE_COLUMNS])[:, 1][0])

    contributions = np.asarray(shap_exp.contributions, dtype=float)
    raw_values = obs_df.iloc[0]
    factors = []
    for feat, val, contrib in zip(feature_cols, raw_values, contributions):
        factors.append(
            {
                "feature": feat,
                "label": SHAP_FEATURE_LABELS_FR.get(feat, feat),
                "formatted_value": format_xg_feature_value(feat, val),
                "raw_value": None if pd.isna(val) else float(val),
                "shap_log_odds": round(float(contrib), 5),
                "odds_multiplier": round(float(math.exp(max(-20.0, min(20.0, float(contrib))))), 4),
            }
        )
    factors.sort(key=lambda item: abs(item["shap_log_odds"]), reverse=True)

    summary = summarize_xg_contributions(
        feature_cols,
        raw_values.to_numpy(),
        contributions,
        feature_labels=SHAP_FEATURE_LABELS_FR,
        top_n=3,
    )

    methodological_notes: list[str] = []
    if is_nonlinear:
        methodological_notes.append(
            "Modèle non-linéaire actif (HistGradientBoosting sous contraintes monotones + Shapley exact sur 2^M coalitions) : "
            "les interactions non-linéaires (distance × angle × gardien) sont capturées et les contraintes physiques garantissent "
            "qu'aucun défenseur ou gardien supplémentaire dans le cône ne peut augmenter le xG."
        )
    else:
        if uses_360 and gk_in_cone is False:
            methodological_notes.append(
                "Note d'interprétation (corrélation vs causalité) : sur les 871 tirs d'entraînement du Mondial 2022, "
                "gk_in_cone = 0 correspond majoritairement à des frappes excentrées ou hors champ caméra plutôt qu'à un but grand ouvert, "
                "d'où un coefficient observationnel positif (+0,24). Basculez sur « Gradient Boosting Monotone + 360 » pour imposer la contrainte physique monotone."
            )
        if is_penalty and cfg["corpus_key"] in ("wc_2022", "wc_2022_baseline"):
            methodological_notes.append(
                "Note de calibration (échantillon tournoi) : sur le Mondial 2022 (40 matchs train, 11 matchs de calibration sigmoid), "
                "la régularisation L2 et la calibration de Platt compriment les log-odds extrêmes d'un penalty (~45 %). "
                "Basculez sur « Gradient Boosting Monotone » ou « Premier League 2015/16 » (74,2 % – 87,2 %) pour comparer."
            )

    resolved_model_key = cfg.get("model_id") or (cfg["corpus_key"] if not uses_360 else "wc_2022_360")
    return {
        "model_key": resolved_model_key,
        "model_label": cfg["label"],
        "uses_360": uses_360,
        "x": round(float(x), 2),
        "y": round(float(y), 2),
        "is_header": bool(is_header),
        "is_penalty": bool(is_penalty),
        "distance_to_goal": round(distance, 3),
        "shot_angle_deg": round(angle_deg, 3),
        "xg_probability": round(xg_prob, 5),
        "baseline_probability": round(baseline_prob, 5),
        "xg_without_360": round(xg_without_360, 5) if xg_without_360 is not None else None,
        "delta_360": round(xg_prob - xg_without_360, 5) if xg_without_360 is not None else None,
        "shap_factors": factors,
        "positive_factors": list(summary["increase"]),
        "negative_factors": list(summary["decrease"]),
        "imputed_factors": list(summary["imputed"]),
        "methodological_notes": methodological_notes,
    }


def simulate_move_xt(
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    action_type: str = "Pass",
    corpus_key: str = "wc_2022",
) -> dict[str, Any]:
    """Simulate a completed Pass or Carry on the 12x8 Expected Threat grid."""
    for name, vx, vy in [("départ", start_x, start_y), ("arrivée", end_x, end_y)]:
        if not (math.isfinite(vx) and math.isfinite(vy)):
            raise ValueError(f"Coordonnées de {name} non finies.")
        if not (0.0 <= vx <= PITCH_LENGTH and 0.0 <= vy <= PITCH_WIDTH):
            raise ValueError(f"Coordonnées de {name} hors terrain : ({vx}, {vy}). Attendu : x ∈ [0, 120], y ∈ [0, 80].")

    if abs(end_x - start_x) < 1e-6 and abs(end_y - start_y) < 1e-6:
        raise ValueError("Déplacement nul : les coordonnées de départ et d'arrivée doivent être distinctes.")

    norm_action = action_type.strip().capitalize()
    if norm_action not in ("Pass", "Carry"):
        raise ValueError(f"Type d'action invalide '{action_type}'. Valeurs acceptées : Pass, Carry.")

    cfg = corpus_paths(corpus_key)
    xt_path: Path = cfg["xt_path"]
    if not xt_path.is_file():
        raise FileNotFoundError(f"Modèle xT introuvable : {xt_path.name}")
    xt_model = _cached_json(str(xt_path), xt_path.stat().st_mtime_ns)

    nx, ny = int(xt_model["nx"]), int(xt_model["ny"])
    values = np.asarray(xt_model["values"], dtype=float)
    start_cell = int(grid_cells([start_x], [start_y], nx=nx, ny=ny)[0])
    end_cell = int(grid_cells([end_x], [end_y], nx=nx, ny=ny)[0])

    flat_values = values.ravel()
    xt_start = float(flat_values[start_cell])
    xt_end = float(flat_values[end_cell])
    xt_added = xt_end - xt_start

    move_dist = math.hypot(end_x - start_x, end_y - start_y)
    start_goal_dist = math.hypot(GOAL_X - start_x, GOAL_Y_CENTER - start_y)
    end_goal_dist = math.hypot(GOAL_X - end_x, GOAL_Y_CENTER - end_y)
    goal_progression = start_goal_dist - end_goal_dist

    if xt_added >= 0.015:
        interpretation = (
            "Progression offensive forte : l'action amène le ballon dans une zone nettement plus dangereuse."
        )
    elif xt_added > 0.001:
        interpretation = "Progression positive modérée : gain léger de menace territoriale."
    elif xt_added >= -0.001:
        interpretation = "Conservation latérale / neutre : la menace de la zone reste quasi identique."
    else:
        interpretation = "Recul territorial : la zone d'arrivée a une valeur xT inférieure à la zone de départ."

    return {
        "corpus_key": cfg["corpus_key"],
        "corpus_label": cfg["label"],
        "action_type": norm_action,
        "grid_shape": f"{nx}x{ny}",
        "start_x": round(float(start_x), 2),
        "start_y": round(float(start_y), 2),
        "end_x": round(float(end_x), 2),
        "end_y": round(float(end_y), 2),
        "start_zone": {"col": start_cell % nx, "row": start_cell // nx, "cell_id": start_cell},
        "end_zone": {"col": end_cell % nx, "row": end_cell // nx, "cell_id": end_cell},
        "move_distance": round(move_dist, 2),
        "goal_progression": round(goal_progression, 2),
        "xt_start": round(xt_start, 5),
        "xt_end": round(xt_end, 5),
        "xt_added": round(xt_added, 5),
        "interpretation": interpretation,
    }


def list_models_metadata() -> list[dict[str, Any]]:
    """Summarize all available AI models and their verified evaluation metrics."""
    items: list[dict[str, Any]] = []
    for key in ("wc_2022", "epl_2015_16", "demo"):
        cfg = corpus_paths(key)
        if key == "demo" and not cfg["data_root"].is_dir():
            continue
        m_path: Path = cfg["model_path"]
        rep_path: Path = cfg["metrics_path"]
        if not m_path.is_file():
            continue
        rep = _cached_json(str(rep_path), rep_path.stat().st_mtime_ns) if rep_path.is_file() else {}
        primary = rep.get("primary_variant") or rep.get("deployment_variant") or "logistic"
        m_scores = rep.get("metrics", {}).get(primary, {})
        items.append(
            {
                "model_id": "wc_2022_360" if key == "wc_2022" else key,
                "task": "Expected Goals (xG linéaire) + Explications SHAP",
                "corpus": cfg["label"],
                "uses_360": bool(cfg["uses_360"]),
                "features_count": len(FEATURE_COLUMNS_360 if cfg["uses_360"] else FEATURE_COLUMNS),
                "roc_auc": round(float(m_scores["roc_auc"]), 4) if m_scores.get("roc_auc") is not None else None,
                "brier_score": (
                    round(float(m_scores["brier_score"]), 4) if m_scores.get("brier_score") is not None else None
                ),
                "artifact": m_path.name,
            }
        )

    for gb_key in ("wc_2022_360_gbdt", "epl_2015_16_gbdt"):
        gb_cfg = corpus_paths(gb_key)
        gb_path: Path = gb_cfg["model_path"]
        gb_rep_path: Path = gb_cfg["gbdt_benchmark_path"]
        if gb_path.is_file() and gb_rep_path.is_file():
            gb_rep = _cached_json(str(gb_rep_path), gb_rep_path.stat().st_mtime_ns)
            gb_scores = gb_rep.get("metrics", {}).get("reserved_final_test_gbdt_monotone", {})
            items.append(
                {
                    "model_id": gb_key,
                    "task": "Expected Goals Non-Linéaire (HistGBDT Monotone) + Shapley Exact (2^M)",
                    "corpus": gb_cfg["label"],
                    "uses_360": bool(gb_cfg["uses_360"]),
                    "features_count": len(FEATURE_COLUMNS_360 if gb_cfg["uses_360"] else FEATURE_COLUMNS),
                    "roc_auc": round(float(gb_scores["roc_auc"]), 4) if gb_scores.get("roc_auc") is not None else None,
                    "brier_score": (
                        round(float(gb_scores["brier_score"]), 4) if gb_scores.get("brier_score") is not None else None
                    ),
                    "artifact": gb_path.name,
                }
            )

    xt_wc = WC2022_REPORTS / "xt_model.json"
    if xt_wc.is_file():
        xt_data = _cached_json(str(xt_wc), xt_wc.stat().st_mtime_ns)
        items.append(
            {
                "model_id": "xt_grid_12x8",
                "task": "Expected Threat (xT — chaîne de Markov spatiale 12×8)",
                "corpus": "Mondial 2022 (64 matchs) & Premier League 2015/16 (380 matchs)",
                "uses_360": False,
                "features_count": int(xt_data["nx"] * xt_data["ny"]),
                "roc_auc": None,
                "brier_score": None,
                "artifact": "xt_model.json",
            }
        )

    try:
        from src.champion_artifact import load_champion, verify_champion

        champion_path, champion_meta = verify_champion()
        load_champion()
    except (ImportError, RuntimeError):
        pass
    else:
        champion_report = json.loads((champion_path.parent / "validation_report.json").read_text(encoding="utf-8"))
        champion_scores = champion_report["test_metrics_chosen_only"]
        items.append(
            {
                "model_id": "mlflow_champion",
                "task": "Expected Goals (xG GBDT monotone) + Shapley exact",
                "corpus": "Mondial 2022 · champion MLflow local validé",
                "uses_360": True,
                "features_count": 9,
                "roc_auc": round(champion_scores["roc_auc"], 4),
                "brier_score": round(champion_scores["brier_score"], 4),
                "artifact": champion_path.name,
            }
        )
    scout_bundle = get_cached_scouting_bundle()
    if scout_bundle is not None:
        profiles, scout_meta = scout_bundle
        items.append(
            {
                "model_id": "scouting_kmeans_cosine",
                "task": f"Scouting KMeans (k={scout_meta['selected_k']}) & Similarité Cosinus",
                "corpus": f"Wyscout 2017/18 ({len(profiles)} profils éligibles, 5 championnats)",
                "uses_360": False,
                "features_count": len(STYLE_FEATURES),
                "roc_auc": None,
                "brier_score": None,
                "artifact": "scouting_style.joblib",
            }
        )
    return items


@lru_cache(maxsize=1)
def get_cached_scouting_bundle():
    return load_scouting_bundle(ROOT)


def search_scouting_players(query: str, competition: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
    """Accent-insensitive search across eligible Wyscout 2017/18 player profiles."""
    bundle = get_cached_scouting_bundle()
    if bundle is None:
        return []
    profiles, _ = bundle
    norm_q = normalize_text(query)
    if not norm_q:
        return []

    hits = []
    for row in profiles.itertuples(index=False):
        comp = str(row.competition)
        if competition and normalize_text(comp) != normalize_text(competition):
            continue
        short_name = decode_wyscout_text(row.short_name)
        teams = decode_wyscout_text(row.observed_teams)
        searchable = normalize_text(f"{short_name} {teams} {comp}")
        if norm_q in searchable:
            priority = 0 if normalize_text(short_name).startswith(norm_q) else 1
            hits.append(
                (
                    priority,
                    short_name.casefold(),
                    {
                        "profile_id": str(row.profile_id),
                        "player_id": int(row.player_id),
                        "short_name": short_name,
                        "competition": comp,
                        "observed_teams": teams,
                        "observed_matches": int(row.observed_matches),
                        "events": int(row.events),
                        "cluster": int(row.cluster),
                    },
                )
            )
    hits.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in hits[:limit]]


def get_similar_scouting_profiles(
    profile_id: str,
    top_k: int = 5,
    same_cluster: bool = False,
) -> dict[str, Any]:
    """Compute top-K cosine-similar Wyscout profiles plus KMeans cluster SHAP traits."""
    bundle = get_cached_scouting_bundle()
    if bundle is None:
        raise RuntimeError("Les profils Scouting Wyscout ne sont pas disponibles.")
    profiles, metadata = bundle
    target_rows = profiles.loc[profiles["profile_id"].eq(profile_id)]
    if target_rows.empty:
        raise KeyError(f"Profil joueur '{profile_id}' introuvable dans la base Wyscout éligible.")

    target = target_rows.iloc[0]
    sim_df = similar_players(profiles, metadata, profile_id, top_n=top_k, same_cluster=same_cluster)

    scouting_model_path = ROOT / "models" / "scouting_style.joblib"
    top_cluster_traits: list[str] = []
    if scouting_model_path.is_file():
        scouting_model = _cached_joblib(str(scouting_model_path), scouting_model_path.stat().st_mtime_ns)
        c_shap = explain_scouting_cluster(
            scouting_model,
            profiles[STYLE_FEATURES],
            target_rows[STYLE_FEATURES],
            feature_names=STYLE_FEATURES,
        )
        ranked_idx = np.argsort(np.abs(c_shap.contributions))[::-1][:4]
        for idx in ranked_idx:
            feat = STYLE_FEATURES[int(idx)]
            val = float(c_shap.contributions[int(idx)])
            top_cluster_traits.append(f"{STYLE_FEATURE_LABELS_FR.get(feat, feat)} ({val:+.3f})")
    else:
        scouting_model = None

    recommendations = []
    for row in sim_df.itertuples(index=False):
        shared_traits: list[str] = []
        if scouting_model is not None:
            cand_df = profiles.loc[profiles["profile_id"].eq(row.profile_id), STYLE_FEATURES]
            cos_df = explain_cosine_pair(scouting_model, target_rows[STYLE_FEATURES], cand_df, STYLE_FEATURES)
            top_cos = cos_df.head(3)
            shared_traits = [
                f"{STYLE_FEATURE_LABELS_FR.get(r.feature, r.feature)} ({r.cosine_contribution:+.3f})"
                for r in top_cos.itertuples(index=False)
            ]
        recommendations.append(
            {
                "profile_id": str(row.profile_id),
                "short_name": decode_wyscout_text(row.short_name),
                "competition": str(row.competition),
                "observed_teams": decode_wyscout_text(row.observed_teams),
                "cluster": int(row.cluster),
                "observed_matches": int(row.observed_matches),
                "cosine_similarity": round(float(row.cosine_similarity), 4),
                "key_shared_traits": shared_traits,
            }
        )

    return {
        "target": {
            "profile_id": str(target["profile_id"]),
            "short_name": decode_wyscout_text(target["short_name"]),
            "competition": str(target["competition"]),
            "observed_teams": decode_wyscout_text(target["observed_teams"]),
            "cluster": int(target["cluster"]),
            "observed_matches": int(target["observed_matches"]),
            "events": int(target["events"]),
            "top_cluster_shap_traits": top_cluster_traits,
        },
        "same_cluster_only": bool(same_cluster),
        "similar_players": recommendations,
    }


def get_match_analysis_summary(match_id: int, corpus_key: str | None = None) -> dict[str, Any]:
    """Load a match across the selected or auto-detected corpus and summarize xG and xT."""
    search_keys = [corpus_key] if corpus_key else ["wc_2022", "demo", "epl_2015_16"]
    chosen_cfg = None
    fixture = None
    for key in search_keys:
        if key is None:
            continue
        cfg = corpus_paths(key)
        data_root: Path = cfg["data_root"]
        if not data_root.exists():
            continue
        try:
            cat = load_match_catalog(data_root)
        except (OSError, ValueError, FileNotFoundError):
            continue
        rows = cat.loc[cat["match_id"].eq(int(match_id))]
        if not rows.empty:
            chosen_cfg = cfg
            fixture = rows.iloc[0]
            break

    if chosen_cfg is None or fixture is None:
        raise KeyError(f"Match introuvable pour match_id={match_id}.")

    data_root = chosen_cfg["data_root"]
    events_df = load_events(int(match_id), data_root)
    shots_df = extract_shots_features(events_df)
    uses_360 = bool(chosen_cfg["uses_360"])
    if uses_360 and not shots_df.empty:
        shots_df = extract_360_shot_context(shots_df, data_root)

    model_path: Path = chosen_cfg["model_path"]
    feat_cols = list(FEATURE_COLUMNS_360 if uses_360 else FEATURE_COLUMNS)
    if not shots_df.empty and model_path.is_file():
        model = _cached_joblib(str(model_path), model_path.stat().st_mtime_ns)
        shots_df["custom_xg"] = np.nan
        valid = np.isfinite(shots_df[FEATURE_COLUMNS].to_numpy(dtype=float)).all(axis=1)
        valid &= shots_df["x"].between(0, 120) & shots_df["y"].between(0, 80)
        if valid.any():
            shots_df.loc[valid, "custom_xg"] = model.predict_proba(shots_df.loc[valid, feat_cols])[:, 1]
    elif not shots_df.empty:
        shots_df["custom_xg"] = shots_df.get("shot.statsbomb_xg", np.nan)

    home_team = str(fixture["home_team"])
    away_team = str(fixture["away_team"])
    home_xg = float(shots_df.loc[shots_df["team.name"].eq(home_team), "custom_xg"].sum()) if not shots_df.empty else 0.0
    away_xg = float(shots_df.loc[shots_df["team.name"].eq(away_team), "custom_xg"].sum()) if not shots_df.empty else 0.0

    top_shots = []
    if not shots_df.empty and "custom_xg" in shots_df.columns:
        ordered_shots = shots_df.dropna(subset=["custom_xg"]).sort_values("custom_xg", ascending=False).head(5)
        for _, s in ordered_shots.iterrows():
            top_shots.append(
                {
                    "minute": int(s.get("minute", 0)),
                    "player": str(s.get("player.name", "")),
                    "team": str(s.get("team.name", "")),
                    "x": round(float(s["x"]), 1),
                    "y": round(float(s["y"]), 1),
                    "is_goal": bool(int(s["is_goal"]) == 1),
                    "xg": round(float(s["custom_xg"]), 4),
                }
            )

    top_xt_players = []
    xt_path: Path = chosen_cfg["xt_path"]
    if xt_path.is_file():
        xt_model = _cached_json(str(xt_path), xt_path.stat().st_mtime_ns)
        moves = score_xt_moves(prepare_xt_actions(events_df, int(xt_model["nx"]), int(xt_model["ny"])), xt_model)
        if not moves.empty:
            agg = (
                moves.groupby(["player.name", "team.name"])
                .agg(successful_actions=("xt_added", "size"), xt_net=("xt_added", "sum"))
                .reset_index()
                .sort_values("xt_net", ascending=False)
                .head(5)
            )
            for _, r in agg.iterrows():
                top_xt_players.append(
                    {
                        "player": str(r["player.name"]),
                        "team": str(r["team.name"]),
                        "successful_actions": int(r["successful_actions"]),
                        "xt_net": round(float(r["xt_net"]), 4),
                    }
                )

    return {
        "match_id": int(match_id),
        "corpus_key": chosen_cfg["corpus_key"],
        "label": str(fixture["label"]),
        "match_date": str(fixture.get("match_date", "")),
        "competition": str(fixture.get("competition", "")),
        "season": str(fixture.get("season", "")),
        "home_team": home_team,
        "away_team": away_team,
        "home_score": int(fixture["home_score"]),
        "away_score": int(fixture["away_score"]),
        "uses_360": uses_360,
        "total_shots": int(len(shots_df)),
        "home_xg": round(home_xg, 3),
        "away_xg": round(away_xg, 3),
        "total_xg": round(home_xg + away_xg, 3),
        "top_shots": top_shots,
        "top_xt_players": top_xt_players,
    }
