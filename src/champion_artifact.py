"""Verify a local MLflow export before deserializing its joblib bytes."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import joblib

from src.features_360 import FEATURE_COLUMNS_360


class ChampionUnavailable(RuntimeError):
    """The configured champion is absent or fails its integrity contract."""


def champion_package() -> Path:
    raw = os.getenv("FOOTBALL_AI_CHAMPION_PACKAGE", "").strip()
    if not raw:
        raise ChampionUnavailable("Aucun package champion configuré.")
    return Path(raw).resolve()


def verify_champion(package: Path | None = None) -> tuple[Path, dict]:
    package = package or champion_package()
    model_path = package / "model.joblib"
    expected = os.getenv("FOOTBALL_AI_CHAMPION_SHA256", "").lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ChampionUnavailable("Empreinte champion attendue absente ou invalide.")
    try:
        model_bytes = model_path.read_bytes()
        digest = hashlib.sha256(model_bytes).hexdigest()
        recorded = (package / "model.sha256").read_text(encoding="utf-8").strip().split()[0]
        metadata = json.loads((package / "model_metadata.json").read_text(encoding="utf-8"))
        report = json.loads((package / "validation_report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, IndexError, KeyError) as exc:
        raise ChampionUnavailable("Package champion incomplet ou illisible.") from exc
    if not isinstance(metadata, dict) or not isinstance(report, dict):
        raise ChampionUnavailable("Métadonnées du champion invalides.")
    if not (digest == expected == recorded == metadata.get("model_sha256") == report.get("model_sha256")):
        raise ChampionUnavailable("Empreinte SHA-256 du champion non conforme.")
    if (metadata.get("quality_gate"), report.get("gate")) != ("PASS", "PASS"):
        raise ChampionUnavailable("Quality Gate du champion invalide.")
    if metadata.get("features") != list(FEATURE_COLUMNS_360) or metadata.get("feature_count") != 9:
        raise ChampionUnavailable("Contrat S9 du champion incompatible.")
    feature_types = metadata.get("feature_types")
    if not isinstance(feature_types, dict) or list(feature_types) != list(FEATURE_COLUMNS_360):
        raise ChampionUnavailable("Types des features S9 incompatibles.")
    if any(not isinstance(value, str) or not value.startswith("float64") for value in feature_types.values()):
        raise ChampionUnavailable("Types des features S9 incompatibles.")
    if metadata.get("architecture") != "HistGradientBoostingClassifier" or metadata.get("calibration") != "none":
        raise ChampionUnavailable("Architecture du champion incompatible.")
    if "native NaN for GBDT" not in str(metadata.get("preprocessing", "")):
        raise ChampionUnavailable("Preprocessing du champion incompatible.")
    if metadata.get("dataset_sha256") != report.get("dataset_sha256"):
        raise ChampionUnavailable("Dataset du champion incohérent.")
    run_ids = report.get("run_ids")
    if (
        not isinstance(run_ids, dict)
        or metadata.get("candidate") != report.get("winner")
        or metadata.get("run_id") != run_ids.get(report.get("winner"))
    ):
        raise ChampionUnavailable("Run MLflow du champion incohérent.")
    scores = report.get("test_metrics_chosen_only")
    if not isinstance(scores, dict):
        raise ChampionUnavailable("Métriques du champion absentes.")
    try:
        roc, brier, loss = (float(scores[key]) for key in ("roc_auc", "brier_score", "log_loss"))
    except (KeyError, ValueError, TypeError) as exc:
        raise ChampionUnavailable("Métriques du champion invalides.") from exc
    if not all(math.isfinite(x) for x in (roc, brier, loss)) or roc < 0.78 or brier > 0.095 or loss > 0.320:
        raise ChampionUnavailable("Quality Gate du champion non satisfait.")
    return model_path, metadata


def load_champion(package: Path | None = None):
    path, metadata = verify_champion(package)
    try:
        model = joblib.load(path)
    except (OSError, ValueError, EOFError, ImportError, TypeError) as exc:
        raise ChampionUnavailable("Artefact champion illisible.") from exc
    if type(model).__name__ != metadata["architecture"] or getattr(model, "n_features_in_", None) != 9:
        raise ChampionUnavailable("Estimateur du champion incompatible.")
    return model
