"""Pydantic v2 request and response schemas for the Football Tactical AI REST API."""

from __future__ import annotations

import math
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    status: str = Field(..., description="État général du serveur API.")
    service: str = Field(..., description="Nom de l'application intelligente.")
    version: str = Field(..., description="Version de l'API.")
    models_loaded: int = Field(..., ge=0, description="Nombre de briques IA disponibles.")
    database: str = Field("sqlite", description="Moteur de persistance relationnelle actif.")
    auth_scheme: str = Field("JWT Bearer (HS256)", description="Mécanisme d'authentification et RBAC.")


class ModelMetadataItem(BaseModel):
    model_id: str
    task: str
    corpus: str
    uses_360: bool
    features_count: int
    roc_auc: float | None = None
    brier_score: float | None = None
    artifact: str


class MatchSummaryItem(BaseModel):
    match_id: int
    label: str
    match_date: str
    competition: str
    season: str
    home_team: str
    away_team: str
    home_score: int
    away_score: int


class MatchListResponse(BaseModel):
    corpus: str
    total_matches: int
    matches: list[MatchSummaryItem]


class ShotSummaryItem(BaseModel):
    minute: int
    player: str
    team: str
    x: float
    y: float
    is_goal: bool
    xg: float


class XtPlayerSummaryItem(BaseModel):
    player: str
    team: str
    successful_actions: int
    xt_net: float


class MatchDetailResponse(BaseModel):
    match_id: int
    corpus_key: str
    label: str
    match_date: str
    competition: str
    season: str
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    uses_360: bool
    total_shots: int
    home_xg: float
    away_xg: float
    total_xg: float
    top_shots: list[ShotSummaryItem]
    top_xt_players: list[XtPlayerSummaryItem]


class PlayerSearchItem(BaseModel):
    profile_id: str
    player_id: int
    short_name: str
    competition: str
    observed_teams: str
    observed_matches: int
    events: int
    cluster: int


class PlayerSearchResponse(BaseModel):
    query: str
    count: int
    results: list[PlayerSearchItem]


class TargetPlayerProfile(BaseModel):
    profile_id: str
    short_name: str
    competition: str
    observed_teams: str
    cluster: int
    observed_matches: int
    events: int
    top_cluster_shap_traits: list[str]


class SimilarPlayerItem(BaseModel):
    profile_id: str
    short_name: str
    competition: str
    observed_teams: str
    cluster: int
    observed_matches: int
    cosine_similarity: float
    key_shared_traits: list[str]


class PlayerSimilarityResponse(BaseModel):
    target: TargetPlayerProfile
    same_cluster_only: bool
    similar_players: list[SimilarPlayerItem]


class ShotPredictionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "x": 108.0,
                "y": 40.0,
                "is_header": False,
                "is_penalty": False,
                "model_key": "wc_2022_360",
                "defenders_in_cone": 1,
                "nearest_defender_dist": 2.4,
                "opponents_within_3m": 1,
                "gk_in_cone": True,
                "gk_dist_to_goal": 2.2,
            }
        }
    )

    x: float = Field(
        ..., ge=0.0, le=120.0, description="Coordonnée longitudinale StatsBomb (0 à 120, but adverse à x=120)."
    )
    y: float = Field(..., ge=0.0, le=80.0, description="Coordonnée latérale StatsBomb (0 à 80, centre du but à y=40).")
    is_header: bool = Field(False, description="True si le tir est effectué de la tête.")
    is_penalty: bool = Field(False, description="True s'il s'agit d'un penalty.")
    model_key: str = Field(
        "wc_2022_360",
        max_length=80,
        description=(
            "Modèle xG à interroger : wc_2022_360, wc_2022_360_gbdt (Gradient Boosting Monotone + Shapley Exact), "
            "wc_2022_baseline, epl_2015_16, epl_2015_16_gbdt ou demo."
        ),
    )
    defenders_in_cone: int | None = Field(
        None,
        ge=0,
        le=10,
        description="Nombre de défenseurs de champ situés dans le cône de tir (mode 360 ; médiane train si omis).",
    )
    nearest_defender_dist: float | None = Field(
        None,
        ge=0.0,
        le=120.0,
        description="Distance au défenseur de champ le plus proche en unités StatsBomb (mode 360 ; médiane train si omis).",
    )
    opponents_within_3m: int | None = Field(
        None,
        ge=0,
        le=10,
        description="Nombre d'adversaires (hors gardien) à ≤ 3.0 unités du tireur (mode 360 ; médiane train si omis).",
    )
    gk_in_cone: bool | None = Field(
        None,
        description="True si le gardien adverse est positionné dans le cône de tir (mode 360 ; médiane train si omis).",
    )
    gk_dist_to_goal: float | None = Field(
        None,
        ge=0.0,
        le=120.0,
        description="Distance du gardien adverse au centre de sa ligne de but (mode 360 ; médiane train si omis).",
    )


class ShapFactorItem(BaseModel):
    feature: str
    label: str
    formatted_value: str
    raw_value: float | None = None
    shap_log_odds: float
    odds_multiplier: float


class ShotPredictionResponse(BaseModel):
    model_key: str
    model_label: str
    uses_360: bool
    x: float
    y: float
    is_header: bool
    is_penalty: bool
    distance_to_goal: float
    shot_angle_deg: float
    xg_probability: float
    baseline_probability: float
    xg_without_360: float | None = None
    delta_360: float | None = None
    shap_factors: list[ShapFactorItem]
    positive_factors: list[str]
    negative_factors: list[str]
    imputed_factors: list[str]
    methodological_notes: list[str] = Field(default_factory=list)


class MoveXtRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "start_x": 72.0,
                "start_y": 24.0,
                "end_x": 104.0,
                "end_y": 38.0,
                "action_type": "Pass",
                "corpus_key": "wc_2022",
            }
        }
    )

    start_x: float = Field(..., ge=0.0, le=120.0, description="Abscisse de départ (0 à 120).")
    start_y: float = Field(..., ge=0.0, le=80.0, description="Ordonnée de départ (0 à 80).")
    end_x: float = Field(..., ge=0.0, le=120.0, description="Abscisse d'arrivée (0 à 120).")
    end_y: float = Field(..., ge=0.0, le=80.0, description="Ordonnée d'arrivée (0 à 80).")
    action_type: str = Field("Pass", description="Type d'action : Pass ou Carry.")
    corpus_key: str = Field("wc_2022", max_length=80, description="Grille xT du corpus : wc_2022, epl_2015_16 ou demo.")


class GridZoneItem(BaseModel):
    col: int
    row: int
    cell_id: int


class MoveXtResponse(BaseModel):
    corpus_key: str
    corpus_label: str
    action_type: str
    grid_shape: str
    start_x: float
    start_y: float
    end_x: float
    end_y: float
    start_zone: GridZoneItem
    end_zone: GridZoneItem
    move_distance: float
    goal_progression: float
    xt_start: float
    xt_end: float
    xt_added: float
    interpretation: str


class WatchlistCreateRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "item_type": "player",
                "title": "K. Mbappé — Profil explosif Ligue 1",
                "reference": "France:353833",
                "note": "Cible prioritaire aile/axe ; forte part d'accélérations et de tirs dans le dernier tiers.",
                "metric_value": 0.94,
            }
        }
    )

    item_type: Literal["player", "shot_scenario"] = Field(
        ..., description="Catégorie d'élément sauvegardé : 'player' ou 'shot_scenario'."
    )
    title: str = Field(..., min_length=2, max_length=120, description="Titre lisible de l'observation tactique.")
    reference: str = Field(
        ..., min_length=1, max_length=80, description="Identifiant joueur (ex: France:353833) ou coordonnées."
    )
    note: str = Field("", max_length=400, description="Commentaire tactique de l'analyste.")
    metric_value: float | None = Field(
        None,
        ge=-5.0,
        le=100.0,
        description="Valeur clé associée (ex: xG prédit dans [0,1] ou score cosinus dans [-1,1]).",
    )

    @field_validator("title", "reference", "note", mode="before")
    @classmethod
    def _strip_text(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator("metric_value")
    @classmethod
    def _finite_metric(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("metric_value doit être un nombre fini.")
        return value


class WatchlistItem(BaseModel):
    id: str
    item_type: str
    title: str
    reference: str
    note: str
    metric_value: float | None = None
    created_by: str | None = None
    created_at_utc: str


class WatchlistDeleteResponse(BaseModel):
    deleted_id: str
    message: str


class LoginRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "username": "your-username",
                "password": "your-password",
            }
        }
    )

    username: str = Field(
        ..., min_length=2, max_length=60, description="Identifiant utilisateur (ex: admin ou analyst)."
    )
    password: str = Field(..., min_length=4, max_length=128, description="Mot de passe utilisateur.")


class RegisterRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "username": "scout_maroc",
                "full_name": "Analyste Recrutement",
                "password": "choose-a-long-password",
                "role": "analyst",
            }
        }
    )

    username: str = Field(..., min_length=3, max_length=60, description="Nom d'utilisateur unique.")
    full_name: str = Field(..., min_length=2, max_length=120, description="Nom complet.")
    password: str = Field(..., min_length=12, max_length=128, description="Mot de passe (≥ 12 caractères).")
    role: Literal["admin", "analyst"] = Field(
        "analyst", description="L'inscription publique est limitée à analyst ; admin est refusé (403)."
    )

    @field_validator("username", "full_name", mode="before")
    @classmethod
    def _strip_user_fields(cls, value):
        return value.strip() if isinstance(value, str) else value


class UserPublicResponse(BaseModel):
    id: int
    username: str
    full_name: str
    role: str
    created_at_utc: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    username: str
    full_name: str
    role: str


class PredictionLogItem(BaseModel):
    id: int
    endpoint: str
    model_key: str
    username: str
    input_payload: dict
    primary_metric: float
    summary: str
    created_at_utc: str


class PredictionHistoryResponse(BaseModel):
    total_returned: int
    database: str = "sqlite"
    logs: list[PredictionLogItem]


class HistoryClearResponse(BaseModel):
    deleted_count: int
    cleared_by: str
    message: str
