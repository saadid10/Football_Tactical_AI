"""REST API FastAPI — Football Tactical AI (Développement d'Applications Intelligentes).

Expose les modèles d'Intelligence Artificielle du projet (xG, SHAP, xT, Scouting KMeans/Cosinus)
à travers une architecture Client-Serveur RESTful documentée (Swagger UI `/docs` & Postman).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import uuid

from fastapi import APIRouter, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
import joblib
import numpy as np
import pandas as pd

from api.schemas import (
    HealthResponse,
    MatchDetailResponse,
    MatchListResponse,
    MatchSummaryItem,
    ModelMetadataItem,
    MoveXtRequest,
    MoveXtResponse,
    PlayerSearchResponse,
    PlayerSimilarityResponse,
    ShotPredictionRequest,
    ShotPredictionResponse,
    WatchlistCreateRequest,
    WatchlistDeleteResponse,
    WatchlistItem,
)
from src.data_loader import load_events, load_match_catalog
from src.features import extract_shots_features
from src.features_360 import FEATURE_COLUMNS_360, extract_360_shot_context
from src.models_xg import FEATURE_COLUMNS
from src.models_xt import prepare_xt_actions, score_xt_moves
from src.pdf_export import build_match_pdf_bytes
from src.tactical_simulation import (
    ROOT,
    corpus_paths,
    get_match_analysis_summary,
    get_similar_scouting_profiles,
    list_models_metadata,
    normalize_text,
    search_scouting_players,
    simulate_move_xt,
    simulate_shot_xg,
)

app = FastAPI(
    title="Football Tactical AI — API REST Intelligente",
    description=(
        "Service web RESTful exposant les modèles prédictifs et explicables du projet **Football Tactical AI** :\n\n"
        "* **⚙️ Système & Modèles** (`GET /health`, `GET /models`) — État du serveur et métriques des modèles IA.\n"
        "* **🏟️ Matchs StatsBomb** (`GET /matches`, `GET /matches/{match_id}`) — Exploration des corpus et résumés xG/xT.\n"
        "* **🔎 Scouting Wyscout** (`GET /players/search`, `GET /players/{profile_id}/similar`, `GET /scouting/similar`) — Recherche sans accents et recommandation KMeans/Cosinus + SHAP.\n"
        "* **🧠 Prédictions Tactiques IA** (`POST /predict/xg`, `POST /predict/xt`) — Inférence temps réel Expected Goals (+ StatsBomb 360 + SHAP) et Expected Threat.\n"
        "* **📋 Watchlist Tactique CRUD** (`GET /watchlist`, `POST /watchlist`, `DELETE /watchlist/{item_id}`) — Gestion des observations d'analyste.\n"
        "* **📄 Exports PDF** (`GET /reports/match/{match_id}/pdf`) — Génération vectorielle 1 page de fiche tactique de match."
    ),
    version="2.6.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _watchlist_file() -> Path:
    custom = os.environ.get("FOOTBALL_AI_WATCHLIST_PATH")
    if custom:
        return Path(custom)
    return ROOT / "reports" / "api_watchlist.json"


def _read_watchlist() -> list[dict]:
    path = _watchlist_file()
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _write_watchlist(items: list[dict]) -> None:
    path = _watchlist_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


# ==============================================================================
# 1. ACCUEIL & SYSTÈME
# ==============================================================================
system_router = APIRouter(tags=["1 · Système & Modèles IA"])


@app.get("/", response_class=HTMLResponse, tags=["Accueil"])
def read_root() -> str:
    """Page d'accueil HTML Dark Stadium Pro de l'API Football Tactical AI."""
    return """
    <!DOCTYPE html>
    <html lang="fr">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Football Tactical AI — REST API</title>
        <style>
            body { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; margin: 0; padding: 40px 24px; background: radial-gradient(circle at 15% 10%, rgba(0,229,155,0.10), transparent 38%), radial-gradient(circle at 85% 12%, rgba(56,189,248,0.10), transparent 40%), #070B14; color: #F1F5F9; }
            .wrap { max-width: 920px; margin: 0 auto; }
            .card { background: rgba(15, 23, 42, 0.92); border: 1px solid rgba(0, 229, 155, 0.24); padding: 26px 30px; border-radius: 16px; box-shadow: 0 14px 36px rgba(0,0,0,0.42); margin-bottom: 20px; }
            .badge { display: inline-block; font-family: Consolas, monospace; font-size: 0.74rem; font-weight: 700; padding: 4px 10px; border-radius: 999px; background: rgba(0,229,155,0.14); border: 1px solid rgba(0,229,155,0.55); color: #00E59B; margin-right: 8px; }
            h1 { color: #F8FAFC; margin: 12px 0 8px 0; font-size: 1.75rem; letter-spacing: -0.02em; }
            h2 { color: #00E59B; border-bottom: 1px solid rgba(255,255,255,0.10); padding-bottom: 10px; font-size: 1.12rem; margin-top: 0; }
            p { color: #CBD5E1; line-height: 1.55; }
            a.btn { display: inline-block; background: linear-gradient(135deg, #00E59B 0%, #0EA5E9 100%); color: #041218; padding: 10px 18px; text-decoration: none; border-radius: 10px; font-weight: 700; margin-right: 10px; }
            a.btn.alt { background: rgba(56,189,248,0.15); color: #38BDF8; border: 1px solid rgba(56,189,248,0.45); }
            code { background: rgba(56, 189, 248, 0.12); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.25); padding: 2px 7px; border-radius: 6px; font-family: Consolas, monospace; font-size: 0.88rem; }
            ul { padding-left: 20px; }
            li { margin-bottom: 10px; color: #CBD5E1; line-height: 1.5; }
        </style>
    </head>
    <body>
        <div class="wrap">
            <div class="card">
                <span class="badge">REST API · v2.6.0</span>
                <span class="badge">FASTAPI &amp; PYDANTIC V2</span>
                <h1>⚽ Football Tactical AI — Service d'Inférence Tactique</h1>
                <p>Architecture Client–Serveur exposant les modèles <strong>xG + StatsBomb 360 + SHAP</strong>, <strong>Expected Threat (xT 12×8)</strong>, <strong>Scouting KMeans / Cosinus</strong> et <strong>Export PDF Vectoriel</strong>.</p>
                <p style="margin-bottom:0;">
                    <a class="btn" href="/docs">Ouvrir Swagger UI (/docs)</a>
                    <a class="btn alt" href="/redoc">Ouvrir ReDoc (/redoc)</a>
                </p>
            </div>
            <div class="card">
                <h2>Catalogue complet des routes REST (6 groupes fonctionnels)</h2>
                <ul>
                    <li><code>GET /health</code> &amp; <code>GET /models</code> — État du service et métriques vérifiées des modèles IA chargés.</li>
                    <li><code>GET /matches?corpus=wc_2022&amp;team=Morocco</code> &amp; <code>GET /matches/{match_id}</code> — Exploration des corpus StatsBomb et bilan tactique xG / xT.</li>
                    <li><code>GET /players/search?q=Mbappe</code>, <code>GET /players/{profile_id}/similar</code> &amp; <code>GET /scouting/similar</code> — Recherche insensible aux accents et recommandation KMeans / Cosinus / SHAP.</li>
                    <li><code>POST /predict/xg</code> — Inférence temps réel d'un tir (probabilité xG, géométrie Al-Kashi, pression 360 et décomposition exacte SHAP).</li>
                    <li><code>POST /predict/xt</code> — Inférence temps réel d'une passe ou conduite sur la grille Expected Threat 12×8.</li>
                    <li><code>GET /watchlist</code>, <code>POST /watchlist</code> &amp; <code>DELETE /watchlist/{item_id}</code> — Persistance CRUD des observations tactiques.</li>
                    <li><code>GET /reports/match/{match_id}/pdf</code> — Génération vectorielle d'une fiche tactique PDF A4 (1 page).</li>
                </ul>
            </div>
        </div>
    </body>
    </html>
    """


@system_router.get("/health", response_model=HealthResponse, summary="Vérifier l'état de santé de l'API")
def get_health() -> HealthResponse:
    models = list_models_metadata()
    return HealthResponse(
        status="ok",
        service="Football Tactical AI REST API",
        version="1.0.0",
        models_loaded=len(models),
    )


@system_router.get("/models", response_model=list[ModelMetadataItem], summary="Lister les modèles IA et leurs performances")
def get_models() -> list[ModelMetadataItem]:
    return [ModelMetadataItem(**item) for item in list_models_metadata()]


# ==============================================================================
# 2. MATCHS & CORPUS STATSBOMB
# ==============================================================================
matches_router = APIRouter(prefix="/matches", tags=["2 · Matchs & Corpus StatsBomb"])


@matches_router.get("", response_model=MatchListResponse, summary="Lister et filtrer les matchs d'un corpus")
def list_matches(
    corpus: str = Query("wc_2022", description="Corpus cible : demo, wc_2022 ou epl_2015_16."),
    team: str | None = Query(None, description="Filtre optionnel par équipe (insensible aux accents, ex: Morocco)."),
    limit: int = Query(25, ge=1, le=400, description="Nombre maximal de matchs retournés."),
) -> MatchListResponse:
    try:
        cfg = corpus_paths(corpus)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    catalog = load_match_catalog(cfg["data_root"])
    norm_team = normalize_text(team) if team else ""

    items: list[MatchSummaryItem] = []
    for row in catalog.itertuples(index=False):
        if norm_team:
            haystack = normalize_text(f"{row.home_team} {row.away_team} {row.label}")
            if norm_team not in haystack:
                continue
        items.append(
            MatchSummaryItem(
                match_id=int(row.match_id),
                label=str(row.label),
                match_date=str(getattr(row, "match_date", "")),
                competition=str(getattr(row, "competition", "")),
                season=str(getattr(row, "season", "")),
                home_team=str(row.home_team),
                away_team=str(row.away_team),
                home_score=int(row.home_score),
                away_score=int(row.away_score),
            )
        )

    return MatchListResponse(
        corpus=cfg["corpus_key"],
        total_matches=len(items),
        matches=items[:limit],
    )


@matches_router.get("/{match_id}", response_model=MatchDetailResponse, summary="Obtenir le bilan xG & xT complet d'un match")
def get_match_detail(
    match_id: int,
    corpus: str | None = Query(None, description="Corpus optionnel (auto-détection si omis)."),
) -> MatchDetailResponse:
    try:
        summary = get_match_analysis_summary(match_id=match_id, corpus_key=corpus)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Aucun match trouvé avec match_id={match_id}. Vérifiez l'identifiant via GET /matches.",
        ) from exc
    return MatchDetailResponse(**summary)


# ==============================================================================
# 3. SCOUTING & RECOMMANDATION WYSCOUT
# ==============================================================================
players_router = APIRouter(prefix="/players", tags=["3 · Scouting & Profils Wyscout"])


@players_router.get("/search", response_model=PlayerSearchResponse, summary="Rechercher un joueur (avec ou sans accents)")
def search_players(
    q: str = Query(..., min_length=1, description="Nom du joueur ou club (ex: Mbappe, Mbappé, Modric, PSG)."),
    competition: str | None = Query(None, description="Championnat optionnel (England, France, Germany, Italy, Spain)."),
    limit: int = Query(10, ge=1, le=50, description="Nombre maximal de profils retournés."),
) -> PlayerSearchResponse:
    if not q.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Le paramètre de recherche 'q' ne peut pas être vide.",
        )
    results = search_scouting_players(query=q, competition=competition, limit=limit)
    return PlayerSearchResponse(query=q.strip(), count=len(results), results=results)


@players_router.get(
    "/{profile_id}/similar",
    response_model=PlayerSimilarityResponse,
    summary="Recommander les joueurs au style le plus proche (KMeans + Cosinus + SHAP)",
)
def get_similar_players_endpoint(
    profile_id: str,
    top_k: int = Query(5, ge=1, le=20, description="Nombre de profils similaires à recommander."),
    same_cluster: bool = Query(False, description="Restreindre au même cluster KMeans que le joueur cible."),
) -> PlayerSimilarityResponse:
    try:
        payload = get_similar_scouting_profiles(profile_id=profile_id, top_k=top_k, same_cluster=same_cluster)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Profil '{profile_id}' introuvable. Utilisez GET /players/search?q=... pour obtenir un profile_id valide (ex: France:353833).",
        ) from exc
    return PlayerSimilarityResponse(**payload)


# ==============================================================================
# 4. PRÉDICTIONS TACTIQUES IA (SIMULATEUR WHAT-IF POST)
# ==============================================================================
predict_router = APIRouter(prefix="/predict", tags=["4 · Prédictions Tactiques IA (What-If)"])


@predict_router.post(
    "/xg",
    response_model=ShotPredictionResponse,
    summary="Simuler un tir (« What-If ») : probabilité xG, pression 360 et explication SHAP",
)
def predict_shot_xg(payload: ShotPredictionRequest) -> ShotPredictionResponse:
    try:
        result = simulate_shot_xg(
            x=payload.x,
            y=payload.y,
            is_header=payload.is_header,
            is_penalty=payload.is_penalty,
            model_key=payload.model_key,
            defenders_in_cone=payload.defenders_in_cone,
            nearest_defender_dist=payload.nearest_defender_dist,
            opponents_within_3m=payload.opponents_within_3m,
            gk_in_cone=payload.gk_in_cone,
            gk_dist_to_goal=payload.gk_dist_to_goal,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return ShotPredictionResponse(**result)


@predict_router.post(
    "/xt",
    response_model=MoveXtResponse,
    summary="Simuler une passe ou conduite (« What-If ») sur la grille Expected Threat (xT)",
)
def predict_move_xt(payload: MoveXtRequest) -> MoveXtResponse:
    try:
        result = simulate_move_xt(
            start_x=payload.start_x,
            start_y=payload.start_y,
            end_x=payload.end_x,
            end_y=payload.end_y,
            action_type=payload.action_type,
            corpus_key=payload.corpus_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return MoveXtResponse(**result)


# ==============================================================================
# 5. WATCHLIST TACTIQUE (CRUD COMPLET : GET / POST / DELETE)
# ==============================================================================
watchlist_router = APIRouter(prefix="/watchlist", tags=["5 · Watchlist Tactique (CRUD)"])


@watchlist_router.get("", response_model=list[WatchlistItem], summary="Consulter la Watchlist tactique enregistrée")
def list_watchlist() -> list[WatchlistItem]:
    return [WatchlistItem(**item) for item in _read_watchlist()]


@watchlist_router.post(
    "",
    response_model=WatchlistItem,
    status_code=status.HTTP_201_CREATED,
    summary="Ajouter un joueur ou un scénario de tir à la Watchlist",
)
def add_watchlist_item(payload: WatchlistCreateRequest) -> WatchlistItem:
    items = _read_watchlist()
    new_item = {
        "id": uuid.uuid4().hex[:8],
        "item_type": payload.item_type,
        "title": payload.title.strip(),
        "reference": payload.reference.strip(),
        "note": payload.note.strip(),
        "metric_value": payload.metric_value,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    items.append(new_item)
    _write_watchlist(items)
    return WatchlistItem(**new_item)


@watchlist_router.delete(
    "/{item_id}",
    response_model=WatchlistDeleteResponse,
    summary="Supprimer une observation de la Watchlist par son identifiant",
)
def delete_watchlist_item(item_id: str) -> WatchlistDeleteResponse:
    items = _read_watchlist()
    kept = [item for item in items if item.get("id") != item_id]
    if len(kept) == len(items):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Élément Watchlist '{item_id}' introuvable.",
        )
    _write_watchlist(kept)
    return WatchlistDeleteResponse(
        deleted_id=item_id,
        message=f"L'observation '{item_id}' a été supprimée avec succès.",
    )


# ==============================================================================
# 6. RAPPORTS PDF & ALIAS SCOUTING
# ==============================================================================
reports_router = APIRouter(prefix="/reports", tags=["6 · Exports PDF"])


@reports_router.get(
    "/match/{match_id}/pdf",
    summary="Générer et télécharger la fiche tactique PDF (1 page) d'un match",
    responses={200: {"content": {"application/pdf": {}}}},
)
def get_match_pdf_report(
    match_id: int,
    corpus: str | None = Query(None, description="Corpus optionnel (demo, wc_2022, epl_2015_16 ; auto-détection si omis)."),
) -> Response:
    candidate_corpora = [corpus] if corpus else ["wc_2022", "epl_2015_16", "demo"]
    chosen_cfg = None
    fixture_row = None
    for c_key in candidate_corpora:
        try:
            cfg = corpus_paths(c_key)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        catalog = load_match_catalog(cfg["data_root"])
        hit = catalog.loc[catalog["match_id"].eq(int(match_id))]
        if not hit.empty:
            chosen_cfg = cfg
            fixture_row = hit.iloc[0]
            break

    if chosen_cfg is None or fixture_row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Aucun match trouvé avec match_id={match_id}.",
        )

    uses_360 = bool(chosen_cfg["uses_360"])
    events_df = load_events(int(match_id), chosen_cfg["data_root"])
    shots_df = extract_shots_features(events_df)
    if uses_360 and not shots_df.empty:
        shots_df = extract_360_shot_context(shots_df, chosen_cfg["data_root"])

    if not shots_df.empty:
        model_path = chosen_cfg["model_path"]
        feat_cols = FEATURE_COLUMNS_360 if uses_360 else FEATURE_COLUMNS
        shots_df["custom_xg"] = np.nan
        valid = np.isfinite(shots_df[FEATURE_COLUMNS].to_numpy(dtype=float)).all(axis=1)
        valid &= shots_df["x"].between(0, 120) & shots_df["y"].between(0, 80)
        if model_path.is_file() and valid.any():
            xg_model = joblib.load(model_path)
            shots_df.loc[valid, "custom_xg"] = xg_model.predict_proba(shots_df.loc[valid, feat_cols])[:, 1]
        elif "shot.statsbomb_xg" in shots_df.columns:
            shots_df["custom_xg"] = shots_df["shot.statsbomb_xg"]

    player_xt_df = None
    xt_path = chosen_cfg["xt_path"]
    if xt_path.is_file():
        try:
            xt_model = json.loads(xt_path.read_text(encoding="utf-8"))
            moves = score_xt_moves(prepare_xt_actions(events_df, xt_model["nx"], xt_model["ny"]), xt_model)
            player_xt_df = (
                moves.groupby(["player.name", "team.name"])
                .agg(actions_reussies=("xt_added", "size"), xT_net=("xt_added", "sum"))
                .reset_index()
                .sort_values("xT_net", ascending=False)
            )
        except (OSError, ValueError, KeyError):
            player_xt_df = None

    kpi_lbl = "ROC-AUC test (360)" if uses_360 else ("ROC-AUC test" if chosen_cfg["corpus_key"] == "epl_2015_16" else "ROC-AUC CV")
    kpi_val = "StatsBomb 360" if uses_360 else "Géométrique"
    metrics_path = chosen_cfg.get("metrics_path")
    if metrics_path is not None and Path(metrics_path).is_file():
        try:
            eval_rep = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
            prim = eval_rep.get("primary_variant", "logistic")
            sc = eval_rep.get("metrics", {}).get(prim, {})
            if sc.get("roc_auc") is not None and sc.get("brier_score") is not None:
                kpi_val = f"{float(sc['roc_auc']):.3f} (Brier {float(sc['brier_score']):.3f})"
        except (OSError, ValueError, KeyError, TypeError):
            pass

    pdf_bytes = build_match_pdf_bytes(
        match_label=str(fixture_row["label"]),
        fixture=fixture_row,
        shots_df=shots_df,
        player_xt_df=player_xt_df,
        corpus_label=str(chosen_cfg["label"]),
        kpi_metric_label=kpi_lbl,
        kpi_metric_value=kpi_val,
        uses_360=uses_360,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="fiche_tactique_match_{int(match_id)}.pdf"'},
    )


scouting_alias_router = APIRouter(prefix="/scouting", tags=["3 · Scouting & Profils Wyscout"])


@scouting_alias_router.get(
    "/similar",
    response_model=PlayerSimilarityResponse,
    summary="Alias de recommandation Scouting par paramètre query `profile_id`",
)
def get_similar_players_query_alias(
    profile_id: str = Query(..., description="Identifiant Wyscout (ex: France:353833)."),
    top_k: int = Query(5, ge=1, le=20, description="Nombre de profils similaires à recommander."),
    same_cluster: bool = Query(False, description="Restreindre au même cluster KMeans que le joueur cible."),
) -> PlayerSimilarityResponse:
    return get_similar_players_endpoint(profile_id=profile_id, top_k=top_k, same_cluster=same_cluster)


app.include_router(system_router)
app.include_router(matches_router)
app.include_router(players_router)
app.include_router(scouting_alias_router)
app.include_router(predict_router)
app.include_router(watchlist_router)
app.include_router(reports_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=True)
