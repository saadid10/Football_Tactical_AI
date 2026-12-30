import inspect
import json
import unicodedata
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")  # Streamlit renders images; no desktop GUI backend is needed.
import matplotlib.pyplot as plt
from mplsoccer import Pitch
import joblib

# Modules internes
from src.data_loader import load_match_catalog, load_events, STATSBOMB
from src.features import extract_shots_features
from src.features_360 import (
    FEATURE_COLUMNS_360,
    extract_360_shot_context,
    load_three_sixty_map,
    point_in_triangle,
)
from src.wyscout_loader import decode_wyscout_text, load_wyscout_players, load_wyscout_teams
from src.tracking_loader import available_metrica_games, load_metrica_frame, load_metrica_frame_with_velocities
from src.models_xg import FEATURE_COLUMNS
from src.explainability import (
    explain_cosine_pair,
    explain_linear_xg,
    explain_scouting_cluster,
    format_xg_feature_value,
    global_linear_shap_importance,
    global_scouting_shap_importance,
    summarize_xg_contributions,
    verify_training_background_file,
)
from src.artifacts import load_verified_cross_competition_report, load_verified_report
from src.models_xt import prepare_xt_actions, score_xt_moves
from src.spatial import bounded_voronoi, compute_contextual_epv, dynamic_pitch_control
from src.scouting import load_scouting_bundle, similar_players
from src.scouting_per90 import (
    plot_player_comparison_radar,
    similar_players_per90,
)
from src.entity_bridge import (
    SKILLCORNER_DATA_ROOT,
    load_skillcorner_120x80_frame,
    resolve_statsbomb_players_to_wyscout,
)
from src.skillcorner_loader import load_skillcorner_catalog
from src.season_corpus import CORPUS as SEASON_CORPUS, REPORTS as SEASON_REPORTS, sha256 as file_sha256
from src.player_labels import player_label
from src.pdf_export import build_match_pdf_bytes, build_player_pdf_bytes
from src.tactical_simulation import (
    SHOT_PRESETS,
    STYLE_FEATURE_LABELS_FR,
    simulate_move_xt,
    simulate_shot_xg,
)
from src.tactical_autopsy import (
    _place_pitch_label,
    extract_goal_autopsies,
    extract_tactical_formations,
    load_raw_match_events,
    plot_formation_pitch,
    plot_goal_autopsy_pitch,
)
from src.video_tracking import (
    analyze_video_ball_xt,
    analyze_video_shot_frame,
    build_animated_radar_html,
    compute_frame_voronoi,
    compute_video_frame_velocities_and_pitch_control,
    ensure_mp4_faststart,
    evaluate_cv_tracking_telemetry,
    load_video_tracking_json,
    plot_video_tracking_frame,
)
from src.video_pipeline import (
    JERSEY_COLOR_HINTS_LAB,
    delete_saved_clip,
    get_pipeline_status,
    list_saved_clips,
    process_broadcast_video,
    save_clip_to_library,
    swap_tracking_teams,
)
from src.ui_theme import (
    DARK_PITCH_BG,
    inject_dark_stadium_css,
    render_hero_banner,
    render_match_center_scoreboard,
    render_sidebar_brand,
    render_video_studio_header,
)
import requests

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "xg_baseline.joblib"
METRICS_PATH = ROOT / "reports" / "xg_evaluation.json"
WC2022_CORPUS = ROOT / "data" / "corpora" / "wc_2022"
WC2022_REPORTS = ROOT / "reports" / "wc_2022"
WC2022_MODEL_PATH = ROOT / "models" / "wc_2022_xg_360_sigmoid.joblib"
WC2022_BASE_MODEL_PATH = ROOT / "models" / "wc_2022_xg_baseline_sigmoid.joblib"
CROSS_COMPETITION_REPORT_PATH = ROOT / "reports" / "cross_competition" / "xg_transfer_evaluation.json"

TRANSFER_TEXT_FR = {
    "Apply each frozen four-feature sigmoid-logistic model to the other competition's pre-reserved final test. Do not refit, recalibrate, tune, or select on target-competition data.": (
        "Chaque modèle logistique + calibration sigmoid à 4 variables est appliqué tel quel au test final réservé de l'autre compétition, "
        "sans réentraînement, recalibrage, réglage ni sélection sur la compétition cible."
    ),
    "Only one season of each of two competitions is tested; this is a transfer diagnostic, not universal external validation.": (
        "Une seule édition ou saison de deux compétitions est testée : il s'agit d'un diagnostic exploratoire de transfert, pas d'une validation externe universelle."
    ),
    "StatsBomb xG is a provider reference on the same test shots, not an independent Understat benchmark; provider training data are unknown.": (
        "Le xG StatsBomb sert uniquement de référence fournisseur sur les mêmes tirs et ne constitue pas un benchmark indépendant Understat (données d'entraînement inconnues)."
    ),
    "The source model is calibrated in its own competition and is intentionally not recalibrated in the target competition.": (
        "Le modèle source est calibré dans sa compétition d'origine et n'est volontairement pas recalibré sur la compétition cible."
    ),
    "Results must not be used to tune or select a model on these target test sets.": (
        "Ces résultats ne doivent pas servir à régler ni à choisir un modèle sur ces jeux de test cibles."
    ),
}


def load_cross_competition_report():
    """Load the transfer report only while all recorded source artifacts still match."""
    return load_verified_cross_competition_report(CROSS_COMPETITION_REPORT_PATH, ROOT)


def translate_transfer_text(text: str) -> str:
    """Translate standard English transfer report protocol/limit notes into French."""
    return TRANSFER_TEXT_FR.get(text, text)


def table_full_width(data: pd.DataFrame, hide_index: bool = True):
    """Render static summary tables reliably across tabs without canvas collapse."""
    if hide_index and "hide_index" in inspect.signature(st.table).parameters:
        return st.table(data, hide_index=True)
    if hide_index and len(data.columns) > 0:
        return st.table(data.set_index(data.columns[0]))
    return st.table(data)


def dataframe_full_width(data, **kwargs):
    """Keep full-width tables working on the pinned app version and older local installs."""
    version_parts = tuple(int(part) for part in st.__version__.split(".")[:2])
    width = kwargs.pop("width", "stretch")
    if version_parts >= (1, 49):
        kwargs["width"] = width
    elif width == "stretch":
        kwargs["use_container_width"] = True
    else:
        kwargs["width"] = width
    return st.dataframe(data, **kwargs)


def normalize_search_text(value):
    """Normalize names so users can search without typing accents exactly."""
    text = unicodedata.normalize("NFKD", "" if value is None else str(value)).casefold()
    return "".join(char for char in text if not unicodedata.combining(char))


st.set_page_config(
    page_title="Football Tactical AI — Tactical Hub", page_icon="⚽", layout="wide", initial_sidebar_state="expanded"
)
inject_dark_stadium_css()
render_sidebar_brand()

corpus_options = []
if (WC2022_REPORTS / "xg_evaluation.json").is_file() and WC2022_MODEL_PATH.is_file():
    corpus_options.append("Mondial 2022 complet (+ StatsBomb 360)")
season_model_path = ROOT / "models/epl_2015_16_xg_sigmoid.joblib"
if (SEASON_REPORTS / "xg_evaluation.json").is_file() and season_model_path.is_file():
    corpus_options.append("Saison complète - Premier League 2015/16")
corpus_options.append("Démonstration - Mondial 2022")
st.sidebar.markdown("### 1 · Choisir le corpus")
selected_corpus = st.sidebar.radio(
    "Corpus de données",
    corpus_options,
    format_func=lambda corpus: {
        "Mondial 2022 complet (+ StatsBomb 360)": "Mondial 2022 · 64 matchs + 360",
        "Saison complète - Premier League 2015/16": "Premier League 2015/16 · 380 matchs",
        "Démonstration - Mondial 2022": "Échantillon LOMO · Mondial 2022 (10 matchs)",
    }.get(corpus, corpus),
    key="active_corpus",
)
is_season = selected_corpus.startswith("Saison complète")
is_wc360 = selected_corpus.startswith("Mondial 2022 complet")
is_chronological = is_season or is_wc360
if is_wc360:
    DATA_ROOT = WC2022_CORPUS
    MODEL_PATH = WC2022_MODEL_PATH
    METRICS_PATH = WC2022_REPORTS / "xg_evaluation.json"
    XT_PATH = WC2022_REPORTS / "xt_model.json"
elif is_season:
    DATA_ROOT = SEASON_CORPUS
    MODEL_PATH = season_model_path
    METRICS_PATH = SEASON_REPORTS / "xg_evaluation.json"
    XT_PATH = SEASON_REPORTS / "xt_model.json"
else:
    DATA_ROOT = STATSBOMB
    XT_PATH = (ROOT / "reports") / "xt_model.json"
st.sidebar.caption(
    "Les profils Wyscout et le tracking Metrica constituent des bases indépendantes du corpus StatsBomb actif."
)
if is_wc360:
    st.sidebar.info(
        "Corpus actif : Mondial 2022 complet — 64 matchs avec contexte spatial StatsBomb 360 sur 64/64 rencontres "
        "(203 882 frames, protocole 40 train / 11 calibration / 13 test réservé)."
    )
elif is_season:
    st.sidebar.info(
        "Corpus actif : saison complète Premier League 2015/16 — 380 matchs (243 train / 61 calibration / 76 test réservé). "
        "Les données locales de cette saison ne contiennent pas StatsBomb 360."
    )
else:
    st.sidebar.info(
        "Échantillon de validation croisée (Leave-One-Match-Out) — 10 matchs du Mondial 2022 sans StatsBomb 360. "
        "Sélectionnez « Mondial 2022 · 64 matchs + 360 » ou « Premier League 2015/16 · 380 matchs » pour les corpus complets."
    )

st.sidebar.markdown("### 2 · Studio Vidéo Tactique")
video_studio_open = st.sidebar.toggle(
    "Ouvrir le Studio Vidéo (Broadcast IA)",
    value=False,
    key="open_video_studio",
)
st.sidebar.caption(
    "Pipeline Computer Vision local (YOLOv8 + ByteTrack + Homographie 29 points) pour projeter tout extrait vidéo `.mp4` "
    "en radar 2D animé, contrôle Voronoï et inférence xG 360 + SHAP."
)

st.sidebar.markdown("### 3 · Architecture des modules")
st.sidebar.markdown(
    "1. **Données** — standardisation 120×80  \n"
    "2. **xG / xT** — Logistique, HistGBDT, 360 & Pont  \n"
    "3. **Tactique** — Pitch Control, EPV & SkillCorner  \n"
    "4. **Joueurs** — Per-90, 7 Rôles, Radar & Cosinus  \n"
    "5. **Rapport** — Benchmark non-linéaire & XAI"
)


# Chargement mis en cache
def get_catalog():
    return load_match_catalog(DATA_ROOT)


@st.cache_data
def get_events(match_id: int, event_stamp, data_root):
    return load_events(match_id, data_root)


@st.cache_resource
def get_xg_model(model_path, model_stamp):
    if Path(model_path).is_file():
        return joblib.load(model_path)
    return None


@st.cache_data(show_spinner="Préparation des tirs d'entraînement pour SHAP…", max_entries=6)
def get_xg_explanation_background(corpus_key, data_root, match_ids, source_stamp, expected_sha256=None):
    """Return only the model-training rows used as the SHAP background."""
    if corpus_key == "wc2022_360":
        path = WC2022_REPORTS / "shots_features_360.csv"
        columns = FEATURE_COLUMNS_360
        verify_training_background_file(path, expected_sha256)
        frame = pd.read_csv(path)
        frame = frame.loc[frame["partition"].eq("train"), columns]
    elif corpus_key == "epl_2015_16":
        path = SEASON_REPORTS / "shots_features.csv"
        verify_training_background_file(path, expected_sha256)
        frame = pd.read_csv(path)
        frame = frame.loc[frame["partition"].eq("train"), FEATURE_COLUMNS]
    else:
        shots = []
        for match_id in match_ids:
            events = load_events(int(match_id), data_root)
            match_shots = extract_shots_features(events)
            if not match_shots.empty:
                shots.append(match_shots)
        if not shots:
            return pd.DataFrame(columns=FEATURE_COLUMNS)
        frame = pd.concat(shots, ignore_index=True)[FEATURE_COLUMNS]
    return frame.reset_index(drop=True)


@st.cache_data
def get_wyscout_data():
    try:
        players = load_wyscout_players()
        teams = load_wyscout_teams()
        return players, teams
    except Exception:
        return None, None


@st.cache_data
def get_scouting_data(stamp):
    return load_scouting_bundle(ROOT)


@st.cache_data
def get_per90_scouting_bundle(csv_stamp, json_stamp):
    csv_path = ROOT / "reports/scouting_per90_roles.csv"
    json_path = ROOT / "reports/scouting_per90_roles.json"
    if not (csv_path.is_file() and json_path.is_file()):
        return None, None
    return pd.read_csv(csv_path), json.loads(json_path.read_text(encoding="utf-8"))


@st.cache_data
def get_skillcorner_catalog_safe(root_str: str):
    root_p = Path(root_str)
    if not (root_p / "matches.json").is_file():
        return pd.DataFrame()
    try:
        return load_skillcorner_catalog(root_p)
    except Exception:
        return pd.DataFrame()


@st.cache_resource
def get_scouting_model(model_path, model_stamp):
    if Path(model_path).is_file():
        return joblib.load(model_path)
    return None


@st.cache_data
def verified_report(report_path, events_directory, match_ids, model_path, stamps, three_sixty_directory=None):
    return load_verified_report(
        report_path, events_directory, match_ids, model_path, three_sixty_directory=three_sixty_directory
    )


def artifact_stamps(report_path, model_path=None, include_360=False):
    paths = [report_path] + ([model_path] if model_path is not None else [])
    paths += [DATA_ROOT / "events" / f"{int(mid)}.json" for mid in catalog.match_id]
    if include_360:
        paths += [DATA_ROOT / "three-sixty" / f"{int(mid)}.json" for mid in catalog.match_id]
    return tuple(
        (str(path), path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else (str(path), None)
        for path in paths
    )


def current_xg_explanation_background():
    if is_wc360:
        corpus_key, background_path = "wc2022_360", WC2022_REPORTS / "shots_features_360.csv"
        expected_sha256 = (
            evaluation.get("output_files_sha256", {}).get("shots_features_360.csv") if evaluation else None
        )
    elif is_season:
        corpus_key, background_path = "epl_2015_16", SEASON_REPORTS / "shots_features.csv"
        expected_sha256 = evaluation.get("output_files_sha256", {}).get("shots_features.csv") if evaluation else None
    else:
        corpus_key, background_path = "demo", None
        expected_sha256 = None
    if background_path is not None and background_path.is_file():
        stamp = (background_path.stat().st_mtime_ns, background_path.stat().st_size)
    else:
        stamp = tuple(
            (int(mid), (DATA_ROOT / "events" / f"{int(mid)}.json").stat().st_mtime_ns) for mid in catalog.match_id
        )
    return get_xg_explanation_background(
        corpus_key,
        str(DATA_ROOT),
        tuple(int(mid) for mid in catalog.match_id),
        stamp,
        expected_sha256,
    )


def render_sorted_shap_bar(df, value_col, xlabel, title):
    ordered = df.sort_values(value_col, ascending=True)
    fig_bar, ax_bar = plt.subplots(figsize=(8, max(2.8, 0.38 * len(ordered) + 0.8)))
    fig_bar.patch.set_facecolor(DARK_PITCH_BG)
    ax_bar.set_facecolor(DARK_PITCH_BG)
    ax_bar.barh(ordered["Variable"], ordered[value_col], color="#00E59B", height=0.62)
    ax_bar.set_xlabel(xlabel, color="#E2E8F0")
    ax_bar.set_title(title, color="#F8FAFC", fontsize=11, pad=8)
    ax_bar.tick_params(colors="#E2E8F0", labelsize=9)
    for spine in ("top", "right"):
        ax_bar.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax_bar.spines[spine].set_color("#334155")
    fig_bar.tight_layout()
    st.pyplot(
        fig_bar,
        clear_figure=True,
        alt=f"{title}. Les barres résument les contributions des variables au modèle.",
    )
    plt.close(fig_bar)


@st.cache_data(max_entries=4)
def get_three_sixty_map(match_id: int, ts_stamp, data_root: str):
    return load_three_sixty_map(match_id, data_root)


@st.cache_data
def get_shots_with_360(match_id: int, ev_stamp, ts_stamp, data_root: str):
    ev = load_events(match_id, data_root)
    sh = extract_shots_features(ev)
    if not sh.empty:
        sh = extract_360_shot_context(sh, data_root)
    return sh


@st.cache_data
def get_match_tactical_autopsy(match_id: int, ev_stamp, ts_stamp, data_root: str, include_360: bool):
    raw_ev = load_raw_match_events(match_id, data_root)
    formations = extract_tactical_formations(raw_ev)
    ts_map = load_three_sixty_map(match_id, data_root) if include_360 else {}
    autopsies = extract_goal_autopsies(raw_ev, three_sixty_map=ts_map)
    return formations, autopsies


scouting_paths = [
    ROOT / path
    for path in [
        "reports/scouting_model.json",
        "reports/scouting_profiles.csv",
        "reports/player_season_profiles.csv",
        "models/scouting_style.joblib",
        "wyscout_data/events.zip",
        "wyscout_data/players.json",
        "wyscout_data/teams.json",
    ]
]
scouting_stamp = tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in scouting_paths)
scouting_bundle = get_scouting_data(scouting_stamp)

try:
    catalog = get_catalog()
    xg_model = get_xg_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns if MODEL_PATH.exists() else None)
    wyscout_players, wyscout_teams = get_wyscout_data()
except Exception as e:
    st.error(f"Erreur de chargement des données : {e}")
    st.stop()

corpus_short_name = {
    "Démonstration - Mondial 2022": "MONDIAL 2022 · ÉCHANTILLON LOMO",
    "Mondial 2022 complet (+ StatsBomb 360)": "MONDIAL 2022 · 360",
    "Saison complète - Premier League 2015/16": "PREMIER LEAGUE 2015/16",
}.get(selected_corpus, selected_corpus.upper())

render_hero_banner(
    active_corpus_label=corpus_short_name,
    match_count=len(catalog),
    is_wc360=is_wc360,
    video_studio_open=video_studio_open,
)


@st.cache_resource(show_spinner=False)
def _cached_pipeline_status() -> dict:
    return get_pipeline_status()


# ==============================================================================
# ESPACE DÉDIÉ : STUDIO VIDÉO TACTIQUE (TRACKING IA GPU + BIBLIOTHÈQUE CLIPS)
# ==============================================================================
if video_studio_open:
    st.subheader("🎬 Studio Vidéo Tactique — Tracking IA Local (GPU) & Bibliothèque de Clips")
    pipe_status = _cached_pipeline_status()
    if pipe_status["available"] and pipe_status["cuda_available"]:
        st.success(
            f"⚡ **Moteur Computer Vision GPU Actif :** `{pipe_status['gpu_name']}` ({pipe_status['vram_gb']} Go VRAM) + "
            "YOLOv8 + ByteTrack + FFmpeg H.264 — **exécution 100 % locale**, déposez directement un extrait `.mp4`."
        )
    elif pipe_status["available"]:
        st.info("🖥️ **Moteur Computer Vision local prêt (mode CPU)** — YOLOv8 + ByteTrack + FFmpeg H.264 disponibles.")
    else:
        st.warning(
            f"Composants optionnels absents (`{', '.join(pipe_status['missing'])}`). "
            "La bibliothèque de clips pré-analysés et l'import JSON restent pleinement opérationnels."
        )

    @st.cache_data(show_spinner=False, max_entries=8)
    def _load_local_video_faststart(path_str: str, mtime_ns: int) -> bytes:
        return ensure_mp4_faststart(Path(path_str).read_bytes())

    studio_tab_lib, studio_tab_gpu, studio_tab_import = st.tabs(
        [
            "📚 Bibliothèque de Clips",
            "🚀 Analyser une vidéo (.mp4 → IA GPU)",
            "📂 Importer un JSON externe",
        ]
    )

    # ---- TAB 2 : NOUVELLE VIDÉO -> TRACKING IA LOCAL (GPU) -------------------
    with studio_tab_gpu:
        st.markdown("#### Convertir un extrait vidéo broadcast (`.mp4`) en Tracking 120×80 + Vidéo Annotée")
        st.caption(
            "Importez un extrait vidéo `.mp4` (diffusion TV, Botola Pro, Champions League…). "
            "Le pipeline exécute YOLOv8 + ByteTrack localement, sépare les deux équipes par colorimétrie Lab des maillots, "
            "calibre l'homographie 29 points vers le référentiel 120×80 et sauvegarde le clip dans la bibliothèque locale."
        )
        new_vid_file = st.file_uploader(
            "1 · Choisir la vidéo brute du but (.mp4 / .mov / .mkv) :",
            type=["mp4", "mov", "mkv", "webm"],
            key="gpu_new_video_uploader",
        )
        g_c1, g_c2, g_c3 = st.columns([1.4, 1.0, 1.0])
        g_title = g_c1.text_input(
            "Titre du match / clip :",
            value="Mon Clip Tactique",
            placeholder="Ex. : Botola — Raja CA 2 - 1 Wydad AC",
            key="gpu_clip_title",
        )
        g_att = (
            g_c2.text_input("Équipe attaquante :", value="Équipe Attaque", key="gpu_clip_att").strip()
            or "Équipe Attaque"
        )
        g_def = (
            g_c3.text_input("Équipe défensive :", value="Équipe Défense", key="gpu_clip_def").strip()
            or "Équipe Défense"
        )

        g_c4, g_c5, g_c6, g_c7 = st.columns([1.1, 1.0, 1.0, 1.1])
        g_shooter = g_c4.text_input(
            "Nom du buteur (optionnel) :", value="", placeholder="Ex. : H. Ziyech…", key="gpu_clip_shooter"
        )
        g_color_hint = g_c5.selectbox(
            "Couleur maillot (attaque) :",
            ["Auto"] + list(JERSEY_COLOR_HINTS_LAB.keys()),
            key="gpu_clip_color_hint",
        )
        g_dir_lbl = g_c6.selectbox(
            "Sens d'attaque vidéo :",
            ["Vers la droite →", "Vers la gauche ←"],
            key="gpu_clip_dir",
        )
        g_shot_pct = g_c7.slider(
            "Moment du tir (% clip) :", min_value=15, max_value=95, value=72, step=1, key="gpu_clip_shot_pct"
        )

        run_gpu_disabled = (new_vid_file is None) or (not pipe_status["available"])
        if st.button(
            "🚀 Lancer Tracking IA (YOLO + ByteTrack sur GPU)",
            disabled=run_gpu_disabled,
            type="primary",
            key="btn_run_local_gpu_tracking",
        ):
            prog_bar = st.progress(0.0, text="Initialisation du moteur IA…")
            try:
                res_pipe = process_broadcast_video(
                    video_bytes=new_vid_file.getvalue(),
                    source_filename=new_vid_file.name,
                    match_title=g_title,
                    attacking_team=g_att,
                    defending_team=g_def,
                    shooter_name=g_shooter,
                    attack_direction="left" if "gauche" in g_dir_lbl else "right",
                    attacking_color_hint=g_color_hint,
                    shot_time_fraction=g_shot_pct / 100.0,
                    save_to_library=True,
                    root=ROOT,
                    progress_callback=lambda pct, msg: prog_bar.progress(pct, text=msg),
                )
                if res_pipe.get("saved"):
                    st.session_state["studio_selected_clip_id"] = res_pipe["saved"]["id"]
                    st.session_state["studio_just_created_msg"] = (
                        f"Clip **{g_title}** analysé sur `{res_pipe['device']}` ({res_pipe['n_frames']} frames) "
                        "et enregistré dans **📚 Mes Clips Sauvegardés** !"
                    )
                    st.rerun()
            except Exception as exc:
                prog_bar.empty()
                st.error(f"Erreur pendant le tracking IA local : {exc}")

    # ---- TAB 3 : IMPORT MANUEL JSON COLAB + SAUVEGARDE -----------------------
    with studio_tab_import:
        st.markdown("#### Importer un couple Vidéo `.mp4` + `*_tracking.json` (Colab ou externe)")
        imp_c1, imp_c2 = st.columns(2)
        imp_vid = imp_c1.file_uploader("Vidéo (.mp4) :", type=["mp4", "mov", "mkv", "webm"], key="imp_colab_vid")
        imp_json = imp_c2.file_uploader("Fichier tracking JSON (120×80) :", type=["json"], key="imp_colab_json")
        imp_name = st.text_input(
            "Nom de sauvegarde dans la bibliothèque :",
            value="",
            placeholder="Ex. : Derby Casablanca 2026",
            key="imp_colab_name",
        )
        if st.button(
            "💾 Enregistrer ce clip dans ma bibliothèque (persiste après F5)",
            disabled=(imp_json is None),
            key="btn_save_imported_clip",
        ):
            try:
                parsed = load_video_tracking_json(imp_json.getvalue())
                if imp_name.strip():
                    parsed["metadata"]["match_title"] = imp_name.strip()
                saved_imp = save_clip_to_library(
                    tracking_payload=parsed,
                    video_bytes=imp_vid.getvalue() if imp_vid is not None else None,
                    clip_name=imp_name.strip() or parsed["metadata"].get("match_title") or imp_json.name,
                    root=ROOT,
                )
                st.session_state["studio_selected_clip_id"] = saved_imp["id"]
                st.session_state["studio_just_created_msg"] = (
                    f"Clip **{parsed['metadata'].get('match_title', 'Importé')}** enregistré dans **📚 Mes Clips Sauvegardés** !"
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Import impossible : {exc}")

    # ---- TAB 1 : BIBLIOTHÈQUE DES CLIPS & ANALYSE TACTIQUE COMPLÈTE ----------
    with studio_tab_lib:
        if st.session_state.get("studio_just_created_msg"):
            st.success(st.session_state.pop("studio_just_created_msg"))

        saved_clips = list_saved_clips(ROOT)
        if not saved_clips:
            st.info(
                "Aucun clip enregistré pour l'instant. Ouvrez l'onglet **🚀 Analyser une vidéo (.mp4 → IA GPU)** "
                "pour générer votre première séquence tactique."
            )
            st.stop()

        clip_by_id = {c["id"]: c for c in saved_clips}
        clip_ids = list(clip_by_id.keys())
        if st.session_state.get("studio_selected_clip_id") not in clip_by_id:
            st.session_state["studio_selected_clip_id"] = clip_ids[0]

        lib_c1, lib_c2, lib_c3 = st.columns([1.9, 1.15, 0.85], vertical_alignment="bottom")
        selected_clip_id = lib_c1.selectbox(
            "1 · Sélectionner une séquence analysée :",
            clip_ids,
            format_func=lambda cid: clip_by_id[cid]["label"],
            key="studio_selected_clip_id",
        )
        swap_teams_flag = lib_c2.checkbox(
            "⇄ Inverser équipes",
            value=False,
            key=f"studio_swap_{selected_clip_id}",
            help="Inverse l'attribution attaque/défense issue du clustering KMeans des maillots.",
        )

        active_clip = clip_by_id[selected_clip_id]
        if not active_clip["is_builtin"]:
            if lib_c3.button("🗑️ Supprimer", key=f"btn_del_clip_{selected_clip_id}", width="stretch"):
                delete_saved_clip(active_clip["slug"], root=ROOT)
                st.session_state.pop("studio_selected_clip_id", None)
                st.rerun()

        if not active_clip.get("is_calibrated", True):
            st.warning(
                "⚠️ Ce clip utilise une homographie antérieure à la **Calibration 29 points (lignes & surface)**. "
                "Ré-analysez la vidéo `.mp4` brute dans l'onglet **🚀 Analyser une vidéo** pour une projection optimale."
            )
        source_signature = f"{selected_clip_id}_{active_clip['json_path'].stat().st_mtime_ns}_{int(swap_teams_flag)}"

        try:
            tracking_payload = load_video_tracking_json(active_clip["json_path"])
            if swap_teams_flag:
                tracking_payload = swap_tracking_teams(tracking_payload)
        except Exception as exc:
            st.error(f"Lecture du clip impossible : {exc}")
            st.stop()

        video_source = None
        if active_clip["video_path"] is not None and active_clip["video_path"].is_file():
            video_source = _load_local_video_faststart(
                str(active_clip["video_path"]),
                active_clip["video_path"].stat().st_mtime_ns,
            )

        v_meta = tracking_payload["metadata"]
        v_frames = tracking_payload["frames"]
        att_team_raw = str(v_meta.get("attacking_team", "Équipe Attaque"))
        def_team_raw = str(v_meta.get("defending_team", "Équipe Défense"))
        fps_val = float(v_meta.get("fps", 30.0))
        shot_f_default = min(max(0, int(v_meta.get("shot_frame_idx", len(v_frames) - 1))), len(v_frames) - 1)

        with st.container(border=True):
            st.markdown("#### 2 · Personnaliser librement le match, les équipes et le buteur")
            meta_c1, meta_c2, meta_c3, meta_c4 = st.columns([1.4, 1.0, 1.0, 1.1])
            custom_title = meta_c1.text_input(
                "Titre du match / clip :",
                value=str(v_meta.get("match_title", f"{att_team_raw} vs {def_team_raw}")),
                key=f"studio_title_{source_signature}",
            )
            custom_att = (
                meta_c2.text_input(
                    "Équipe attaquante :",
                    value=att_team_raw,
                    key=f"studio_att_{source_signature}",
                ).strip()
                or att_team_raw
            )
            custom_def = (
                meta_c3.text_input(
                    "Équipe défensive :",
                    value=def_team_raw,
                    key=f"studio_def_{source_signature}",
                ).strip()
                or def_team_raw
            )
            custom_shooter_name = meta_c4.text_input(
                "Nom du buteur / tireur (libre) :",
                value=str(v_meta.get("shooter_name", "")),
                placeholder="Ex. : H. Ziyech, Mon joueur…",
                key=f"studio_shooter_{source_signature}",
            ).strip()

        render_video_studio_header(
            clip_title=custom_title or f"{custom_att} vs {custom_def}",
            att_team=custom_att,
            def_team=custom_def,
            shooter_name=custom_shooter_name,
            fps=fps_val,
            frame_count=len(v_frames),
        )

        st.markdown("#### 3 · Lecteur Animé Côte à Côte (Vidéo Broadcast ↔ Radar 2D + Voronoï Live)")
        default_tid = v_meta.get("default_shooter_track_id")
        radar_shooter_tid = st.session_state.get(f"studio_active_shooter_tid_{source_signature}", default_tid)

        anim_vid_col, anim_radar_col = st.columns([1.05, 1.30])
        with anim_vid_col:
            if video_source is not None:
                st.video(video_source, format="video/mp4")
            else:
                st.info("Aucune vidéo `.mp4` associée à ce clip.")
            with st.container(border=True):
                st.markdown("**Fiche technique de la séquence**")
                pipeline_desc = str(v_meta.get("pipeline") or "YOLOv8 + ByteTrack + Homographie → 120×80")
                homography_desc = str(v_meta.get("homography_mode") or "Projection planaire 120×80")
                st.caption(
                    f"• **Pipeline CV :** `{pipeline_desc}`  \n"
                    f"• **Calibration terrain :** `{homography_desc}`  \n"
                    f"• **Cadence & durée :** `{len(v_frames)}` frames @ `{fps_val:.1f} FPS` (`{len(v_frames)/max(fps_val, 1.0):.1f} s`)  \n"
                    f"• **Instant clé du tir :** Frame `#{shot_f_default}` (`t = {shot_f_default/max(fps_val, 1.0):.2f} s`)"
                )
        with anim_radar_col:
            radar_html = build_animated_radar_html(
                tracking_payload,
                display_att=custom_att,
                display_def=custom_def,
                shooter_tid=radar_shooter_tid,
                shooter_name=custom_shooter_name,
            )
            if hasattr(st, "iframe"):
                st.iframe(
                    radar_html,
                    height=565,
                    alt="Radar tactique 2D animé avec contrôle Voronoï, lignes défensives, bloc équipe et vitesse",
                )
            else:
                import streamlit.components.v1 as _legacy_components

                _legacy_components.html(radar_html, height=565, scrolling=False)

        with st.expander("📐 Audit Quantitatif Computer Vision & Garde-Fou Parallaxe 3D (z > 0)", expanded=False):
            cv_telem = evaluate_cv_tracking_telemetry(tracking_payload)
            cv_k1, cv_k2, cv_k3, cv_k4 = st.columns(4)
            cv_k1.metric(
                "RMSE Homographie (UEFA)",
                f"{cv_telem['homography_rmse_m']:.2f} m",
                f"±{cv_telem['homography_rmse_sb']:.2f} u (120×80)",
            )
            cv_k2.metric(
                "Plausibilité Cinématique", f"{cv_telem['kinematic_plausibility_pct']:.1f} %", "seuil ≤ 11,5 m/s"
            )
            cv_k3.metric(
                "Persistance ByteTrack",
                f"{cv_telem['track_persistence_pct']:.1f} %",
                f"{cv_telem['unique_tracks']} pistes · {cv_telem['mean_track_duration_s']} s moy.",
            )
            cv_k4.metric(
                "Couverture Ballon",
                f"{cv_telem['ball_coverage_pct']:.1f} %",
                f"v_95 = {cv_telem['peak_ball_speed_mps']} m/s",
            )
            st.caption(
                f"**Niveau de calibration :** `{cv_telem['calibration_tier']}` · **Joueurs détectés / frame :** `{cv_telem['mean_players_per_frame']}`"
            )
            st.info(f"**Diagnostic physique 3D ($z > 0$) :** {cv_telem['aerial_warning']}")

        st.markdown(
            "#### 4 · Inspection Détaillée de la Frame, Pitch Control Dynamique & Inférence IA (`xG 360 + SHAP`)"
        )
        vc1, vc2, vc3 = st.columns([1.15, 1.35, 0.85])
        v_frame_idx = int(
            vc1.number_input(
                f"Frame vidéo à inspecter (0 à {len(v_frames) - 1}) :",
                min_value=0,
                max_value=len(v_frames) - 1,
                value=shot_f_default,
                step=1,
                key=f"studio_frame_idx_{source_signature}",
            )
        )
        v_spatial_mode = vc2.selectbox(
            "Modèle d'occupation spatiale :",
            [
                "Pitch Control Dynamique (Vitesses km/h & Temps d'Interception)",
                "Voronoï Géométrique Statique",
                "Aucun calque spatial",
            ],
            index=0,
            key=f"studio_spatial_mode_{source_signature}",
        )
        v_show_cone = vc3.checkbox(
            "Afficher cône de tir", value=(v_frame_idx == shot_f_default), key=f"studio_show_cone_{source_signature}"
        )

        cur_frame = v_frames[v_frame_idx]
        vor_info = compute_frame_voronoi(cur_frame, att_team_raw, def_team_raw)
        dyn_pc_info = (
            compute_video_frame_velocities_and_pitch_control(tracking_payload, v_frame_idx, att_team_raw, def_team_raw)
            if v_spatial_mode.startswith("Pitch Control")
            else None
        )

        att_on_frame = [p for p in (cur_frame.get("players") or []) if p.get("team") == att_team_raw]
        shooter_choices: dict[str, tuple[tuple[float, float] | None, int | None]] = {}
        for p_att in sorted(att_on_frame, key=lambda item: float(item.get("x", 0.0)), reverse=True):
            tid_val = p_att.get("track_id")
            tid_int = int(tid_val) if tid_val is not None else None
            lbl_name = f" · {custom_shooter_name}" if custom_shooter_name else ""
            shooter_choices[
                f"Joueur #{tid_val} · {custom_att}{lbl_name} ({float(p_att['x']):.1f}, {float(p_att['y']):.1f})"
            ] = ((float(p_att["x"]), float(p_att["y"])), tid_int)
        if cur_frame.get("ball") is not None:
            shooter_choices["Position du ballon détecté (auto)"] = (None, None)
        if not shooter_choices:
            shooter_choices["Automatique"] = (None, None)

        default_sh_idx = next(
            (
                i
                for i, k in enumerate(shooter_choices)
                if default_tid is not None and k.startswith(f"Joueur #{default_tid} ")
            ),
            0,
        )
        chosen_shooter_lbl = st.selectbox(
            "Tireur ciblé sur la frame (pour l'étoile ★, le cône 2D et le calcul xG 360 + SHAP) :",
            list(shooter_choices.keys()),
            index=default_sh_idx,
            key=f"studio_shooter_override_{source_signature}_{v_frame_idx}",
        )
        selected_shooter_xy, selected_shooter_tid = shooter_choices[chosen_shooter_lbl]
        active_shooter_key = f"studio_active_shooter_tid_{source_signature}"
        if st.session_state.get(active_shooter_key) != selected_shooter_tid:
            st.session_state[active_shooter_key] = selected_shooter_tid
            if selected_shooter_tid != radar_shooter_tid:
                st.rerun()

        vk1, vk2, vk3 = st.columns(3)
        if dyn_pc_info is not None:
            vk1.metric(f"Pitch Control Dynamique — {custom_att}", f"{dyn_pc_info['attacking_control_pct']:.1f} %")
            vk2.metric(f"Pitch Control Dynamique — {custom_def}", f"{dyn_pc_info['defending_control_pct']:.1f} %")
        else:
            vk1.metric(f"Contrôle spatial — {custom_att}", f"{vor_info['attacking_pct']:.1f} %")
            vk2.metric(f"Contrôle spatial — {custom_def}", f"{vor_info['defending_pct']:.1f} %")
        vk3.metric("Temps clip", f"{float(cur_frame.get('time_s', 0.0)):.2f} s")

        v_fig = plot_video_tracking_frame(
            cur_frame,
            attacking_team=att_team_raw,
            defending_team=def_team_raw,
            voronoi_info=vor_info,
            show_voronoi=(v_spatial_mode == "Voronoï Géométrique Statique"),
            show_shot_cone=v_show_cone,
            shooter_xy=selected_shooter_xy,
            title=f"{custom_att} vs {custom_def} — Frame #{v_frame_idx} (t={float(cur_frame.get('time_s', 0.0)):.2f}s)",
            display_att=custom_att,
            display_def=custom_def,
            shooter_name=custom_shooter_name,
        )
        if dyn_pc_info is not None and len(v_fig.axes) > 0:
            v_ax = v_fig.axes[0]
            v_ax.pcolormesh(
                dyn_pc_info["x_edges"],
                dyn_pc_info["y_edges"],
                dyn_pc_info["attacking_prob_grid"],
                cmap="coolwarm",
                vmin=0.0,
                vmax=1.0,
                alpha=0.34,
                shading="flat",
                zorder=1.1,
            )
            for pk in dyn_pc_info["player_kinematics"]:
                if pk["speed_kmh"] >= 4.0:
                    q_col = "#FDA4AF" if pk["team"] == att_team_raw else "#7DD3FC"
                    v_ax.quiver(
                        [pk["x"]],
                        [pk["y"]],
                        [pk["vx"] * 0.55],
                        [pk["vy"] * 0.55],
                        angles="xy",
                        scale_units="xy",
                        scale=1.0,
                        color=q_col,
                        width=0.0042,
                        zorder=4.5,
                    )
        st.pyplot(v_fig)
        plt.close(v_fig)

        st.markdown("##### 🧠 Inférence de nos modèles IA sur la frame sélectionnée")
        vid_model_options = {"wc_2022_360": "Logistique Calibrée + 360 (SHAP linéaire)"}
        if (ROOT / "models/wc_2022_xg_360_gbdt.joblib").is_file():
            vid_model_options["wc_2022_360_gbdt"] = "Gradient Boosting Monotone + 360 (Shapley Exact 2^M)"
        chosen_vid_model = st.radio(
            "Architecture IA d'évaluation du tir :",
            list(vid_model_options.keys()),
            format_func=lambda k: vid_model_options[k],
            horizontal=True,
            key=f"studio_xg_arch_{source_signature}",
        )
        try:
            shot_res = analyze_video_shot_frame(
                cur_frame,
                att_team_raw,
                def_team_raw,
                shooter_xy=selected_shooter_xy,
                model_key=chosen_vid_model,
            )
            sk_v1, sk_v2, sk_v3, sk_v4 = st.columns(4)
            sk_v1.metric("xG estimé (modèle 360)", f"{shot_res['xg_probability']:.1%}")
            sk_v2.metric(
                "xG sans 360",
                f"{shot_res['xg_without_360']:.1%}" if shot_res.get("xg_without_360") is not None else "N/D",
            )
            sk_v3.metric(
                "Distance / Angle", f"{shot_res['distance_to_goal']:.1f} u · {shot_res['shot_angle_deg']:.1f}°"
            )
            ext360 = shot_res["extracted_360"]
            sk_v4.metric("Défenseurs dans cône", f"{ext360['defenders_in_cone']}")

            shap_v_df = pd.DataFrame(shot_res["shap_factors"]).sort_values("shap_log_odds", ascending=True)
            shap_v_df = shap_v_df.rename(columns={"label": "Variable", "shap_log_odds": "Contribution SHAP (log-odds)"})
            shap_v_df["Sens"] = np.where(
                shap_v_df["Contribution SHAP (log-odds)"] >= 0, "Augmente le xG", "Diminue le xG"
            )
            st.bar_chart(
                shap_v_df,
                x="Variable",
                y="Contribution SHAP (log-odds)",
                color="Sens",
                horizontal=True,
                sort=False,
                height=min(420, max(280, 34 * len(shap_v_df))),
            )

            xt_vid = analyze_video_ball_xt(tracking_payload, v_frame_idx)
            if xt_vid is not None:
                st.info(
                    f"**Expected Threat (xT) de l'action :** de `{xt_vid['xt_start']:.4f}` à `{xt_vid['xt_end']:.4f}` "
                    f"(**ΔxT = {xt_vid['xt_added']:+.4f}**, progression vers le but : `{xt_vid['goal_progression']:+.1f} u`). "
                    f"{xt_vid['interpretation']}"
                )
        except (ValueError, FileNotFoundError) as exc:
            st.warning(f"Inférence xG 360 sur cette frame indisponible : {exc}")

    st.stop()

# Recherche rapide commune : un seul champ pour les matchs du corpus actif et
# les profils Wyscout disponibles, avec synchronisation des sélecteurs détaillés.
match_options = dict(zip(catalog["label"].astype(str), catalog["match_id"]))
search_actions = {}
search_labels = {}
with st.container(border=True):
    st.markdown("#### 🔎 Recherche rapide — matchs et joueurs")
    with st.form("global_search_form", border=False):
        search_input_col, search_button_col = st.columns([4.2, 1.2], vertical_alignment="bottom")
        with search_input_col:
            search_input = st.text_input(
                "Chercher un match ou un joueur",
                placeholder="Ex. : Morocco, Canada, 2022-12-01, Mbappé…",
                key="global_search_query",
                label_visibility="collapsed",
                type="search",
            )
        with search_button_col:
            search_submitted = st.form_submit_button(
                "Chercher",
                icon=":material/search:",
                width="stretch",
            )
    if search_submitted:
        st.session_state["_global_search_active_query"] = search_input.strip()
        st.session_state["_global_search_applied"] = None
        st.session_state["global_search_result"] = ""

    search_query = st.session_state.get("_global_search_active_query", "")
    normalized_query = normalize_search_text(search_query)
    search_context = (normalized_query, selected_corpus)
    if st.session_state.get("_global_search_last_context") != search_context:
        st.session_state["_global_search_last_context"] = search_context
        st.session_state["_global_search_applied"] = None
        st.session_state["global_search_result"] = ""

    if normalized_query:
        search_hits = []
        for row in catalog.itertuples(index=False):
            match_label = str(row.label)
            competition = str(getattr(row, "competition", ""))
            season = str(getattr(row, "season", ""))
            searchable = normalize_search_text(f"{match_label} {competition} {season}")
            if normalized_query in searchable:
                result_id = f"match::{int(row.match_id)}"
                display = f"⚽ Match · {match_label} · {competition} {season}".strip()
                search_hits.append((0 if searchable.startswith(normalized_query) else 1, display, result_id))
                search_actions[result_id] = {"kind": "match", "label": match_label, "id": int(row.match_id)}
                search_labels[result_id] = display

        if scouting_bundle is not None:
            profiles_for_search = scouting_bundle[0]
            for row in profiles_for_search.itertuples(index=False):
                player_name = decode_wyscout_text(row.short_name)
                team_name = decode_wyscout_text(row.observed_teams)
                competition = str(row.competition)
                searchable = normalize_search_text(f"{player_name} {team_name} {competition}")
                if normalized_query in searchable:
                    result_id = f"player::{row.profile_id}"
                    display = f"👤 Joueur · {player_name} · {competition} · {team_name}"
                    search_hits.append(
                        (
                            0 if normalize_search_text(player_name).startswith(normalized_query) else 1,
                            display,
                            result_id,
                        )
                    )
                    search_actions[result_id] = {
                        "kind": "player",
                        "id": row.profile_id,
                        "competition": competition,
                    }
                    search_labels[result_id] = display

        search_hits.sort(key=lambda hit: (hit[0], hit[1].casefold()))
        search_hits = search_hits[:10]
        if search_hits:
            st.caption("Les résultats couvrent les matchs du corpus sélectionné et les profils Wyscout disponibles.")
            result_ids = ["", *(hit[2] for hit in search_hits)]
            selected_search_result = st.selectbox(
                "Résultats",
                result_ids,
                format_func=lambda result_id: (
                    "Choisir un résultat…" if not result_id else search_labels.get(result_id, result_id)
                ),
                key="global_search_result",
                label_visibility="collapsed",
            )
            if selected_search_result:
                action = search_actions[selected_search_result]
                applied_token = (normalized_query, selected_search_result)
                if st.session_state.get("_global_search_applied") != applied_token:
                    if action["kind"] == "match":
                        st.session_state["xg_match_selector"] = action["label"]
                    else:
                        st.session_state["profile_league"] = action["competition"]
                        st.session_state["profile_target"] = action["id"]
                    st.session_state["_global_search_applied"] = applied_token

                if action["kind"] == "match":
                    if st.session_state.get("xg_match_selector") == action["label"]:
                        st.success(
                            f"Match présélectionné : {action['label']} — ouvrez l’onglet 02 · xG / xT pour l’analyser."
                        )
                    else:
                        st.caption("Sélectionnez à nouveau le résultat pour présélectionner ce match.")
                elif (
                    st.session_state.get("profile_league") == action["competition"]
                    and st.session_state.get("profile_target") == action["id"]
                ):
                    st.success(
                        f"Joueur présélectionné : {search_labels[selected_search_result]} — ouvrez l’onglet 04 · Joueurs pour l’analyser."
                    )
                else:
                    st.caption("Sélectionnez à nouveau le résultat pour présélectionner ce joueur.")
            else:
                st.session_state["_global_search_applied"] = None
        else:
            st.info("Aucun résultat trouvé dans le corpus et les profils disponibles.")
    else:
        st.caption("Saisissez un club, une sélection, une date ou un joueur pour accéder directement à son analyse.")

# Suppress stale artifacts when either the corpus or the exported model changes.
ts_dir = str(DATA_ROOT / "three-sixty") if is_wc360 else None
evaluation = verified_report(
    str(METRICS_PATH),
    str(DATA_ROOT / "events"),
    tuple(catalog.match_id),
    str(MODEL_PATH),
    artifact_stamps(METRICS_PATH, MODEL_PATH, include_360=is_wc360),
    three_sixty_directory=ts_dir,
)
xt_model = verified_report(
    str(XT_PATH), str(DATA_ROOT / "events"), tuple(catalog.match_id), None, artifact_stamps(XT_PATH)
)
wc_base_model = None
if evaluation is None:
    xg_model = None
elif is_wc360 and WC2022_BASE_MODEL_PATH.is_file():
    base_meta = evaluation.get("baseline_model", {})
    if file_sha256(WC2022_BASE_MODEL_PATH) == base_meta.get("sha256"):
        wc_base_model = get_xg_model(str(WC2022_BASE_MODEL_PATH), WC2022_BASE_MODEL_PATH.stat().st_mtime_ns)
if xt_model is not None:
    try:
        xt_values = np.asarray(xt_model["values"], dtype=float)
        if (
            xt_values.shape != (xt_model["ny"], xt_model["nx"])
            or not np.isfinite(xt_values).all()
            or not xt_model["converged"]
        ):
            xt_model = None
    except (KeyError, ValueError, TypeError):
        xt_model = None

# Navigation courte ; les titres complets et explications restent dans chaque page.
st.markdown("#### Parcours d’analyse")
st.caption("Sélectionnez un module pour consulter ses modélisations, visualisations spatiales et explications SHAP.")
tab_eda, tab_xg, tab_spatial, tab_scouting, tab_report = st.tabs(
    ["01 · Données", "02 · xG / xT", "03 · Tactique", "04 · Joueurs", "05 · Rapport"]
)

# ==============================================================================
# TAB 1 : MODULE 1 - STANDARDISATION & INGENIERIE DES DONNEES
# ==============================================================================
with tab_eda:
    st.subheader("Module 1 : Ingénierie et Standardisation Multibases")
    st.markdown(
        "Ce module centralise et convertit les trois sources de données ouvertes mondiales "
        "dans un référentiel unique normalisé de **120 × 80 unités**."
    )

    col_d1, col_d2, col_d3 = st.columns(3)
    col_d1.metric("StatsBomb Open Data", f"{len(catalog)} Matchs annotés", "Events vérifiés")
    col_d2.metric(
        "Wyscout / Figshare",
        f"{len(wyscout_players) if wyscout_players is not None else 0:,} fiches joueurs",
        "Profils : cinq championnats 2017/18",
    )
    col_d3.metric("Metrica Sports", f"{len(available_metrica_games())} matchs CSV lisibles", "Tracking 25 FPS")

    st.markdown("#### Formule de Standardisation des Coordonnées :")
    st.latex(
        r"x_{\text{std}} = x_{\text{source}} \times \frac{120}{L_{\text{source}}}, \quad y_{\text{std}} = y_{\text{source}} \times \frac{80}{W_{\text{source}}}"
    )

    if is_wc360:
        st.success(
            "💡 **Conformité technique & StatsBomb 360 activé :** "
            "Les données StatsBomb sont nativement en [0-120] × [0-80] et les captures **StatsBomb 360** "
            "(`freeze_frame` des joueurs visibles enregistrés par StatsBomb) sont intégrées au modèle xG contextuel sur **64/64 matchs**."
        )
    else:
        st.info(
            "💡 **Conformité technique :** "
            "Les données StatsBomb sont nativement en [0-120] × [0-80]. "
            "Les coordonnées Wyscout [0-100] sont converties par x × 1.2 et y × 0.8. "
            "Les positions de tracking Metrica [0-1] sont projetées par x × 120 et y × 80. "
            "*(Les captures spatiales StatsBomb 360 sont activées sur le corpus « Mondial 2022 · 64 matchs + 360 »)*."
        )

    st.markdown("---")
    st.markdown(f"#### Catalogue des {len(catalog)} Matchs StatsBomb actuellement disponibles :")
    dataframe_full_width(catalog[["match_id", "competition", "season", "label"]], width="stretch")
    if is_chronological and evaluation is not None:
        parts = evaluation["inventory"]["partitions"]
        extra_360 = (
            f" ; **{evaluation['inventory']['shots_with_360']} / {evaluation['inventory']['shots_evaluated']} tirs** "
            f"avec capture 360 ({evaluation['inventory']['frames_360']:,} frames)"
            if is_wc360
            else ""
        )
        st.info(
            f"Corpus complet importé et vérifié : {len(catalog)} matchs. "
            f"Répartition : {parts['train']['matches']} matchs d'entraînement, "
            f"{parts['calibration']['matches']} de calibration et {parts['test']['matches']} de test réservé{extra_360}."
        )

# ==============================================================================
# TAB 2 : MODULE 2 - EXPECTED GOALS (xG) & SHOT MAP
# ==============================================================================
with tab_xg:
    st.subheader("Module 2 : Modélisation Prédictive des Actions — Expected Goals (xG)")

    # Sélecteur de match
    available_match_labels = list(match_options.keys())
    if st.session_state.get("xg_match_selector") not in match_options:
        st.session_state["xg_match_selector"] = available_match_labels[0]
    selected_label = st.selectbox(
        "Sélectionner un match à analyser :",
        available_match_labels,
        key="xg_match_selector",
    )
    match_id = match_options[selected_label]

    ev_stamp = (DATA_ROOT / "events" / f"{match_id}.json").stat().st_mtime_ns
    events_df = get_events(match_id, ev_stamp, str(DATA_ROOT))
    if is_wc360:
        ts_path = DATA_ROOT / "three-sixty" / f"{match_id}.json"
        ts_stamp = ts_path.stat().st_mtime_ns if ts_path.exists() else None
        shots_df = get_shots_with_360(match_id, ev_stamp, ts_stamp, str(DATA_ROOT))
    else:
        shots_df = extract_shots_features(events_df)

    # Appliquer le modèle xG
    if xg_model is not None and not shots_df.empty:
        feat_cols = FEATURE_COLUMNS_360 if is_wc360 else FEATURE_COLUMNS
        shots_df["custom_xg"] = np.nan
        # Base geometric columns must be finite; missing 360 fields are imputed inside the 360 pipeline.
        valid_features = np.isfinite(shots_df[FEATURE_COLUMNS].to_numpy(dtype=float)).all(axis=1)
        valid_features &= shots_df.x.between(0, 120) & shots_df.y.between(0, 80)
        if valid_features.any():
            shots_df.loc[valid_features, "custom_xg"] = xg_model.predict_proba(shots_df.loc[valid_features, feat_cols])[
                :, 1
            ]
            if is_wc360 and wc_base_model is not None:
                shots_df["xg_sans_360"] = np.nan
                shots_df.loc[valid_features, "xg_sans_360"] = wc_base_model.predict_proba(
                    shots_df.loc[valid_features, FEATURE_COLUMNS]
                )[:, 1]
        if not valid_features.all():
            st.warning(
                f"{int((~valid_features).sum())} tir(s) non évalué(s) : coordonnées hors terrain ou variables manquantes. "
                "Le total xG porte seulement sur les tirs évaluables."
            )
        if is_chronological:
            role = next(
                label
                for key, label in [("train", "entraînement"), ("calibration", "calibration"), ("test", "test réservé")]
                if int(match_id) in evaluation["split"][key + "_match_ids"]
            )
            test_count = len(evaluation["split"]["test_match_ids"])
            model_desc = (
                "logistique + StatsBomb 360 avec calibration sigmoid"
                if is_wc360
                else "logistique avec calibration sigmoid"
            )
            st.caption(
                f"Source xG : {model_desc}. Ce match appartient à la partition {role}. "
                f"Les métriques globales ci-dessous portent uniquement sur les {test_count} matchs du test réservé."
            )
        else:
            st.caption(
                "Source xG : modèle logistique local réentraîné sur le corpus disponible. "
                "Les métriques CV ci-dessous proviennent de modèles entraînés sans le match évalué."
            )
    else:
        if not shots_df.empty:
            shots_df["custom_xg"] = shots_df["shot.statsbomb_xg"] if "shot.statsbomb_xg" in shots_df.columns else np.nan
            st.warning(
                "Modèle local absent ou non vérifié : source xG = StatsBomb si disponible. Aucun xG constant n'est inventé."
            )

    fixture = catalog.loc[catalog.match_id.eq(match_id)].iloc[0]
    sb_pills = (
        [("StatsBomb 360 Actif", "neon")]
        if is_wc360
        else ([("Premier League · 380 Matchs", "blue")] if is_season else [("Échantillon LOMO · 10 Matchs", "gold")])
    )
    render_match_center_scoreboard(fixture, extra_pills=sb_pills)

    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
    total_shots = len(shots_df)
    total_goals = int(shots_df["is_goal"].sum()) if not shots_df.empty else 0
    official_goals = int(fixture.home_score) + int(fixture.away_score)
    total_xg = shots_df["custom_xg"].sum(min_count=1) if not shots_df.empty else 0.0
    total_xg_str = f"{total_xg:.2f}" if pd.notna(total_xg) else "N/D"

    col_kpi1.metric("Tirs du match", f"{total_shots}")
    col_kpi2.metric("Buts du match", f"{official_goals} ⚽")
    col_kpi3.metric("Total xG estimé", total_xg_str)
    if evaluation is not None:
        score = evaluation["metrics"][evaluation.get("primary_variant", "logistic")]
        kpi_label = (
            "ROC-AUC test réservé (360)"
            if is_wc360
            else ("ROC-AUC test réservé" if is_season else "ROC-AUC hors match (CV)")
        )
        col_kpi4.metric(
            kpi_label,
            f"{score['roc_auc']:.3f}" if score["roc_auc"] is not None else "N/D",
            f"Brier : {score['brier_score']:.3f}",
        )
        if is_chronological:
            st.caption(
                "Test chronologique réservé : strictement exclu de l'entraînement, de la calibration et du choix du modèle. "
                "Évaluation inter-compétitions disponible dans l'onglet 05 · Rapport."
            )
        else:
            st.caption(
                f"Validation croisée Leave-One-Match-Out ({len(evaluation['folds'])} plis) ; pour les tests finaux réservés, sélectionnez Mondial 2022 (64 matchs) ou Premier League (380 matchs)."
            )
    else:
        col_kpi4.metric("Validation locale", "Non disponible")
    st.caption(
        f"Score : {fixture.home_team} {fixture.home_score} - {fixture.away_score} {fixture.away_team}. "
        f"{total_goals} but(s) issus d'un tir ; les buts contre son camp ne sont pas des tirs convertis du modèle xG."
    )

    def _export_current_match_pdf() -> bytes:
        xt_summary_df = None
        if xt_model is not None:
            _moves = score_xt_moves(prepare_xt_actions(events_df, xt_model["nx"], xt_model["ny"]), xt_model)
            if not _moves.empty:
                xt_summary_df = (
                    _moves.groupby(["player.name", "team.name"])
                    .agg(actions_reussies=("xt_added", "size"), xT_net=("xt_added", "sum"))
                    .reset_index()
                    .sort_values("xT_net", ascending=False)
                )
        if evaluation is not None:
            _sc = evaluation["metrics"][evaluation.get("primary_variant", "logistic")]
            _m_lbl = "ROC-AUC test (360)" if is_wc360 else ("ROC-AUC test" if is_season else "ROC-AUC CV")
            _m_val = (
                f"{_sc['roc_auc']:.3f} (Brier {_sc['brier_score']:.3f})" if _sc.get("roc_auc") is not None else "N/D"
            )
        else:
            _m_lbl, _m_val = "Validation locale", "Non disponible"
        return build_match_pdf_bytes(
            match_label=selected_label,
            fixture=fixture,
            shots_df=shots_df,
            player_xt_df=xt_summary_df,
            corpus_label=selected_corpus,
            kpi_metric_label=_m_lbl,
            kpi_metric_value=_m_val,
            uses_360=is_wc360,
        )

    st.download_button(
        "📄 Exporter la fiche tactique PDF du match (1 page)",
        data=_export_current_match_pdf,
        file_name=f"fiche_tactique_match_{int(match_id)}.pdf",
        mime="application/pdf",
        key=f"download_match_pdf_{selected_corpus}_{int(match_id)}",
    )

    # Shot Map (différenciation chromatique Domicile vs Extérieur)
    if not shots_df.empty:
        pitch = Pitch(pitch_type="statsbomb", pitch_color=DARK_PITCH_BG, line_color="#94A3B8", goal_type="box")
        fig, ax = pitch.draw(figsize=(10, 6.5))
        fig.patch.set_facecolor(DARK_PITCH_BG)

        home_name_sm = str(fixture.home_team)
        away_name_sm = str(fixture.away_team)
        team_palette = [
            (home_name_sm, "#38BDF8"),
            (away_name_sm, "#00E59B"),
        ]
        for t_name, t_color in team_palette:
            t_shots = shots_df[shots_df["team.name"] == t_name]
            if t_shots.empty:
                continue
            t_ng = t_shots[t_shots["is_goal"] == 0]
            t_g = t_shots[t_shots["is_goal"] == 1]
            if not t_ng.empty:
                pitch.scatter(
                    t_ng["x"],
                    t_ng["y"],
                    s=t_ng["custom_xg"].fillna(0) * 900 + 70,
                    c=t_color,
                    alpha=0.80,
                    edgecolors="#FFFFFF",
                    linewidth=1.1,
                    ax=ax,
                    label=f"Tir · {t_name}",
                )
            if not t_g.empty:
                pitch.scatter(
                    t_g["x"],
                    t_g["y"],
                    s=t_g["custom_xg"].fillna(0) * 900 + 150,
                    c=t_color,
                    marker="*",
                    alpha=0.98,
                    edgecolors="#F59E0B",
                    linewidth=1.8,
                    ax=ax,
                    label=f"But (★) · {t_name}",
                )

        other_shots = shots_df[~shots_df["team.name"].isin([home_name_sm, away_name_sm])]
        if not other_shots.empty:
            pitch.scatter(
                other_shots["x"],
                other_shots["y"],
                s=other_shots["custom_xg"].fillna(0) * 900 + 75,
                c="#F59E0B",
                alpha=0.85,
                edgecolors="#FFFFFF",
                linewidth=1.1,
                ax=ax,
                label="Autre tir",
            )

        home_xg_tot = float(shots_df.loc[shots_df["team.name"].eq(home_name_sm), "custom_xg"].sum())
        away_xg_tot = float(shots_df.loc[shots_df["team.name"].eq(away_name_sm), "custom_xg"].sum())
        ax.legend(
            facecolor="#0F172A",
            edgecolor="#334155",
            labelcolor="#F8FAFC",
            loc="upper left",
            markerscale=0.45,
            labelspacing=0.85,
            fontsize=8.5,
        )
        ax.set_title(
            f"Shot Map : {home_name_sm} ({home_xg_tot:.2f} xG) vs {away_name_sm} ({away_xg_tot:.2f} xG) | Total : {total_xg_str} xG",
            fontsize=12.2,
            color="#F8FAFC",
            pad=12,
        )
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Lecture : un cercle représente un tir non converti ; une étoile bordée d'or (★) représente un but sur tir. "
            "Bleu : équipe domicile ; Vert émeraude : équipe extérieure. Les deux équipes sont projetées vers la droite pour comparer la qualité géométrique des occasions."
        )

        # Tableau détaillé
        st.markdown("#### Détail des Tirs et Calcul Géométrique (Distance & Angle Al-Kashi) :")
        extra_360_cols = (
            [
                "xg_sans_360",
                "has_360",
                "defenders_in_cone",
                "nearest_defender_dist",
                "opponents_within_3m",
                "gk_in_cone",
                "gk_dist_to_goal",
            ]
            if is_wc360
            else []
        )
        cols_disp = [
            c
            for c in [
                "minute",
                "player.name",
                "team.name",
                "distance_to_goal",
                "shot_angle_deg",
                "body_part",
                "is_goal",
            ]
            + extra_360_cols
            + ["custom_xg", "shot.statsbomb_xg"]
            if c in shots_df.columns
        ]
        dataframe_full_width(shots_df[cols_disp].round(3 if is_wc360 else 2), width="stretch")

        if xg_model is not None and "custom_xg" in shots_df:
            with st.expander("🧭 Pourquoi ce tir a ce xG ? — Explication SHAP"):
                scored_shots = shots_df.loc[shots_df["custom_xg"].notna()]
                if scored_shots.empty:
                    st.info("Aucun tir évalué dans ce match ne peut être expliqué.")
                else:
                    shap_options = {}
                    for number, (shot_idx, shot_row) in enumerate(scored_shots.iterrows(), start=1):
                        goal_tag = "but" if int(shot_row["is_goal"]) == 1 else "tir"
                        shap_options[
                            f"#{number} · {int(shot_row['minute'])}' — {shot_row['player.name']} · {goal_tag} · xG {shot_row['custom_xg']:.3f}"
                        ] = shot_idx
                    selected_shap_label = st.selectbox(
                        "Choisir le tir à expliquer :",
                        list(shap_options),
                        key=f"shap_shot_{selected_corpus}_{match_id}",
                    )
                    selected_shap_idx = shap_options[selected_shap_label]
                    background_cols = FEATURE_COLUMNS_360 if is_wc360 else FEATURE_COLUMNS
                    try:
                        shap_background = current_xg_explanation_background()
                        shap_result = explain_linear_xg(
                            xg_model,
                            shap_background,
                            shots_df.loc[[selected_shap_idx], background_cols],
                            feature_names=background_cols,
                        )
                        shap_names_fr = {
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
                        contributions = np.asarray(shap_result.contributions, dtype=float)
                        raw_values = shots_df.loc[selected_shap_idx, background_cols]
                        explanation_rows = []
                        for feature, value, contribution in zip(background_cols, raw_values, contributions):
                            explanation_rows.append(
                                {
                                    "Variable": shap_names_fr.get(feature, feature),
                                    "Valeur du tir": format_xg_feature_value(feature, value),
                                    "Contribution SHAP (log-odds)": float(contribution),
                                    "Multiplicateur des cotes (odds)": float(np.exp(np.clip(contribution, -20, 20))),
                                }
                            )
                        explanation_table = pd.DataFrame(explanation_rows)
                        explanation_table = explanation_table.reindex(
                            explanation_table["Contribution SHAP (log-odds)"].abs().sort_values(ascending=False).index
                        )
                        base_probability = 1 / (1 + np.exp(-shap_result.baseline_log_odds))
                        shap_kpi1, shap_kpi2 = st.columns(2)
                        shap_kpi1.metric("Probabilité au profil moyen du train", f"{base_probability:.3f}")
                        shap_kpi2.metric("xG du tir expliqué", f"{shap_result.predicted_probability:.3f}")
                        st.caption(
                            "La référence est la probabilité calculée au profil moyen des variables train, après transformation. "
                            "Ce n’est ni la moyenne des xG du train ni le taux réel de buts."
                        )
                        dataframe_full_width(
                            explanation_table.round(
                                {
                                    "Contribution SHAP (log-odds)": 4,
                                    "Multiplicateur des cotes (odds)": 3,
                                }
                            ),
                            hide_index=True,
                            width="stretch",
                        )
                        contribution_col = "Contribution SHAP (log-odds)"
                        local_plot = explanation_table[["Variable", contribution_col]].copy()
                        local_plot["Sens"] = np.where(
                            local_plot[contribution_col] >= 0,
                            "Augmente le log-odds",
                            "Diminue le log-odds",
                        )
                        local_plot = local_plot.sort_values(contribution_col, ascending=True)
                        st.bar_chart(
                            local_plot,
                            x="Variable",
                            y=contribution_col,
                            color="Sens",
                            horizontal=True,
                            sort=False,
                            height=min(480, max(240, 36 * len(local_plot))),
                            alt="Contributions positives et négatives des variables au xG de ce tir.",
                        )
                        summary = summarize_xg_contributions(
                            background_cols,
                            raw_values.to_numpy(),
                            contributions,
                            feature_labels=shap_names_fr,
                            top_n=3,
                        )
                        xg_up_text = ", ".join(summary["increase"]) or "aucune variable observée"
                        xg_down_text = ", ".join(summary["decrease"]) or "aucune variable observée"
                        st.markdown("**En mots :**")
                        st.info(
                            f"Le modèle estime une **probabilité de but de {shap_result.predicted_probability:.1%}**. "
                            f"Au profil moyen du train, la probabilité de référence est **{base_probability:.1%}**. "
                            f"Parmi les variables observées, celles qui augmentent le plus le log-odds : {xg_up_text}. "
                            f"Celles qui le diminuent le plus : {xg_down_text}. "
                            "C’est l’explication du calcul du modèle, pas une preuve de la cause d’un but."
                        )
                        if summary["imputed"]:
                            st.caption(
                                "Donnée(s) absente(s) : " + ", ".join(summary["imputed"]) + ". "
                                "Leur contribution reste dans le tableau, mais elle reflète la médiane d’entraînement utilisée par le modèle, "
                                "pas un joueur directement observé dans cette capture."
                            )
                        st.caption(
                            "Les contributions s'additionnent sur l'échelle log-odds et reconstruisent le xG affiché. "
                            "Le multiplicateur exp(contribution) agit sur les cotes (odds), pas directement sur la probabilité. "
                            "Une contribution positive augmente les cotes estimées par rapport au point de référence ; "
                            "elle ne représente pas des points de pourcentage et ne prouve pas une causalité. "
                            "Les variables corrélées ne sont pas réparties selon un modèle causal. "
                            "Pour le Mondial complet et la Premier League, la référence vient uniquement des tirs train. "
                            "La démonstration 10 matchs utilise son corpus complet, car le modèle y a été entraîné, sans échantillon de test indépendant."
                        )
                    except (ValueError, TypeError, KeyError, OSError) as exc:
                        st.warning(f"Explication SHAP indisponible pour ce tir : {exc}")

        if is_wc360:
            st.markdown("#### 🎥 Inspecteur StatsBomb 360 (Capture spatiale du tir)")
            ts_map = get_three_sixty_map(int(match_id), ts_stamp, str(DATA_ROOT))
            shot_options = {}
            for idx_s, srow in shots_df.iterrows():
                tag_goal = "⚽ BUT" if int(srow["is_goal"]) == 1 else str(srow.get("shot.outcome.name", "Tir"))
                tag_360 = "360 ✓" if int(srow.get("has_360", 0)) == 1 else "sans 360"
                xg_val = f"{srow['custom_xg']:.3f}" if pd.notna(srow.get("custom_xg")) else "N/D"
                lbl = f"#{idx_s + 1} · {int(srow['minute'])}' — {srow['player.name']} ({srow['team.name']}) | {tag_goal} | xG 360: {xg_val} [{tag_360}]"
                shot_options[lbl] = idx_s
            chosen_shot_label = st.selectbox(
                "Choisir un tir à inspecter en vue 360 :",
                list(shot_options.keys()),
                key=f"shot_360_{match_id}",
            )
            chosen_shot_idx = shot_options[chosen_shot_label]
            srow = shots_df.loc[chosen_shot_idx]
            frame = ts_map.get(srow["id"])
            if frame is not None:
                from matplotlib.patches import Polygon

                p360 = Pitch(pitch_type="statsbomb", pitch_color=DARK_PITCH_BG, line_color="#94A3B8", goal_type="box")
                f360, ax360 = p360.draw(figsize=(10, 6))
                f360.patch.set_facecolor(DARK_PITCH_BG)
                vis = frame.get("visible_area") or []
                if len(vis) >= 6:
                    vis_pts = list(zip(vis[0::2], vis[1::2]))
                    ax360.add_patch(
                        Polygon(
                            vis_pts,
                            closed=True,
                            facecolor="#38bdf8",
                            edgecolor="#38bdf8",
                            linestyle="--",
                            linewidth=1.0,
                            alpha=0.10,
                            zorder=1,
                            label="Zone caméra 360",
                        )
                    )
                sx, sy = float(srow["x"]), float(srow["y"])
                ax360.add_patch(
                    Polygon(
                        [(sx, sy), (120.0, 36.0), (120.0, 44.0)],
                        closed=True,
                        facecolor="#eab308",
                        edgecolor="#eab308",
                        linewidth=1.2,
                        alpha=0.14,
                        zorder=2,
                        label="Cône de tir",
                    )
                )

                ff = frame.get("freeze_frame") or []
                mates_x, mates_y = [], []
                in_cone_x, in_cone_y = [], []
                out_cone_x, out_cone_y = [], []
                gk_x, gk_y = [], []
                for p in ff:
                    loc = p.get("location")
                    if not (isinstance(loc, list) and len(loc) >= 2):
                        continue
                    px, py = float(loc[0]), float(loc[1])
                    if p.get("actor"):
                        continue
                    if p.get("teammate"):
                        mates_x.append(px)
                        mates_y.append(py)
                    elif p.get("keeper"):
                        gk_x.append(px)
                        gk_y.append(py)
                    elif point_in_triangle(px, py, sx, sy, 120.0, 36.0, 120.0, 44.0):
                        in_cone_x.append(px)
                        in_cone_y.append(py)
                    else:
                        out_cone_x.append(px)
                        out_cone_y.append(py)

                if mates_x:
                    p360.scatter(
                        mates_x,
                        mates_y,
                        s=110,
                        c="#22c55e",
                        edgecolors="white",
                        lw=1.0,
                        ax=ax360,
                        zorder=3,
                        label="Coéquipiers visibles",
                    )
                if out_cone_x:
                    p360.scatter(
                        out_cone_x,
                        out_cone_y,
                        s=110,
                        c="#ef4444",
                        edgecolors="white",
                        lw=1.0,
                        ax=ax360,
                        zorder=3,
                        label="Défenseurs (hors cône)",
                    )
                if in_cone_x:
                    p360.scatter(
                        in_cone_x,
                        in_cone_y,
                        s=180,
                        c="#f43f5e",
                        marker="X",
                        edgecolors="#fef08a",
                        lw=1.3,
                        ax=ax360,
                        zorder=4,
                        label="Défenseurs DANS le cône",
                    )
                if gk_x:
                    p360.scatter(
                        gk_x,
                        gk_y,
                        s=180,
                        c="#a855f7",
                        marker="D",
                        edgecolors="white",
                        lw=1.2,
                        ax=ax360,
                        zorder=4,
                        label="Gardien adverse",
                    )
                p360.scatter(
                    [sx],
                    [sy],
                    s=240,
                    c="#F59E0B",
                    marker="*",
                    edgecolors="white",
                    lw=1.4,
                    ax=ax360,
                    zorder=5,
                    label=f"Tireur ({srow['player.name']})",
                )
                ax360.legend(
                    facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC", loc="upper left", fontsize=8
                )
                ax360.set_title(
                    f"StatsBomb 360 — {int(srow['minute'])}' {srow['player.name']} ({srow['team.name']})",
                    fontsize=12,
                    color="#F8FAFC",
                )
                st.pyplot(f360)
                plt.close(f360)

                c360_1, c360_2, c360_3, c360_4 = st.columns(4)
                xg_360_v = srow.get("custom_xg")
                xg_base_v = srow.get("xg_sans_360")
                delta_str = f"{xg_360_v - xg_base_v:+.3f}" if (pd.notna(xg_360_v) and pd.notna(xg_base_v)) else None
                c360_1.metric("xG avec 360", f"{xg_360_v:.3f}" if pd.notna(xg_360_v) else "N/D", delta_str)
                c360_2.metric("xG sans 360", f"{xg_base_v:.3f}" if pd.notna(xg_base_v) else "N/D")
                c360_3.metric(
                    "Défenseurs (cône)",
                    f"{int(srow['defenders_in_cone'])}" if pd.notna(srow.get("defenders_in_cone")) else "N/D",
                )
                nd = srow.get("nearest_defender_dist")
                c360_4.metric("Défenseur proche", f"{nd:.1f} u" if pd.notna(nd) else "N/D")
                st.caption(
                    "Variables 360 calculées sur tous les défenseurs de champ enregistrés dans `freeze_frame` (hors gardien) ; le polygone `visible_area` est tracé à titre indicatif uniquement."
                )
            else:
                st.info(
                    "Aucune capture StatsBomb 360 disponible pour ce tir précis (traité par imputation médiane apprise sur l'entraînement)."
                )

    st.divider()
    st.subheader("Expected Threat (xT) — valeur offensive des zones")
    if xt_model is not None:
        st.caption(
            (
                f"Grille ajustée sur {len(xt_model['fit_match_ids'])} matchs d'entraînement uniquement. "
                if is_chronological
                else "Prototype descriptif ajusté sur le corpus disponible. "
            )
            + "Aucune validation prédictive indépendante du xT. "
            "La valeur ajoutée d'une passe ou conduite réussie est xT(arrivée) − xT(départ)."
        )
        xt_pitch = Pitch(pitch_type="statsbomb", pitch_color=DARK_PITCH_BG, line_color="#E2E8F0", line_zorder=2)
        xt_fig, xt_ax = xt_pitch.draw(figsize=(10, 6))
        xt_fig.patch.set_facecolor(DARK_PITCH_BG)
        mesh = xt_ax.pcolormesh(
            np.linspace(0, 120, xt_model["nx"] + 1),
            np.linspace(0, 80, xt_model["ny"] + 1),
            np.asarray(xt_model["values"]),
            cmap="inferno",
            shading="flat",
            alpha=0.92,
            zorder=1,
        )
        cb = xt_fig.colorbar(mesh, ax=xt_ax)
        cb.set_label("xT de la zone", color="#F8FAFC", fontsize=10)
        cb.ax.yaxis.set_tick_params(color="#CBD5E1")
        plt.setp(cb.ax.get_yticklabels(), color="#CBD5E1")
        cb.outline.set_edgecolor("#334155")
        xt_ax.set_title(
            f"Expected Threat — grille {xt_model['nx']} × {xt_model['ny']}", color="#F8FAFC", fontsize=12, pad=10
        )
        st.pyplot(xt_fig)
        plt.close(xt_fig)
        match_moves = score_xt_moves(prepare_xt_actions(events_df, xt_model["nx"], xt_model["ny"]), xt_model)
        player_xt = (
            match_moves.groupby(["player.name", "team.name"])
            .agg(actions_reussies=("xt_added", "size"), xT_net=("xt_added", "sum"))
            .reset_index()
            .sort_values("xT_net", ascending=False)
        )
        st.markdown("#### Contribution xT sur le match sélectionné")
        dataframe_full_width(player_xt.round(4), width="stretch")
        st.caption(
            "Sommes sur les actions réussies du match, sans normalisation par temps de jeu. "
            "Les valeurs négatives sont conservées ; aucune comparaison de niveau entre joueurs n'est validée."
        )
    else:
        cmd_xt = (
            "python -m scripts.evaluate_wc2022"
            if is_wc360
            else ("python -m scripts.evaluate_season" if is_season else "python -m scripts.train_xt")
        )
        st.info(f"Modèle xT absent ou différent du corpus courant : {cmd_xt}")

    st.divider()
    with st.expander("🧪 Simulateur Tactique Interactif « What-If » — Tir (xG + SHAP) & Passe (xT)", expanded=False):
        st.caption(
            "Simulez en temps réel toute configuration de tir ou de passe sur le référentiel normalisé StatsBomb 120 × 80. "
            "L'inférence peut s'exécuter localement en Python ou à travers le service REST FastAPI (`POST /predict/xg` et `POST /predict/xt`)."
        )
        whatif_backend = st.radio(
            "Mode d'exécution du simulateur :",
            [
                "Moteur Python local direct",
                "Client HTTP → API REST FastAPI (http://127.0.0.1:8000)",
            ],
            horizontal=True,
            key="whatif_backend_mode",
        )
        use_fastapi_client = whatif_backend.startswith("Client HTTP")
        api_token = (
            st.text_input("Token JWT de l'API", type="password", key="whatif_api_jwt") if use_fastapi_client else ""
        )
        api_headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}
        default_sim_model = "wc_2022_360" if is_wc360 else ("epl_2015_16" if is_season else "demo")
        active_xt_key = "wc_2022" if is_wc360 else ("epl_2015_16" if is_season else "demo")

        st.markdown("#### 1 · Simulation « What-If » d'un Tir (xG & Explication SHAP)")
        if xg_model is None:
            st.info(
                "Modèle xG local absent ou non vérifié pour ce corpus : activez un corpus vérifié pour lancer la simulation."
            )
        else:
            sim_model_choices = {
                "wc_2022_360": "Mondial 2022 · Logistique + 360 + Sigmoid",
            }
            if (ROOT / "models/wc_2022_xg_360_gbdt.joblib").is_file():
                sim_model_choices["wc_2022_360_gbdt"] = (
                    "Mondial 2022 · Gradient Boosting Monotone + 360 (Shapley Exact)"
                )
            sim_model_choices["epl_2015_16"] = "Premier League 2015/16 · Logistique + Sigmoid (380 matchs)"
            if (ROOT / "models/epl_2015_16_xg_gbdt.joblib").is_file():
                sim_model_choices["epl_2015_16_gbdt"] = (
                    "Premier League 2015/16 · Gradient Boosting Monotone (380 matchs)"
                )
            sim_model_choices["demo"] = "Échantillon LOMO · Logistique géométrique (10 matchs)"
            top_sim_c1, top_sim_c2 = st.columns([1.15, 1.0])
            preset_names = ["Personnalisé", *list(SHOT_PRESETS.keys())]
            chosen_preset = top_sim_c1.selectbox(
                "Scénario tactique prédéfini :",
                preset_names,
                index=1,
                key="whatif_shot_preset",
            )
            sim_model_keys = list(sim_model_choices.keys())
            active_model_key = top_sim_c2.selectbox(
                "Modèle xG interrogé :",
                sim_model_keys,
                index=sim_model_keys.index(default_sim_model) if default_sim_model in sim_model_keys else 0,
                format_func=lambda k: sim_model_choices[k],
                key=f"whatif_model_choice_{selected_corpus}",
            )
            sim_uses_360 = active_model_key in ("wc_2022_360", "wc_2022_360_gbdt")

            default_preset_cfg = SHOT_PRESETS[preset_names[1]]
            for _k, _v in [
                ("whatif_shot_x", float(default_preset_cfg["x"])),
                ("whatif_shot_y", float(default_preset_cfg["y"])),
                ("whatif_is_header", bool(default_preset_cfg["is_header"])),
                ("whatif_is_penalty", bool(default_preset_cfg["is_penalty"])),
                ("whatif_def_cone", int(default_preset_cfg["defenders_in_cone"])),
                ("whatif_near_dist", float(default_preset_cfg["nearest_defender_dist"])),
                ("whatif_opp_3m", int(default_preset_cfg["opponents_within_3m"])),
                ("whatif_gk_cone", bool(default_preset_cfg["gk_in_cone"])),
                ("whatif_gk_dist", float(default_preset_cfg["gk_dist_to_goal"])),
            ]:
                st.session_state.setdefault(_k, _v)

            if chosen_preset != "Personnalisé" and st.session_state.get("_last_whatif_preset") != chosen_preset:
                preset_cfg = SHOT_PRESETS[chosen_preset]
                st.session_state["whatif_shot_x"] = float(preset_cfg["x"])
                st.session_state["whatif_shot_y"] = float(preset_cfg["y"])
                st.session_state["whatif_is_header"] = bool(preset_cfg["is_header"])
                st.session_state["whatif_is_penalty"] = bool(preset_cfg["is_penalty"])
                st.session_state["whatif_def_cone"] = int(preset_cfg["defenders_in_cone"])
                st.session_state["whatif_near_dist"] = float(preset_cfg["nearest_defender_dist"])
                st.session_state["whatif_opp_3m"] = int(preset_cfg["opponents_within_3m"])
                st.session_state["whatif_gk_cone"] = bool(preset_cfg["gk_in_cone"])
                st.session_state["whatif_gk_dist"] = float(preset_cfg["gk_dist_to_goal"])
                st.session_state["_last_whatif_preset"] = chosen_preset
            elif chosen_preset == "Personnalisé":
                st.session_state["_last_whatif_preset"] = "Personnalisé"

            sim_c1, sim_c2, sim_c3, sim_c4 = st.columns([1.1, 1.1, 0.9, 0.9], vertical_alignment="bottom")
            sim_x = sim_c1.number_input(
                "Abscisse X (0–120)", min_value=0.0, max_value=120.0, step=0.5, key="whatif_shot_x"
            )
            sim_y = sim_c2.number_input(
                "Ordonnée Y (0–80)", min_value=0.0, max_value=80.0, step=0.5, key="whatif_shot_y"
            )
            sim_header = sim_c3.checkbox("Tir de la tête", key="whatif_is_header")
            sim_penalty = sim_c4.checkbox("Penalty (108, 40)", key="whatif_is_penalty")

            if sim_uses_360:
                st.caption("Contexte spatial StatsBomb 360 simulé (pression défensive et placement du gardien) :")
                p360_1, p360_2, p360_3, p360_4, p360_5 = st.columns(
                    [1.0, 1.05, 1.0, 1.05, 1.1], vertical_alignment="bottom"
                )
                sim_def_cone = int(
                    p360_1.number_input("Déf. dans cône", min_value=0, max_value=10, step=1, key="whatif_def_cone")
                )
                sim_near_dist = float(
                    p360_2.number_input(
                        "Plus proche déf. (u)", min_value=0.1, max_value=60.0, step=0.2, key="whatif_near_dist"
                    )
                )
                sim_opp_3m = int(
                    p360_3.number_input("Défenseurs ≤ 3 u", min_value=0, max_value=10, step=1, key="whatif_opp_3m")
                )
                sim_gk_dist = float(
                    p360_4.number_input(
                        "Dist. gardien (u)", min_value=0.0, max_value=40.0, step=0.2, key="whatif_gk_dist"
                    )
                )
                sim_gk_cone = bool(p360_5.checkbox("Gardien au cône", key="whatif_gk_cone"))
            else:
                sim_def_cone, sim_near_dist, sim_opp_3m, sim_gk_cone, sim_gk_dist = None, None, None, None, None
                st.caption(
                    "Ce modèle évalue les 4 variables géométriques ; sélectionnez « Mondial 2022 · Logistique + 360 » ci-dessus pour inclure la pression défensive 360."
                )

            shot_payload = {
                "x": float(sim_x),
                "y": float(sim_y),
                "is_header": bool(sim_header),
                "is_penalty": bool(sim_penalty),
                "model_key": active_model_key,
                "defenders_in_cone": sim_def_cone,
                "nearest_defender_dist": sim_near_dist,
                "opponents_within_3m": sim_opp_3m,
                "gk_in_cone": sim_gk_cone,
                "gk_dist_to_goal": sim_gk_dist,
            }

            sim_shot_result = None
            sim_api_trace = None
            try:
                if use_fastapi_client:
                    try:
                        resp = requests.post(
                            "http://127.0.0.1:8000/predict/xg", json=shot_payload, headers=api_headers, timeout=2.5
                        )
                        if resp.status_code == 200:
                            sim_shot_result = resp.json()
                            sim_api_trace = {
                                "endpoint": "POST http://127.0.0.1:8000/predict/xg",
                                "status_code": 200,
                                "request": shot_payload,
                            }
                        else:
                            detail = resp.json().get("detail", resp.text)
                            st.warning(f"Réponse HTTP {resp.status_code} de l'API FastAPI : {detail}")
                    except requests.RequestException:
                        st.warning(
                            "Service FastAPI non démarré sur `http://127.0.0.1:8000` (exécutez `Lancer_API_FastAPI.cmd` pour activer le mode Client–Serveur). "
                            "Bascule automatique sur le moteur Python local."
                        )
                        sim_shot_result = simulate_shot_xg(**shot_payload)
                else:
                    sim_shot_result = simulate_shot_xg(**shot_payload)
            except ValueError as exc:
                st.warning(f"Validation métier : {exc}")

            if sim_shot_result is not None:
                wk1, wk2, wk3, wk4 = st.columns(4)
                wk1.metric("xG simulé", f"{sim_shot_result['xg_probability']:.1%}")
                wk2.metric("Distance au but", f"{sim_shot_result['distance_to_goal']:.1f} u")
                wk3.metric("Angle d'ouverture", f"{sim_shot_result['shot_angle_deg']:.1f}°")
                if sim_shot_result.get("xg_without_360") is not None:
                    wk4.metric(
                        "xG sans 360",
                        f"{sim_shot_result['xg_without_360']:.1%}",
                        f"{sim_shot_result['delta_360']:+.1%} avec 360",
                    )
                else:
                    wk4.metric("Référence train (SHAP)", f"{sim_shot_result['baseline_probability']:.1%}")

                if sim_api_trace is not None:
                    st.success(
                        f"Réponse reçue en direct via `{sim_api_trace['endpoint']}` (HTTP `{sim_api_trace['status_code']} OK`)."
                    )

                for m_note in sim_shot_result.get("methodological_notes") or []:
                    st.info(m_note)

                sim_factors_df = pd.DataFrame(sim_shot_result["shap_factors"])
                if not sim_factors_df.empty:
                    sim_factors_df["Sens"] = np.where(
                        sim_factors_df["shap_log_odds"] >= 0,
                        "Augmente le xG (log-odds)",
                        "Diminue le xG (log-odds)",
                    )
                    sim_plot = sim_factors_df.sort_values("shap_log_odds", ascending=True).rename(
                        columns={"label": "Variable", "shap_log_odds": "Contribution SHAP (log-odds)"}
                    )
                    st.bar_chart(
                        sim_plot,
                        x="Variable",
                        y="Contribution SHAP (log-odds)",
                        color="Sens",
                        horizontal=True,
                        sort=False,
                        height=min(420, max(280, 34 * len(sim_plot))),
                    )
                    pos_txt = ", ".join(sim_shot_result["positive_factors"]) or "aucun facteur positif"
                    neg_txt = ", ".join(sim_shot_result["negative_factors"]) or "aucun facteur négatif"
                    st.caption(f"**Facteurs favorables :** {pos_txt}  \n**Facteurs pénalisants :** {neg_txt}")

                if st.checkbox(
                    "Afficher le cône de tir simulé sur demi-terrain (120×80)", value=False, key="whatif_show_pitch"
                ):
                    from matplotlib.patches import Polygon as MplPolygon

                    p_sim = Pitch(
                        pitch_type="statsbomb",
                        pitch_color=DARK_PITCH_BG,
                        line_color="#94A3B8",
                        goal_type="box",
                        half=True,
                    )
                    f_sim, ax_sim = p_sim.draw(figsize=(6.5, 4.5))
                    f_sim.patch.set_facecolor(DARK_PITCH_BG)
                    ax_sim.add_patch(
                        MplPolygon(
                            [(sim_x, sim_y), (120.0, 36.0), (120.0, 44.0)],
                            closed=True,
                            facecolor="#eab308",
                            edgecolor="#eab308",
                            alpha=0.18,
                            linewidth=1.2,
                            zorder=2,
                        )
                    )
                    p_sim.scatter(
                        [sim_x],
                        [sim_y],
                        s=sim_shot_result["xg_probability"] * 850 + 140,
                        c="#f97316",
                        marker="*",
                        edgecolors="white",
                        linewidth=1.4,
                        ax=ax_sim,
                        zorder=4,
                    )
                    ax_sim.set_title(
                        f"Tir simulé ({sim_x:.1f}, {sim_y:.1f}) → xG = {sim_shot_result['xg_probability']:.1%}",
                        color="white",
                        fontsize=10.5,
                    )
                    st.pyplot(f_sim)
                    plt.close(f_sim)

        st.markdown("#### 2 · Simulation « What-If » d'une Passe ou Conduite (Expected Threat xT)")
        if xt_model is None:
            st.info("Grille xT indisponible pour ce corpus.")
        else:
            mx1, mx2, mx3, mx4, mx5 = st.columns(5)
            move_kind = mx1.selectbox("Action :", ["Pass", "Carry"], key="whatif_move_type")
            m_sx = float(
                mx2.number_input("Départ X :", min_value=0.0, max_value=120.0, value=72.0, step=1.0, key="whatif_m_sx")
            )
            m_sy = float(
                mx3.number_input("Départ Y :", min_value=0.0, max_value=80.0, value=24.0, step=1.0, key="whatif_m_sy")
            )
            m_ex = float(
                mx4.number_input(
                    "Arrivée X :", min_value=0.0, max_value=120.0, value=104.0, step=1.0, key="whatif_m_ex"
                )
            )
            m_ey = float(
                mx5.number_input("Arrivée Y :", min_value=0.0, max_value=80.0, value=38.0, step=1.0, key="whatif_m_ey")
            )

            move_payload = {
                "start_x": m_sx,
                "start_y": m_sy,
                "end_x": m_ex,
                "end_y": m_ey,
                "action_type": move_kind,
                "corpus_key": active_xt_key,
            }
            sim_xt_result = None
            try:
                if use_fastapi_client:
                    try:
                        resp_xt = requests.post(
                            "http://127.0.0.1:8000/predict/xt", json=move_payload, headers=api_headers, timeout=2.5
                        )
                        if resp_xt.status_code == 200:
                            sim_xt_result = resp_xt.json()
                        else:
                            st.warning(
                                f"API FastAPI (/predict/xt) HTTP {resp_xt.status_code} : {resp_xt.json().get('detail', resp_xt.text)}"
                            )
                    except requests.RequestException:
                        sim_xt_result = simulate_move_xt(**move_payload)
                else:
                    sim_xt_result = simulate_move_xt(**move_payload)
            except ValueError as exc:
                st.warning(f"Action xT non valide : {exc}")

            if sim_xt_result is not None:
                xk1, xk2, xk3, xk4 = st.columns(4)
                xk1.metric("xT zone départ", f"{sim_xt_result['xt_start']:.4f}")
                xk2.metric("xT zone arrivée", f"{sim_xt_result['xt_end']:.4f}")
                xk3.metric("Valeur ajoutée ΔxT", f"{sim_xt_result['xt_added']:+.4f}")
                xk4.metric("Gain vers le but", f"{sim_xt_result['goal_progression']:+.1f} u")
                st.caption(f"**Lecture tactique :** {sim_xt_result['interpretation']}")

    with st.expander(
        "🔗 Pont Inter-Bases (Entity Resolution) — Joueurs de ce match reliés au Scouting Wyscout Per-90",
        expanded=False,
    ):
        st.caption(
            "Résolution multi-sources (normalisation NFKD sans accents + patronymes composés + dictionnaire canonique) "
            "reliant automatiquement les acteurs du match StatsBomb sélectionné à leur fiche saisonnière Wyscout (Minutes Officielles, Per-90 & 7 Rôles Tactiques)."
        )
        match_actors = (
            events_df["player.name"].dropna().astype(str).unique().tolist()
            if "player.name" in events_df.columns
            else []
        )
        bridged_players = resolve_statsbomb_players_to_wyscout(match_actors)
        if bridged_players:
            bridge_df = pd.DataFrame(bridged_players)
            dataframe_full_width(
                bridge_df[
                    [
                        "statsbomb_name",
                        "wyscout_name",
                        "competition",
                        "clubs_2017_18",
                        "tactical_role",
                        "official_minutes",
                        "passes_per90",
                        "progressive_passes_per90",
                        "shots_per90",
                    ]
                ].rename(
                    columns={
                        "statsbomb_name": "Acteur StatsBomb (match)",
                        "wyscout_name": "Profil Wyscout",
                        "competition": "Ligue 17/18",
                        "clubs_2017_18": "Club(s)",
                        "tactical_role": "Rôle Tactique (7 archétypes)",
                        "official_minutes": "Min. officielles",
                        "passes_per90": "Passes / 90",
                        "progressive_passes_per90": "Passes prog. / 90",
                        "shots_per90": "Tirs / 90",
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            br_c1, br_c2 = st.columns([2.4, 1.1], vertical_alignment="bottom")
            bridge_map = {
                f"{b['statsbomb_name']} → {b['wyscout_name']} ({b['competition']} · {b['tactical_role']})": b
                for b in bridged_players
            }
            chosen_bridge_lbl = br_c1.selectbox(
                "Sélectionner un acteur relié pour charger son Radar Per-90 dans 04 · Joueurs :",
                list(bridge_map.keys()),
                key=f"entity_bridge_sel_{selected_corpus}_{int(match_id)}",
            )
            if br_c2.button(
                "🎯 Charger dans 04 · Joueurs",
                key=f"entity_bridge_jump_{selected_corpus}_{int(match_id)}",
                width="stretch",
            ):
                b_sel = bridge_map[chosen_bridge_lbl]
                st.session_state["profile_league"] = b_sel["competition"]
                st.session_state["profile_target"] = b_sel["profile_id"]
                st.success(
                    f"Profil **{b_sel['wyscout_name']}** ({b_sel['tactical_role']}) présélectionné — ouvrez l'onglet **04 · Joueurs** pour consulter son Radar Centiles Per-90."
                )
        else:
            st.info(
                "Aucun acteur de ce match n'a disputé ≥ 450 minutes officielles dans les 5 grands championnats européens Wyscout 2017/18."
            )

# ==============================================================================
# TAB 3 : MODULE 3 - ANALYSE SPATIALE & TRACKING METRICA
# ==============================================================================
with tab_spatial:
    st.subheader("Module 3 : Analyse Spatiale, Formations & Autopsie Tactique")
    render_match_center_scoreboard(fixture, extra_pills=sb_pills)

    subtab1, subtab2 = st.tabs(
        ["🕸️ Réseau de Passes (Pass Network)", "📍 Tracking & Pitch Control (Metrica 25 FPS & SkillCorner 10 FPS)"]
    )

    with subtab1:
        network_weight = st.selectbox(
            "Pondération du réseau :", ["Volume de passes", "xT positif cumulé"], key="network_weight"
        )
        st.markdown("#### Réseau de passes réussies")
        team_options = sorted([t for t in events_df["team.name"].dropna().unique()])
        chosen_team = st.selectbox("Choisir une équipe :", team_options)

        passes = events_df[(events_df["type.name"] == "Pass") & (events_df["team.name"] == chosen_team)]
        valid_passes = passes[
            passes.get("pass.outcome.name", pd.Series(index=passes.index, dtype=object)).isna()
        ].copy()
        valid_passes["positive_xt"] = 0.0
        if xt_model is not None:
            xt_passes = score_xt_moves(prepare_xt_actions(events_df, xt_model["nx"], xt_model["ny"]), xt_model)
            gains = xt_passes.loc[xt_passes["type.name"].eq("Pass")].set_index("id")["xt_added"].clip(lower=0)
            valid_passes["positive_xt"] = valid_passes["id"].map(gains).fillna(0)
        elif network_weight == "xT positif cumulé":
            st.info("xT indisponible : le réseau reste affiché par volume.")

        if len(valid_passes) > 20 and "pass.recipient.name" in valid_passes.columns:
            player_locs = valid_passes.groupby("player.name")[["x", "y"]].mean().reset_index()
            player_counts = valid_passes["player.name"].value_counts().to_dict()
            player_locs["count"] = player_locs["player.name"].map(player_counts)

            pair_passes = (
                valid_passes.groupby(["player.name", "pass.recipient.name"])
                .agg(pass_count=("id", "size"), positive_xt=("positive_xt", "sum"))
                .reset_index()
            )
            weight_column = (
                "positive_xt" if network_weight == "xT positif cumulé" and xt_model is not None else "pass_count"
            )
            pair_passes = pair_passes[pair_passes["pass_count"] >= 3]

            pair_passes = pair_passes.merge(player_locs[["player.name", "x", "y"]], on="player.name")
            pair_passes = pair_passes.merge(
                player_locs[["player.name", "x", "y"]],
                left_on="pass.recipient.name",
                right_on="player.name",
                suffixes=("_start", "_end"),
            )

            pitch = Pitch(pitch_type="statsbomb", pitch_color=DARK_PITCH_BG, line_color="#94A3B8")
            fig, ax = pitch.draw(figsize=(10, 6.5))
            fig.patch.set_facecolor(DARK_PITCH_BG)

            for _, row in pair_passes.iterrows():
                if row[weight_column] <= 0:
                    continue
                pitch.lines(
                    row["x_start"],
                    row["y_start"],
                    row["x_end"],
                    row["y_end"],
                    lw=(0.5 + 7 * row[weight_column] / max(pair_passes[weight_column].max(), 1e-9)),
                    color="#38bdf8",
                    alpha=0.6,
                    ax=ax,
                )
            pitch.scatter(
                player_locs["x"],
                player_locs["y"],
                s=player_locs["count"] * 10 + 80,
                c="#f97316",
                edgecolors="#ffffff",
                lw=1.5,
                ax=ax,
                zorder=4,
            )
            pn_boxes: list[tuple[float, float, float, float]] = [
                (float(r["x"]) - 2.0, float(r["y"]) - 2.0, float(r["x"]) + 2.0, float(r["y"]) + 2.0)
                for _, r in player_locs.iterrows()
            ]
            for _, row in player_locs.sort_values("count", ascending=False).iterrows():
                name_short = player_label(row["player.name"])
                lx, ly = _place_pitch_label(
                    float(row["x"]),
                    float(row["y"]),
                    name_short,
                    pn_boxes,
                    candidate_offsets=[
                        (0.0, -3.6),
                        (0.0, 3.6),
                        (4.8, -2.6),
                        (-4.8, -2.6),
                        (4.8, 2.6),
                        (-4.8, 2.6),
                        (0.0, -6.6),
                        (0.0, 6.6),
                        (7.5, 0.0),
                        (-7.5, 0.0),
                    ],
                    char_width=1.02,
                    line_height=3.0,
                )
                ax.text(
                    lx,
                    ly,
                    name_short,
                    color="white",
                    fontsize=7.8,
                    ha="center",
                    va="center",
                    weight="bold",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="#0f172a", alpha=0.76, edgecolor="none"),
                    zorder=5,
                )

            ax.set_title(f"Pass Network : {chosen_team}", fontsize=13, color="white", pad=12)
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                f"Pondération : {network_weight if xt_model is not None else 'Volume de passes'}. "
                "Liens avec au moins trois passes. En mode xT, seule la somme des gains positifs détermine l'épaisseur ; "
                "le tableau des joueurs conserve les contributions signées."
            )
            st.caption(
                "Lecture : un point représente un joueur. Sa position est la moyenne des départs de ses passes réussies. "
                "Un point plus grand indique davantage de passes réussies. Ce dessin n'est pas une formation fixe."
            )
            with st.expander("Voir les noms complets des joueurs du réseau"):
                names = player_locs[["player.name", "count"]].copy()
                names.insert(0, "Nom sur le terrain", names["player.name"].map(player_label))
                dataframe_full_width(
                    names.rename(columns={"player.name": "Nom complet", "count": "Passes réussies"}),
                    hide_index=True,
                    width="stretch",
                )
        else:
            st.info("Nombre de passes insuffisant pour tracer le réseau.")

    with subtab2:
        st.markdown("#### Tracking Multi-Sources (120 × 80), Pitch Control Dynamique & Menace Off-Ball (EPV)")
        st.caption(
            "Projection standardisée **120 × 80** unifiant **Metrica Sports (25 FPS)** et **SkillCorner Open Data (20 matchs Broadcast 10 FPS)** "
            "avec vitesses instantanées $(v_x, v_y)$, **Pitch Control Dynamique** (temps d'interception Spearman) et **EPV Contextuel (`xT × Pitch Control`)**."
        )

        sc_catalog = get_skillcorner_catalog_safe(str(SKILLCORNER_DATA_ROOT))
        track_src_options = ["Metrica Sports · 25 FPS (2 matchs CSV)"]
        if not sc_catalog.empty:
            track_src_options.append(f"SkillCorner Open Data · 10 FPS ({len(sc_catalog)} matchs Broadcast)")

        ts_col1, ts_col2 = st.columns([1.15, 1.35])
        tracking_source = ts_col1.radio(
            "Source de Tracking :",
            track_src_options,
            key="tactical_tracking_source",
        )
        spatial_model_mode = ts_col2.radio(
            "Modèle Spatial :",
            [
                "Voronoï Géométrique Statique",
                "Pitch Control Dynamique (Vitesses km/h & Temps d'Interception)",
                "Menace Contextuelle Off-Ball EPV (xT × Pitch Control)",
            ],
            key="tactical_spatial_model_mode",
        )

        is_skillcorner_src = tracking_source.startswith("SkillCorner")
        home_team_lbl = "Équipe Domicile"
        away_team_lbl = "Équipe Extérieure"
        track_title_str = ""

        try:
            if not is_skillcorner_src:
                tracking_games = available_metrica_games()
                if not tracking_games:
                    raise FileNotFoundError("Aucun match Metrica local disponible")
                tracking_game = st.selectbox("Match Metrica (indépendant du match StatsBomb) :", tracking_games)
                frame_slider = st.slider(
                    "Sélectionner la Frame temporelle (1 frame = 0.04s) :", min_value=1, max_value=300, value=50, step=5
                )
                if spatial_model_mode == "Voronoï Géométrique Statique":
                    home_df, away_df, ball_coord = load_metrica_frame(game_id=tracking_game, frame_idx=frame_slider)
                else:
                    home_df, away_df, ball_coord = load_metrica_frame_with_velocities(
                        game_id=tracking_game, frame_idx=frame_slider
                    )
                track_title_str = f"Metrica Tracking Sample Game {tracking_game} — Frame {frame_slider} (t = {frame_slider*0.04:.2f}s)"
            else:
                sc_map = {str(r.label): int(r.match_id) for r in sc_catalog.itertuples(index=False)}
                sc_c1, sc_c2, sc_c3 = st.columns([1.8, 0.7, 1.0])
                sc_lbl = sc_c1.selectbox(
                    "Match SkillCorner A-League (10 FPS Broadcast) :", list(sc_map.keys()), key="sc_unified_match"
                )
                sc_period = int(sc_c2.selectbox("Période :", [1, 2], key="sc_unified_period"))
                sc_req_frame = int(
                    sc_c3.number_input(
                        "Frame SkillCorner (10 FPS) :",
                        min_value=1,
                        max_value=65000,
                        value=1800,
                        step=25,
                        key="sc_unified_frame",
                    )
                )
                sc_bundle = load_skillcorner_120x80_frame(
                    match_id=sc_map[sc_lbl],
                    requested_frame=sc_req_frame,
                    period_number=sc_period,
                )
                home_df = sc_bundle["home_df"]
                away_df = sc_bundle["away_df"]
                ball_coord = sc_bundle["ball_xy"]
                home_team_lbl = sc_bundle["home_name"]
                away_team_lbl = sc_bundle["away_name"]
                track_title_str = f"SkillCorner 10 FPS · {home_team_lbl} vs {away_team_lbl} — Frame #{sc_bundle['actual_frame']} ({sc_bundle['timestamp']})"

            show_voronoi = st.checkbox("Afficher le contrôle géométrique (Voronoï)", value=True, key="show_voronoi")
            p_track = Pitch(pitch_type="statsbomb", pitch_color=DARK_PITCH_BG, line_color="#94A3B8")
            fig_track, ax_track = p_track.draw(figsize=(10, 6.5))
            fig_track.patch.set_facecolor(DARK_PITCH_BG)

            if spatial_model_mode == "Voronoï Géométrique Statique":
                if show_voronoi and not home_df.empty and not away_df.empty:
                    from matplotlib.patches import Polygon

                    tracking_players = pd.concat([home_df, away_df], ignore_index=True)
                    cells = bounded_voronoi(tracking_players[["x", "y"]].to_numpy())
                    areas = {"Home": 0.0, "Away": 0.0}
                    for (_, player), cell in zip(tracking_players.iterrows(), cells):
                        areas[player["team"]] += cell["area"]
                        if cell["polygon"]:
                            color = "#3b82f6" if player["team"] == "Home" else "#ef4444"
                            ax_track.add_patch(
                                Polygon(
                                    cell["polygon"],
                                    closed=True,
                                    facecolor=color,
                                    edgecolor="white",
                                    linewidth=0.5,
                                    alpha=0.23,
                                    zorder=0.5,
                                )
                            )
                    area_home, area_away = st.columns(2)
                    area_home.metric("Espace géométrique domicile", f"{100 * areas['Home'] / 9600:.1f} %")
                    area_away.metric("Espace géométrique extérieur", f"{100 * areas['Away'] / 9600:.1f} %")
                    st.caption(
                        "Chaque zone appartient au joueur le plus proche dans ce référentiel. "
                        "Il s'agit d'une occupation géométrique instantanée, sans vitesse ni probabilité d'interception."
                    )
            elif not home_df.empty and not away_df.empty:
                pc_res = dynamic_pitch_control(
                    home_df[["x", "y"]].to_numpy(),
                    home_df[["vx", "vy"]].to_numpy() if "vx" in home_df.columns else None,
                    away_df[["x", "y"]].to_numpy(),
                    away_df[["vx", "vy"]].to_numpy() if "vx" in away_df.columns else None,
                )
                if spatial_model_mode.startswith("Pitch Control"):
                    mesh_pc = ax_track.pcolormesh(
                        pc_res["x_edges"],
                        pc_res["y_edges"],
                        1.0 - pc_res["home_prob_grid"],
                        cmap="coolwarm",
                        vmin=0.0,
                        vmax=1.0,
                        alpha=0.40,
                        shading="flat",
                        zorder=0.8,
                    )
                    cb_pc = fig_track.colorbar(mesh_pc, ax=ax_track, fraction=0.03, pad=0.02)
                    cb_pc.set_label(
                        f"Probabilité de contrôle (0 = {home_team_lbl} · 1 = {away_team_lbl})",
                        color="#F8FAFC",
                        fontsize=8.5,
                    )
                    cb_pc.ax.yaxis.set_tick_params(color="#CBD5E1")
                    plt.setp(cb_pc.ax.get_yticklabels(), color="#CBD5E1", fontsize=8)
                    pc_k1, pc_k2, pc_k3 = st.columns(3)
                    pc_k1.metric(f"Pitch Control Dynamique — {home_team_lbl}", f"{pc_res['home_control_pct']:.1f} %")
                    pc_k2.metric(f"Pitch Control Dynamique — {away_team_lbl}", f"{pc_res['away_control_pct']:.1f} %")
                    max_sp = max(
                        float(home_df["speed_kmh"].max()) if "speed_kmh" in home_df.columns else 0.0,
                        float(away_df["speed_kmh"].max()) if "speed_kmh" in away_df.columns else 0.0,
                    )
                    pc_k3.metric("Pic vitesse instantanée", f"{max_sp:.1f} km/h")
                    st.caption(
                        "Modèle physique Spearman : inertie de réaction $\\tau = 0,55\\text{ s}$ le long du vecteur vitesse $(v_x, v_y)$, "
                        "sprint isotrope $v_{\\max} = 8,2\\text{ m/s}$ en mètres UEFA ($105\\times 68\\text{ m}$) et renforcement coopératif log-sum-exp."
                    )
                else:
                    att_side = st.radio(
                        "Équipe attaquante évaluée (EPV = xT × Pitch Control) :",
                        [f"{home_team_lbl} (attaque → droite)", f"{away_team_lbl} (attaque ← gauche)"],
                        horizontal=True,
                        key="epv_attacking_team_side",
                    )
                    home_attacks = att_side.startswith(home_team_lbl)
                    xt_grid_for_epv = (
                        np.asarray(xt_model["values"], dtype=float)
                        if xt_model is not None
                        else np.linspace(0.005, 0.25, 12)[None, :].repeat(8, axis=0)
                    )
                    epv_res = compute_contextual_epv(
                        xt_grid_for_epv,
                        pc_res["home_prob_grid"] if home_attacks else pc_res["away_prob_grid"],
                        attack_right=home_attacks,
                    )
                    mesh_epv = ax_track.pcolormesh(
                        pc_res["x_edges"],
                        pc_res["y_edges"],
                        epv_res["epv_grid"],
                        cmap="inferno",
                        alpha=0.68,
                        shading="flat",
                        zorder=0.8,
                    )
                    cb_epv = fig_track.colorbar(mesh_epv, ax=ax_track, fraction=0.03, pad=0.02)
                    cb_epv.set_label(
                        "Menace Contextuelle Off-Ball EPV (xT × P_contrôle)", color="#F8FAFC", fontsize=8.5
                    )
                    cb_epv.ax.yaxis.set_tick_params(color="#CBD5E1")
                    plt.setp(cb_epv.ax.get_yticklabels(), color="#CBD5E1", fontsize=8)
                    opt_x, opt_y = epv_res["optimal_pocket_xy"]
                    p_track.scatter(
                        [opt_x],
                        [opt_y],
                        s=320,
                        c="#00E59B",
                        marker="*",
                        edgecolors="#FFFFFF",
                        lw=1.6,
                        ax=ax_track,
                        zorder=8,
                        label=f"Poche EPV optimale ({opt_x:.1f}, {opt_y:.1f})",
                    )
                    ek1, ek2, ek3 = st.columns(3)
                    ek1.metric("Pic EPV Off-Ball", f"{epv_res['peak_epv']:.4f}")
                    ek2.metric("EPV Moyen Terrain", f"{epv_res['mean_epv']:.5f}")
                    ek3.metric("Poche d'espace optimale", f"({opt_x:.1f}, {opt_y:.1f})")
                    st.caption(
                        "L'**EPV Contextuel** croise la grille Markov `xT(x, y)` avec la probabilité physique `PitchControl(x, y)` : "
                        "l'étoile émeraude ★ localise l'espace dangereux réellement contrôlé par l'attaque."
                    )

                # Velocity vectors (vx, vy) on pitch
                for df_v, q_color in ((home_df, "#93C5FD"), (away_df, "#FCA5A5")):
                    if "vx" in df_v.columns and "speed_kmh" in df_v.columns:
                        moving = df_v.loc[df_v["speed_kmh"] >= 3.5]
                        if not moving.empty:
                            ax_track.quiver(
                                moving["x"].to_numpy(),
                                moving["y"].to_numpy(),
                                moving["vx"].to_numpy() * 0.65,
                                moving["vy"].to_numpy() * 0.65,
                                angles="xy",
                                scale_units="xy",
                                scale=1.0,
                                color=q_color,
                                width=0.0042,
                                zorder=4.4,
                            )

            mt_boxes: list[tuple[float, float, float, float]] = [(0.0, 0.0, 32.0, 20.0)]
            if np.isfinite(ball_coord).all():
                mt_boxes.append(
                    (
                        float(ball_coord[0]) - 2.2,
                        float(ball_coord[1]) - 2.2,
                        float(ball_coord[0]) + 2.2,
                        float(ball_coord[1]) + 2.2,
                    )
                )
            for _, r in pd.concat([home_df, away_df], ignore_index=True).iterrows():
                mt_boxes.append((float(r["x"]) - 1.6, float(r["y"]) - 1.6, float(r["x"]) + 1.6, float(r["y"]) + 1.6))

            # Équipe Home (Bleu)
            if not home_df.empty:
                p_track.scatter(
                    home_df["x"],
                    home_df["y"],
                    s=180,
                    c="#3b82f6",
                    edgecolors="#ffffff",
                    lw=1.5,
                    ax=ax_track,
                    zorder=5,
                    label=home_team_lbl,
                )
                for _, r in home_df.iterrows():
                    raw_p = str(r["player"])
                    num_txt = raw_p.replace("Player", "") if raw_p.startswith("Player") else player_label(raw_p)[:10]
                    lx, ly = _place_pitch_label(
                        float(r["x"]),
                        float(r["y"]),
                        num_txt,
                        mt_boxes,
                        candidate_offsets=[
                            (0.0, -3.1),
                            (0.0, 3.1),
                            (3.2, -1.8),
                            (-3.2, -1.8),
                            (3.2, 1.8),
                            (-3.2, 1.8),
                            (0.0, -5.6),
                            (0.0, 5.6),
                        ],
                        char_width=0.92,
                        line_height=2.7,
                    )
                    ax_track.text(
                        lx,
                        ly,
                        num_txt,
                        color="#e0f2fe",
                        fontsize=7.6,
                        weight="bold",
                        ha="center",
                        va="center",
                        zorder=6,
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="#0f172a", alpha=0.72, edgecolor="none"),
                    )

            # Équipe Away (Rouge)
            if not away_df.empty:
                p_track.scatter(
                    away_df["x"],
                    away_df["y"],
                    s=180,
                    c="#ef4444",
                    edgecolors="#ffffff",
                    lw=1.5,
                    ax=ax_track,
                    zorder=5,
                    label=away_team_lbl,
                )
                for _, r in away_df.iterrows():
                    raw_p = str(r["player"])
                    num_txt = raw_p.replace("Player", "") if raw_p.startswith("Player") else player_label(raw_p)[:10]
                    lx, ly = _place_pitch_label(
                        float(r["x"]),
                        float(r["y"]),
                        num_txt,
                        mt_boxes,
                        candidate_offsets=[
                            (0.0, 3.1),
                            (0.0, -3.1),
                            (3.2, 1.8),
                            (-3.2, 1.8),
                            (3.2, -1.8),
                            (-3.2, -1.8),
                            (0.0, 5.6),
                            (0.0, -5.6),
                        ],
                        char_width=0.92,
                        line_height=2.7,
                    )
                    ax_track.text(
                        lx,
                        ly,
                        num_txt,
                        color="#fee2e2",
                        fontsize=7.6,
                        weight="bold",
                        ha="center",
                        va="center",
                        zorder=6,
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="#0f172a", alpha=0.72, edgecolor="none"),
                    )

            # Ballon
            if np.isfinite(ball_coord).all():
                p_track.scatter(
                    [ball_coord[0]],
                    [ball_coord[1]],
                    s=130,
                    c="#facc15",
                    marker="o",
                    edgecolors="#000000",
                    lw=1.5,
                    ax=ax_track,
                    zorder=7,
                    label="Ballon",
                )
            else:
                st.caption("Position du ballon non disponible pour cette frame.")

            ax_track.legend(
                facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC", loc="upper left", fontsize=8.5
            )
            ax_track.set_title(track_title_str, fontsize=12.5, color="#F8FAFC", pad=12)
            st.pyplot(fig_track)
            plt.close(fig_track)
        except FileNotFoundError as e:
            st.info(f"Tracking optionnel indisponible : {e}")
        except Exception as e:
            st.error(f"Erreur de lecture du tracking : {e}")

        st.info(
            "🎬 **Analyse vidéo broadcast personnalisée :** "
            "activez **« Ouvrir le Studio Vidéo (Broadcast IA) »** dans la barre latérale gauche "
            "pour projeter un extrait `.mp4` en radar 2D animé 120×80 avec Voronoï et inférence xG 360 + SHAP."
        )

    # --------------------------------------------------------------------------
    # OPTION 2 : FORMATIONS (STARTING XI & TACTICAL SHIFTS) + AUTOPSIE DES BUTS
    # --------------------------------------------------------------------------
    ts_autopsy_path = DATA_ROOT / "three-sixty" / f"{match_id}.json"
    ts_autopsy_stamp = ts_autopsy_path.stat().st_mtime_ns if (is_wc360 and ts_autopsy_path.exists()) else None
    tactical_formations, goal_autopsies = get_match_tactical_autopsy(
        int(match_id), ev_stamp, ts_autopsy_stamp, str(DATA_ROOT), is_wc360
    )

    st.divider()
    st.markdown("### 🧩 Schémas Tactiques — Starting XI & Changements de Système (`Tactical Shift`)")
    st.caption(
        f"Match analysé : **{selected_label}**. Formations extraites directement des événements StatsBomb `Starting XI` et `Tactical Shift`."
    )
    if tactical_formations["snapshots"]:
        form_left, form_right = st.columns([1.25, 1.0])
        with form_left:
            snap_options = {
                f"{s['clock']} · {s['team']} — {s['formation']} ({s['change_summary']})": idx_f
                for idx_f, s in enumerate(tactical_formations["snapshots"])
            }
            chosen_snap_lbl = st.selectbox(
                "Sélectionner un schéma tactique à afficher sur le terrain :",
                list(snap_options.keys()),
                key=f"formation_snap_{selected_corpus}_{int(match_id)}",
            )
            chosen_snap = tactical_formations["snapshots"][snap_options[chosen_snap_lbl]]
            team_idx = (
                tactical_formations["teams"].index(chosen_snap["team"])
                if chosen_snap["team"] in tactical_formations["teams"]
                else 0
            )
            accent = "#38bdf8" if team_idx == 0 else "#10b981"
            fig_form = plot_formation_pitch(chosen_snap, accent_color=accent)
            st.pyplot(fig_form)
            plt.close(fig_form)
        with form_right:
            st.markdown("#### Chronologie des formations du match")
            shifts_df = pd.DataFrame(
                [
                    {
                        "Chrono": s["clock"],
                        "Équipe": s["team"],
                        "Système": s["formation"],
                        "Évolution": s["change_summary"],
                    }
                    for s in tactical_formations["snapshots"]
                ]
            )
            dataframe_full_width(shifts_df, hide_index=True, width="stretch")
            n_shifts = sum(1 for s in tactical_formations["snapshots"] if s["event_type"] == "Tactical Shift")
            n_shape_changes = sum(
                1 for s in tactical_formations["snapshots"] if s["change_kind"] == "Changement de système"
            )
            st.caption(
                f"**{n_shifts}** réorganisation(s) tactique(s) enregistrée(s) en cours de match, "
                f"dont **{n_shape_changes}** changement(s) explicite(s) de système."
            )
    else:
        st.info("Aucun événement `Starting XI` ou `Tactical Shift` trouvé pour ce match.")

    st.divider()
    st.markdown("### 🔬 Autopsie Tactique des Buts — Chaîne des Fautes & Construction")
    st.caption(
        "Pour chaque but du match, le moteur remonte automatiquement 15 secondes avant le tir pour isoler les erreurs défensives enregistrées "
        "(`Error`, `Miscontrol`, `Dispossessed`, `Dribbled Past`), la séquence de passes et le contexte spatial StatsBomb 360 lorsqu'il est disponible."
    )
    if goal_autopsies:
        autopsy_map = {item["label"]: item for item in goal_autopsies}
        chosen_goal_lbl = st.selectbox(
            "Choisir un but à autopsier :",
            list(autopsy_map.keys()),
            key=f"goal_autopsy_select_{selected_corpus}_{int(match_id)}",
        )
        sel_autopsy = autopsy_map[chosen_goal_lbl]
        aut_left, aut_right = st.columns([1.45, 1.0])
        with aut_left:
            fig_aut = plot_goal_autopsy_pitch(sel_autopsy)
            st.pyplot(fig_aut)
            plt.close(fig_aut)
        with aut_right:
            with st.container(border=True):
                st.markdown(
                    f"#### ⚽ But #{sel_autopsy['goal_number']} · {sel_autopsy['clock']} — {sel_autopsy['scorer']}"
                )
                st.caption(
                    f"Équipe buteuse : **{sel_autopsy['scoring_team']}** · Diagnostic : **{sel_autopsy['headline']}**"
                )
                ak1, ak2 = st.columns(2)
                ak1.metric("Distance tir", f"{sel_autopsy['shot_distance']:.1f} u")
                if sel_autopsy["is_own_goal"]:
                    ak2.metric("Nature du but", "CSC")
                elif sel_autopsy["statsbomb_xg"] is not None:
                    ak2.metric("xG StatsBomb", f"{sel_autopsy['statsbomb_xg']:.3f}")
                else:
                    ak2.metric("Actions offensives", f"{len(sel_autopsy['buildup_steps'])}")

                c360_info = sel_autopsy.get("context_360") or {}
                if c360_info.get("available"):
                    ck1, ck2 = st.columns(2)
                    ck1.metric("Défenseurs (cône)", f"{c360_info['defenders_in_cone']}")
                    gk_d = c360_info.get("gk_dist_to_goal")
                    ck2.metric("Gardien (dist. but)", f"{gk_d:.1f} u" if gk_d is not None else "N/D")

                st.markdown("**Synthèse tactique de la séquence :**")
                for bullet in sel_autopsy["diagnosis_bullets"]:
                    st.markdown(f"- {bullet}")

                if sel_autopsy["defensive_faults"]:
                    with st.expander("📋 Détail des alertes défensives détectées (15s)"):
                        fault_df = pd.DataFrame(
                            [
                                {
                                    "Chrono": f["clock"],
                                    "Écart": f"-{f['dt']}s",
                                    "Type": f["label"],
                                    "Joueur": f["player"],
                                    "Équipe": f["team"],
                                }
                                for f in sel_autopsy["defensive_faults"]
                            ]
                        )
                        dataframe_full_width(fault_df, hide_index=True, width="stretch")

                st.caption(
                    "Note méthodologique : lecture factuelle des événements StatsBomb enregistrés avant le but "
                    "(coordonnées défensives réorientées dans le sens d'attaque du buteur)."
                )
    else:
        st.info("Aucun but inscrit dans le temps réglementaire ou les prolongations sur ce match (score 0 - 0).")

# ==============================================================================
# TAB 4 : MODULE 4 - SCOUTING & RECHERCHE JOUEURS (WYSCOUT)
# ==============================================================================
with tab_scouting:
    st.subheader("Module 4 : Base de Données Profilage & Scouting (Wyscout)")
    st.markdown("Fiches Wyscout et profils de style calculés sur les événements observés de la saison 2017/18.")
    if scouting_bundle is not None:
        profiles, scouting_metadata = scouting_bundle
        profile_count, eligible_count, cluster_count = st.columns(3)
        profile_count.metric("Joueurs avec statistiques de saison", f"{scouting_metadata['unique_players']:,}")
        eligible_count.metric("Profils éligibles (joueurs de champ)", f"{len(profiles):,}")
        cluster_count.metric("Groupes de style exploratoires", scouting_metadata["selected_k"])
        st.caption(
            "Les gardiens sont exclus du clustering ; seuils de 300 événements et 5 matchs observés. "
            "Les groupes décrivent des styles statistiques, pas des rôles tactiques validés. "
            "Les fréquences ne sont pas des statistiques par 90 minutes et ne corrigent pas le niveau des championnats."
        )
        st.markdown("#### Groupes de style")
        centers = pd.DataFrame(scouting_metadata["cluster_centers_standardized"], columns=scouting_metadata["features"])
        centers.index.name = "cluster"
        dataframe_full_width(centers.round(2), width="stretch")
        st.caption(
            f"Moyennes standardisées : une valeur positive signifie au-dessus de la moyenne du corpus. "
            f"Silhouette interne : {scouting_metadata['silhouette']:.3f} ; les groupes ne sont pas des niveaux de performance."
        )
        available_leagues = sorted(profiles.competition.unique())
        if st.session_state.get("profile_league") not in available_leagues:
            st.session_state["profile_league"] = available_leagues[0]
        league = st.selectbox("Championnat du joueur cible :", available_leagues, key="profile_league")
        candidates = profiles.loc[profiles.competition.eq(league)]
        labels = {
            row.profile_id: f"{decode_wyscout_text(row.short_name)} — {decode_wyscout_text(row.observed_teams)}"
            for row in candidates.itertuples()
        }
        if st.session_state.get("profile_target") not in labels:
            st.session_state["profile_target"] = next(iter(labels))
        target_id = st.selectbox("Joueur de référence :", list(labels), format_func=labels.get, key="profile_target")
        only_cluster = st.checkbox("Chercher dans le même groupe de style", value=False, key="same_style")
        matches = similar_players(profiles, scouting_metadata, target_id, same_cluster=only_cluster)
        target = profiles.loc[profiles.profile_id.eq(target_id)]
        target_disp = target[
            ["short_name", "competition", "observed_matches", "events", "cluster"] + scouting_metadata["features"]
        ].copy()
        target_disp["short_name"] = target_disp["short_name"].map(decode_wyscout_text)
        matches_disp = matches[
            ["short_name", "competition", "observed_teams", "cluster", "cosine_similarity", "observed_matches"]
        ].copy()
        for col in ("short_name", "observed_teams"):
            matches_disp[col] = matches_disp[col].map(decode_wyscout_text)
        st.markdown("#### Profil statistique du joueur cible")
        dataframe_full_width(target_disp.round(3), width="stretch")
        st.markdown("#### Joueurs similaires — similarité cosinus")
        dataframe_full_width(matches_disp.round(3), width="stretch")
        st.caption(
            "Comparaison de 12 caractéristiques de style standardisées. Le joueur cible est exclu, y compris "
            "ses éventuels profils dans un autre championnat. Les similarités négatives restent négatives. "
            "Ce classement aide à explorer des profils ; ce n'est pas une recommandation de recrutement validée."
        )

        def _export_current_player_pdf() -> bytes:
            _target_row = target.iloc[0].copy()
            _target_row["short_name"] = decode_wyscout_text(_target_row["short_name"])
            _target_row["observed_teams"] = decode_wyscout_text(_target_row.get("observed_teams", ""))
            _bio = None
            if wyscout_players is not None and "player_id" in wyscout_players.columns:
                _b_matches = wyscout_players.loc[wyscout_players["player_id"].eq(int(_target_row["player_id"]))]
                if not _b_matches.empty:
                    _bio = _b_matches.iloc[0]
            _c_table = None
            _s_path = ROOT / "models/scouting_style.joblib"
            try:
                _sha = scouting_metadata["output_files_sha256"]["models/scouting_style.joblib"]
                verify_training_background_file(_s_path, _sha)
                _s_mod = get_scouting_model(str(_s_path), _s_path.stat().st_mtime_ns)
                _s_feats = scouting_metadata["features"]
                _c_shap = explain_scouting_cluster(_s_mod, profiles[_s_feats], target[_s_feats], feature_names=_s_feats)
                _c_rows = [
                    {
                        "Variable": STYLE_FEATURE_LABELS_FR.get(ft, ft),
                        "Valeur observée": float(target[ft].iloc[0]),
                        "Écart standardisé (z)": float(zv),
                        "Contribution SHAP (affinité cluster)": float(cv),
                    }
                    for ft, zv, cv in zip(_s_feats, _c_shap.explained_values, _c_shap.contributions)
                ]
                _c_df = pd.DataFrame(_c_rows)
                _c_table = _c_df.reindex(
                    _c_df["Contribution SHAP (affinité cluster)"].abs().sort_values(ascending=False).index
                )
            except (ValueError, TypeError, KeyError, OSError):
                _c_table = None
            return build_player_pdf_bytes(
                target_row=_target_row,
                similar_df=matches_disp,
                scouting_metadata=scouting_metadata,
                style_names_fr=STYLE_FEATURE_LABELS_FR,
                cluster_table=_c_table,
                bio_row=_bio,
                same_cluster_only=only_cluster,
            )

        st.download_button(
            "📄 Exporter la fiche PDF Scouting du joueur (1 page)",
            data=_export_current_player_pdf,
            file_name=f"fiche_scouting_{target_id.replace(':', '_')}.pdf",
            mime="application/pdf",
            key=f"download_player_pdf_{target_id}_{only_cluster}",
        )

        per90_csv_p = ROOT / "reports/scouting_per90_roles.csv"
        per90_json_p = ROOT / "reports/scouting_per90_roles.json"
        per90_df, per90_meta = get_per90_scouting_bundle(
            per90_csv_p.stat().st_mtime_ns if per90_csv_p.is_file() else None,
            per90_json_p.stat().st_mtime_ns if per90_json_p.is_file() else None,
        )
        if per90_df is not None and per90_meta is not None:
            with st.expander(
                "🎯 Scouting Avancé : Normalisation Per-90 Minutes, Z-Scores Intra-Championnat & Radar 7 Rôles Tactiques",
                expanded=True,
            ):
                st.caption(
                    "Reconstruction exacte des **minutes officielles jouées** sur les `1 826` feuilles de match Wyscout (titularisations, minutes de remplacement, cartons rouges), "
                    "standardisation **Z-Score Intra-Championnat** (neutralisant le tempo propre à chaque ligue) et partition hiérarchique en **7 Rôles Tactiques Nommés**."
                )
                p90_hit = per90_df.loc[per90_df["profile_id"].eq(target_id)]
                if not p90_hit.empty:
                    p90_row = p90_hit.iloc[0]
                    clean_target_name = decode_wyscout_text(p90_row["short_name"])
                    pk1, pk2, pk3, pk4 = st.columns(4)
                    pk1.metric(
                        "Minutes officielles 17/18",
                        f"{int(round(float(p90_row['official_minutes']))):,} min",
                        f"{float(p90_row['nineties']):.1f} × 90 min",
                    )
                    pk2.metric("Rôle Tactique (7 archétypes)", str(p90_row["tactical_role"]))
                    pk3.metric(
                        "Passes progressives / 90",
                        f"{float(p90_row['progressive_passes_per90']):.2f}",
                        f"Passes / 90 : {float(p90_row['passes_per90']):.1f}",
                    )
                    pk4.metric(
                        "Tirs / 90 & Duels déf. / 90",
                        f"{float(p90_row['shots_per90']):.2f} tirs",
                        f"{float(p90_row['defensive_duels_per90']):.2f} duels déf.",
                    )

                    opt_c1, opt_c2 = st.columns(2)
                    use_intra_league_z = opt_c1.checkbox(
                        "Standardisation Z-Score Intra-Championnat (corrige l'effet tempo de ligue)",
                        value=True,
                        key="per90_intra_league_z",
                    )
                    only_same_tactical_role = opt_c2.checkbox(
                        "Restreindre au même Rôle Tactique (parmi les 7 archétypes)",
                        value=False,
                        key="per90_same_tactical_role",
                    )

                    sim_p90 = similar_players_per90(
                        per90_df,
                        target_id,
                        top_n=10,
                        league_adjusted=use_intra_league_z,
                        same_tactical_role=only_same_tactical_role,
                    )
                    sim_p90_disp = pd.DataFrame(
                        {
                            "Joueur": sim_p90["short_name"].map(decode_wyscout_text),
                            "Ligue": sim_p90["competition"],
                            "Clubs": sim_p90["observed_teams"].map(decode_wyscout_text),
                            "Rôle Tactique": sim_p90["tactical_role"],
                            "Min. Officielles": sim_p90["official_minutes"].round(0).astype(int),
                            "Cosinus Per-90": sim_p90["cosine_per90"].round(3),
                            "Passes prog. / 90": sim_p90["progressive_passes_per90"].round(2),
                            "Tirs / 90": sim_p90["shots_per90"].round(2),
                            "Duels déf. / 90": sim_p90["defensive_duels_per90"].round(2),
                        }
                    )

                    rad_left, rad_right = st.columns([1.05, 1.25])
                    with rad_left:
                        cand_p90_map = {
                            f"{decode_wyscout_text(r.short_name)} ({r.competition}) — cos {r.cosine_per90:.3f}": r.profile_id
                            for r in sim_p90.itertuples(index=False)
                        }
                        if cand_p90_map:
                            chosen_p90_lbl = st.selectbox(
                                "Comparer sur le Radar Centiles Per-90 avec :",
                                list(cand_p90_map.keys()),
                                key=f"per90_radar_cmp_{target_id}_{int(use_intra_league_z)}_{int(only_same_tactical_role)}",
                            )
                            cmp_p90_row = per90_df.loc[per90_df["profile_id"].eq(cand_p90_map[chosen_p90_lbl])].iloc[0]
                            cmp_clean_name = (
                                f"{decode_wyscout_text(cmp_p90_row['short_name'])} ({cmp_p90_row['competition']})"
                            )
                        else:
                            cmp_p90_row, cmp_clean_name = None, None
                        fig_radar = plot_player_comparison_radar(
                            p90_row,
                            candidate_row=cmp_p90_row,
                            target_label=f"{clean_target_name} ({p90_row['competition']})",
                            candidate_label=cmp_clean_name,
                        )
                        st.pyplot(fig_radar, clear_figure=True)
                        plt.close(fig_radar)
                    with rad_right:
                        st.markdown("##### Top 10 Profils Similaires (Per-90 & Z-Score ajusté)")
                        dataframe_full_width(sim_p90_disp, hide_index=True, width="stretch")
                        roles_summary_df = pd.DataFrame(
                            [
                                {
                                    "Ligne": r["positional_line"],
                                    "Rôle Tactique Nommé": r["tactical_role"],
                                    "Effectif": r["count"],
                                    "Traits dominants (/90)": ", ".join(r["signature_traits"]),
                                }
                                for r in per90_meta.get("roles", [])
                            ]
                        )
                        st.markdown("##### Référentiel des 7 Rôles Tactiques (1 806 joueurs ≥ 450 min)")
                        dataframe_full_width(roles_summary_df, hide_index=True, width="stretch")
                else:
                    st.info(
                        "Ce joueur totalise moins de 450 minutes officielles sur les feuilles de match 2017/18 (seuil requis pour stabiliser les ratios Per-90)."
                    )
        with st.expander("🧭 Explications du profil — score SHAP et similarité cosinus"):
            scouting_model_path = ROOT / "models/scouting_style.joblib"
            try:
                expected_scout_sha = scouting_metadata["output_files_sha256"]["models/scouting_style.joblib"]
                verify_training_background_file(scouting_model_path, expected_scout_sha)
                scouting_model = get_scouting_model(
                    str(scouting_model_path),
                    scouting_model_path.stat().st_mtime_ns,
                )
                style_features = scouting_metadata["features"]
                style_names_fr = {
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
                cluster_shap = explain_scouting_cluster(
                    scouting_model,
                    profiles[style_features],
                    target[style_features],
                    feature_names=style_features,
                )
                sk1, sk2, sk3 = st.columns(3)
                sk1.metric("Groupe attribué par KMeans", f"Cluster {cluster_shap.assigned_cluster}")
                sk2.metric("Score de référence", f"{cluster_shap.baseline_score:.3f}")
                sk3.metric("Score du profil", f"{cluster_shap.predicted_score:.3f}")
                st.caption(
                    "Le groupe est choisi par KMeans selon le centroïde le plus proche. Le score expliqué ici mesure "
                    "l'avantage de ce groupe par rapport au centroïde moyen : ce n'est ni une probabilité ni une note. "
                    "SHAP explique ce score pour le groupe déjà choisi, pas la décision de classement elle-même."
                )
                cluster_rows = [
                    {
                        "Variable": style_names_fr.get(feat, feat),
                        "Valeur observée": float(target[feat].iloc[0]),
                        "Écart standardisé (z)": float(z_val),
                        "Contribution SHAP (affinité cluster)": float(contrib),
                    }
                    for feat, z_val, contrib in zip(
                        style_features,
                        cluster_shap.explained_values,
                        cluster_shap.contributions,
                    )
                ]
                cluster_table = pd.DataFrame(cluster_rows)
                cluster_table = cluster_table.reindex(
                    cluster_table["Contribution SHAP (affinité cluster)"].abs().sort_values(ascending=False).index
                )
                dataframe_full_width(cluster_table.round(4), hide_index=True, width="stretch")
                cluster_contribution_col = "Contribution SHAP (affinité cluster)"
                cluster_plot = cluster_table[["Variable", cluster_contribution_col]].copy()
                cluster_plot["Sens"] = np.where(
                    cluster_plot[cluster_contribution_col] >= 0,
                    "Augmente le score",
                    "Diminue le score",
                )
                cluster_plot = cluster_plot.sort_values(cluster_contribution_col, ascending=True)
                st.bar_chart(
                    cluster_plot,
                    x="Variable",
                    y=cluster_contribution_col,
                    color="Sens",
                    horizontal=True,
                    sort=False,
                    height=min(480, max(240, 36 * len(cluster_plot))),
                    alt="Contributions SHAP positives et négatives au score relatif du groupe de style choisi.",
                )
                cluster_up = cluster_table.loc[cluster_table[cluster_contribution_col] > 0].nlargest(
                    3, cluster_contribution_col
                )
                cluster_down = cluster_table.loc[cluster_table[cluster_contribution_col] < 0].nsmallest(
                    3, cluster_contribution_col
                )
                cluster_up_text = ", ".join(cluster_up["Variable"].tolist()) or "aucune caractéristique"
                cluster_down_text = ", ".join(cluster_down["Variable"].tolist()) or "aucune caractéristique"
                st.markdown("**Lecture simple — SHAP :**")
                st.info(
                    f"KMeans a attribué le profil au **groupe de style {cluster_shap.assigned_cluster}**. "
                    f"Le score relatif passe de **{cluster_shap.baseline_score:.2f}** au profil moyen "
                    f"à **{cluster_shap.predicted_score:.2f}** pour ce joueur. "
                    f"Les caractéristiques qui augmentent le plus ce score sont : {cluster_up_text}. "
                    f"Celles qui le diminuent le plus sont : {cluster_down_text}. "
                    "Ces effets ne signifient pas directement que le joueur est géométriquement plus proche ou plus loin du centroïde."
                )

                if not matches.empty:
                    st.markdown("**Décomposition algébrique de la similarité cosinus — ce n’est pas du SHAP**")
                    st.caption(
                        "Le tableau répartit le produit scalaire normalisé entre les caractéristiques. "
                        "Il explique le calcul du score cosinus, sans être une valeur SHAP."
                    )
                    cand_options = {
                        f"{decode_wyscout_text(row.short_name)} ({row.competition}) — cosinus {row.cosine_similarity:.3f}": row.profile_id
                        for row in matches.itertuples()
                    }
                    chosen_cand_label = st.selectbox(
                        "Décomposer la similarité cosinus avec :",
                        list(cand_options),
                        key=f"scouting_shap_cand_{target_id}_{only_cluster}",
                    )
                    chosen_cand_id = cand_options[chosen_cand_label]
                    cand_row = profiles.loc[profiles.profile_id.eq(chosen_cand_id), style_features]
                    cos_df = explain_cosine_pair(scouting_model, target[style_features], cand_row, style_features)
                    cos_df["Variable"] = cos_df["feature"].map(style_names_fr).fillna(cos_df["feature"])
                    dataframe_full_width(
                        cos_df[["Variable", "z_target", "z_candidate", "cosine_contribution"]]
                        .rename(
                            columns={
                                "z_target": "z (cible)",
                                "z_candidate": "z (similaire)",
                                "cosine_contribution": "Contribution cosinus",
                            }
                        )
                        .round(4),
                        hide_index=True,
                        width="stretch",
                    )
                    cosine_score = float(cos_df["cosine_contribution"].sum())
                    cosine_up = cos_df.loc[cos_df["cosine_contribution"] > 0].nlargest(3, "cosine_contribution")
                    cosine_down = cos_df.loc[cos_df["cosine_contribution"] < 0].nsmallest(3, "cosine_contribution")
                    cosine_up_text = ", ".join(cosine_up["Variable"].tolist()) or "aucune caractéristique"
                    cosine_down_text = ", ".join(cosine_down["Variable"].tolist()) or "aucune caractéristique"
                    st.markdown("**Lecture simple — similarité :**")
                    st.info(
                        f"La similarité de style avec **{chosen_cand_label}** est de **{cosine_score:.3f}**. "
                        f"Les caractéristiques qui rapprochent le plus les deux profils sont : {cosine_up_text}. "
                        f"Celles qui créent le plus d’écart sont : {cosine_down_text}. "
                        "Un score proche de 1 indique des statistiques de style proches ; ça ne prouve pas un niveau, "
                        "un poste ou une réussite identiques."
                    )

                if st.checkbox("Calculer l'importance globale SHAP (clustering style)", key="global_scouting_shap"):
                    global_scout = global_scouting_shap_importance(
                        scouting_model,
                        profiles[style_features],
                        feature_names=style_features,
                    )
                    global_scout["Variable"] = (
                        global_scout["feature"].map(style_names_fr).fillna(global_scout["feature"])
                    )
                    render_sorted_shap_bar(
                        global_scout,
                        "mean_abs_shap_affinity",
                        "SHAP moyen absolu (affinité cluster)",
                        "Importance globale SHAP — Groupes de style Scouting",
                    )
                    dataframe_full_width(
                        global_scout[["Variable", "mean_abs_shap_affinity"]]
                        .rename(columns={"mean_abs_shap_affinity": "SHAP moyen absolu (affinité cluster)"})
                        .round(4),
                        hide_index=True,
                        width="stretch",
                    )
                st.caption(
                    "SHAP décompose ici le score relatif d'affinité pour un groupe de style fixe ; la décomposition cosinus "
                    "est algébrique et distincte. Les profils viennent de Wyscout 2017/18. Ces résultats ne sont ni des "
                    "statistiques par 90 minutes, ni des rôles tactiques validés, ni une preuve de causalité ou une recommandation de recrutement."
                )
            except (ValueError, TypeError, KeyError, OSError) as exc:
                st.warning(f"Explication SHAP Scouting indisponible : {exc}")
        st.markdown("#### Fiches biographiques et recherche libre")
    else:
        st.info(
            "Les profils de performance n'ont pas encore été préparés ou ne correspondent plus aux données locales."
        )

    if wyscout_players is not None:
        col_s1, col_s2, col_s3 = st.columns(3)
        role_filter = col_s1.selectbox(
            "Filtrer par poste :", ["Tous les postes"] + sorted(list(wyscout_players["role"].dropna().unique()))
        )
        country_filter = col_s2.selectbox(
            "Filtrer par pays :",
            ["Tous les pays"] + sorted(list(wyscout_players["passport_country"].dropna().unique())),
        )
        name_search = col_s3.text_input("Recherche par nom de joueur :", "")

        filtered_players = wyscout_players.copy()
        if role_filter != "Tous les postes":
            filtered_players = filtered_players[filtered_players["role"] == role_filter]
        if country_filter != "Tous les pays":
            filtered_players = filtered_players[filtered_players["passport_country"] == country_filter]
        if name_search:
            filtered_players = filtered_players[
                filtered_players["short_name"].str.contains(name_search, case=False, na=False, regex=False)
            ]

        dataframe_full_width(
            filtered_players[["short_name", "role", "passport_country", "birth_date", "height", "weight", "foot"]].head(
                100
            ),
            width="stretch",
        )
        st.caption(
            f"{len(filtered_players):,} joueurs correspondent aux filtres ; {min(len(filtered_players), 100)} lignes affichées."
        )
    else:
        st.info("Données Wyscout en cours de chargement.")

# ==============================================================================
# TAB 5 : VALIDATION SCIENTIFIQUE, TRANSFERT & ARCHITECTURE
# ==============================================================================
with tab_report:
    st.subheader("Module 5 : Validation Scientifique, Benchmark Non-Linéaire, Transfert & Architecture")
    st.markdown("""
    | Module / Brique Analytique | Périmètre & Validation Vérifiée |
    | :--- | :--- |
    | **1 · Standardisation Multibases & Pont Inter-Sources** | StatsBomb (64 + 380 matchs), Wyscout (5 ligues, 3,07 M événements), Metrica (25 FPS), SkillCorner (20 matchs 10 FPS) & Entity Bridge |
    | **2 · Modèles xG Linéaire & Non-Linéaire Monotone (360)** | Logistique + Sigmoid (`FrozenEstimator`) **&** `HistGradientBoostingClassifier` monotone + **Shapley Exact ($2^M$ coalitions)** |
    | **3 · Transfert Inter-Compétitions** | Évaluation croisée sans réentraînement EPL 2015/16 ↔ Mondial 2022 avec intervalles bootstrap à 95 % |
    | **4 · Expected Threat (xT) & EPV Contextuel Off-Ball** | Résolution matricielle Bellman `12 × 8` croisée au **Pitch Control Dynamique** (`EPV = xT × Pitch Control`) |
    | **5 · Réseaux, Pitch Control Dynamique & Autopsie** | Vecteurs vitesse $(v_x, v_y)$, temps d'interception Spearman, Voronoï borné, `Starting XI` / `Tactical Shift` & chaîne des fautes (15 s) |
    | **6 · Scouting Per-90, Z-Scores Ligue & 7 Rôles Tactiques** | Minutes officielles (`1 826` matchs), Z-scores intra-championnat, **7 archétypes tactiques**, Radar Centiles & SHAP / Cosinus |
    | **7 · Studio Vidéo Broadcast & Télémétrie CV 3D** | YOLOv8 + ByteTrack + Homographie 29 pts (RMSE mètres, plausibilité $\\le 11,5\\text{ m/s}$, diagnostic parallaxe 3D $z > 0$) |
    | **8 · Service REST FastAPI & Rapports PDF** | Architecture Client–Serveur (14 routes REST, validation Pydantic v2, modèles Logistique & HistGBDT) & fiches A4 vectorielles |
    """)

    gbdt_bench_path = (
        SEASON_REPORTS / "xg_gbdt_benchmark.json" if is_season else WC2022_REPORTS / "xg_gbdt_benchmark.json"
    )
    if gbdt_bench_path.is_file():
        gbdt_bench = json.loads(gbdt_bench_path.read_text(encoding="utf-8"))
        st.markdown(
            "#### Benchmark Non-Linéaire : Régression Logistique vs Gradient Boosting Monotone (`HistGBDT` + Shapley Exact)"
        )
        st.caption(
            "Confrontation scientifique sur le **même test chronologique réservé** entre le modèle linéaire calibré (`LogisticRegression + Sigmoid`) "
            "et un arbre de Gradient Boosting non-linéaire sous **contraintes de monotonie métier** (`monotonic_cst`) avec traitement natif des valeurs `360` absentes."
        )
        gm = gbdt_bench["metrics"]
        bench_rows = [
            {
                "Architecture évaluée (test réservé)": "HistGradientBoosting Monotone (non-linéaire + NaN natif)",
                "ROC-AUC": round(gm["reserved_final_test_gbdt_monotone"]["roc_auc"], 4),
                "Score de Brier": round(gm["reserved_final_test_gbdt_monotone"]["brier_score"], 4),
                "Log-Loss": round(gm["reserved_final_test_gbdt_monotone"]["log_loss"], 4),
            },
            {
                "Architecture évaluée (test réservé)": "Logistique + Calibration Sigmoid (référence linéaire)",
                "ROC-AUC": round(gm["reserved_final_test_logistic_calibrated"]["roc_auc"], 4),
                "Score de Brier": round(gm["reserved_final_test_logistic_calibrated"]["brier_score"], 4),
                "Log-Loss": round(gm["reserved_final_test_logistic_calibrated"]["log_loss"], 4),
            },
            {
                "Architecture évaluée (test réservé)": "StatsBomb xG (référence fournisseur propriétaire)",
                "ROC-AUC": round(gm["statsbomb_provider_reference"]["roc_auc"], 4),
                "Score de Brier": round(gm["statsbomb_provider_reference"]["brier_score"], 4),
                "Log-Loss": round(gm["statsbomb_provider_reference"]["log_loss"], 4),
            },
        ]
        dataframe_full_width(pd.DataFrame(bench_rows), hide_index=True, width="stretch")
        da = gbdt_bench["domain_monotonicity_audit"]
        bk1, bk2, bk3, bk4 = st.columns(4)
        bk1.metric(
            "Score de Brier Test (HistGBDT)",
            f"{gm['reserved_final_test_gbdt_monotone']['brier_score']:.4f}",
            f"{gm['reserved_final_test_gbdt_monotone']['brier_score'] - gm['reserved_final_test_logistic_calibrated']['brier_score']:+.4f} vs Logistique",
        )
        bk2.metric("xG Penalty (108, 40)", f"{da['penalty_spot_xg']:.1%}", "Interaction non-linéaire")
        bk3.metric(
            "Monotonie Gardien (cône)",
            "Vérifiée ✓" if da["gk_removal_increases_xg"] else "Non monotone",
            "xG(sans GK) ≥ xG(avec GK)",
        )
        bk4.metric(
            "Erreur Shapley Exact (2^M)",
            f"{da['exact_shapley_reconstruction_error']:.1e}",
            "Additivité log-odds exacte",
        )
        st.caption(
            "Les contraintes monotones imposent $\\partial \\text{xG}/\\partial \\text{distance} \\le 0$, $\\partial \\text{xG}/\\partial \\text{angle} \\ge 0$, "
            "$\\partial \\text{xG}/\\partial \\text{defenders\\_in\\_cone} \\le 0$ et $\\partial \\text{xG}/\\partial \\text{gk\\_in\\_cone} \\le 0$, "
            "éliminant l'inversion de signe observationnelle du modèle linéaire lorsque le gardien est absent du cône."
        )
    st.markdown("#### Test de transfert xG entre compétitions")
    transfer_report, transfer_problem = load_cross_competition_report()
    if transfer_report is not None:
        transfer_rows = []
        variant_labels = {
            "transferred_source_model": "Modèle transféré (sans réentraînement)",
            "source_train_prevalence_constant": "Référence simple : taux de buts train",
            "statsbomb_provider_reference_same_rows": "xG StatsBomb (mêmes tirs)",
        }
        metric_labels = {
            "roc_auc": "ROC-AUC",
            "brier_score": "Brier",
            "log_loss": "Log Loss",
        }
        for transfer in transfer_report["transfers"]:
            for variant_key, variant_label in variant_labels.items():
                result = transfer["variants"].get(variant_key)
                if result is None:
                    continue
                row = {
                    "Transfert / test": (
                        f"{transfer['source_competition']} → {transfer['target_competition']} "
                        f"({result['n_shots']:,} tirs, {result['n_matches']} matchs)"
                    ),
                    "Comparaison": variant_label,
                }
                intervals = result["whole_match_bootstrap_95pct"]["intervals"]
                for metric_key, metric_label in metric_labels.items():
                    value = result["metrics"].get(metric_key)
                    interval = intervals.get(metric_key)
                    if value is None:
                        row[metric_label] = "N/D"
                    elif interval:
                        row[metric_label] = f"{value:.3f} [{interval['lower']:.3f}–{interval['upper']:.3f}]"
                    else:
                        row[metric_label] = f"{value:.3f}"
                transfer_rows.append(row)
        table_full_width(pd.DataFrame(transfer_rows), hide_index=True)
        st.caption(
            "Les modèles ont été gardés tels quels : aucun réentraînement, recalibrage ou réglage sur la compétition test. "
            "Crochets : intervalles à 95 % par rééchantillonnage de matchs entiers (1 000 tirages)."
        )
        st.info(
            "Ce contrôle évalue la généralisation croisée entre une saison complète de Premier League (380 matchs) et le Mondial 2022 (64 matchs). "
            "La ligne StatsBomb constitue une référence fournisseur sur les mêmes tirs (périmètre d'entraînement propriétaire non publié)."
        )
        with st.expander("Protocole, intégrité SHA-256 et limites méthodologiques du transfert"):
            st.write(translate_transfer_text(transfer_report["protocol"]))
            st.caption(
                f"Les modèles reproduisent exactement leurs prédictions enregistrées sur leurs tests d'origine avant transfert. "
                f"Scikit-learn vérifié : {transfer_report['runtime_versions']['scikit_learn']}."
            )
            st.write(
                "Cadre d'interprétation : "
                + " ".join(translate_transfer_text(item) for item in transfer_report["limitations"])
            )
            st.download_button(
                "Télécharger le rapport de transfert (JSON)",
                CROSS_COMPETITION_REPORT_PATH.read_bytes(),
                file_name="xg_transfer_evaluation.json",
                mime="application/json",
                key="download_cross_competition_report",
            )
    else:
        st.warning(
            f"Résultat de transfert masqué car il n'a pas pu être vérifié : {transfer_problem}. "
            "Relancez `python -m scripts.evaluate_cross_competition` pour le régénérer."
        )

    _metric_cols_fr = {
        "roc_auc": "ROC-AUC",
        "brier_score": "Score de Brier",
        "log_loss": "Log-Loss",
    }
    _feature_names_fr = {
        "distance_to_goal": "Distance au but",
        "shot_angle_deg": "Angle d'ouverture du tir",
        "is_header": "Tir de la tête",
        "is_penalty": "Penalty",
        "defenders_in_cone": "Défenseurs dans le cône (360)",
        "nearest_defender_dist": "Distance au défenseur le plus proche (360)",
        "opponents_within_3m": "Défenseurs à ≤ 3 unités (360)",
        "gk_in_cone": "Gardien dans le cône (360)",
        "gk_dist_to_goal": "Distance du gardien au but (360)",
    }

    if evaluation is not None:
        if is_wc360:
            st.markdown("#### Résultats sur le test réservé (13 matchs de phase finale) — Sans 360 vs Avec 360")
            labels = {
                "logistic": "Sans 360 : logistique brute",
                "logistic_sigmoid": "Sans 360 : logistique + calibration sigmoid",
                "logistic_360": "Avec 360 : logistique brute",
                "logistic_360_sigmoid": "Modèle déployé : logistique + 360 + sigmoid",
                "constant_train_prevalence": "Référence constante (taux de buts train)",
            }
            st.caption(
                "Protocole chronologique strict : 40 matchs d'entraînement, 11 matchs de calibration sigmoid, "
                "et 13 matchs de test final strictement exclus de l'apprentissage et de la calibration."
            )
        elif is_season:
            st.markdown("#### Résultats sur le test chronologique réservé (76 matchs)")
            labels = {
                "logistic": "Logistique brute",
                "logistic_sigmoid": "Modèle déployé : logistique + calibration sigmoid",
                "constant_train_prevalence": "Référence constante (taux de buts train)",
            }
            st.caption(
                "Protocole chronologique strict : 243 matchs d'entraînement, 61 matchs de calibration, "
                "et 76 matchs finaux réservés (2 053 tirs)."
            )
        else:
            st.markdown("#### Résultats en validation croisée hors match (Leave-One-Match-Out, 10 plis)")
            labels = {
                "logistic": "Logistique sans pondération",
                "logistic_balanced": "Variante à classes pondérées",
                "constant_train_prevalence": "Référence constante (taux de buts train)",
            }
            st.caption("Chaque match est prédit par un modèle entraîné exclusivement sur les 9 autres rencontres.")

        metrics_disp_df = pd.DataFrame(evaluation["metrics"]).T.rename(index=labels, columns=_metric_cols_fr).round(4)
        metrics_disp_df.index.name = "Variante évaluée"
        dataframe_full_width(metrics_disp_df, width="stretch")

        if is_wc360:
            st.markdown("##### Validation croisée (5-fold GroupKFold) sur la partition d'entraînement (40 matchs)")
            cv_comp = pd.DataFrame(
                {
                    "Sans 360 (CV entraînement)": evaluation["train_cv"]["metrics_without_360"],
                    "Avec 360 (CV entraînement)": evaluation["train_cv"]["metrics_with_360"],
                }
            ).T.rename(columns=_metric_cols_fr)
            cv_comp.index.name = "Configuration"
            dataframe_full_width(cv_comp.round(4), width="stretch")

            st.markdown("##### Poids appris des variables sur le log-odds xG (coefficients standardisés)")
            coefs = (
                pd.Series(evaluation["standardized_coefficients_train"], name="Coefficient standardisé (log-odds)")
                .rename(index=_feature_names_fr)
                .sort_values()
            )
            coefs_df = coefs.to_frame().round(4)
            coefs_df.index.name = "Variable explicative"
            dataframe_full_width(coefs_df, width="stretch")
            st.caption(
                "Note statistique : ces coefficients reflètent les corrélations conditionnelles observées sur les 871 tirs train "
                "(ex. `Gardien dans le cône` positif car son absence dans `freeze_frame` survient majoritairement sur des angles fermés ou hors champ caméra)."
            )

        if is_chronological:
            intervals = evaluation["uncertainty"]["intervals"]
            st.markdown("##### Intervalles de confiance à 95 % sur le test réservé (Bootstrap par match)")
            int_df = (
                pd.DataFrame(intervals)
                .T.rename(index=_metric_cols_fr, columns={"lower": "Borne basse 95 %", "upper": "Borne haute 95 %"})
                .round(4)
            )
            int_df.index.name = "Métrique"
            dataframe_full_width(int_df, width="stretch")

            reference = evaluation["provider_reference"]
            if "metrics" in reference:
                st.markdown("##### Comparaison à la référence fournisseur StatsBomb (mêmes tirs test)")
                ref_cols = (
                    {
                        "StatsBomb xG (fournisseur)": reference["metrics"],
                        "Notre modèle (avec 360)": reference["our_360_on_identical_rows"],
                        "Notre modèle (sans 360)": reference["our_baseline_on_identical_rows"],
                    }
                    if is_wc360
                    else {
                        "StatsBomb xG (fournisseur)": reference["metrics"],
                        "Notre modèle": reference["our_metrics_on_identical_rows"],
                    }
                )
                ref_df = pd.DataFrame(ref_cols).T.rename(columns=_metric_cols_fr).round(4)
                ref_df.index.name = "Source"
                dataframe_full_width(ref_df, width="stretch")
                st.caption(
                    "Le modèle StatsBomb est entraîné sur une base propriétaire multi-saisons non publique ; il sert ici de repère de performance sur les mêmes tirs."
                )

        inv = evaluation.get("inventory", {})
        inv_c1, inv_c2, inv_c3, inv_c4 = st.columns(4)
        inv_c1.metric("Matchs du corpus", f"{inv.get('matches', len(catalog)):,}")
        inv_c2.metric("Événements analysés", f"{inv.get('events', 0):,}")
        inv_c3.metric("Tirs évalués", f"{inv.get('shots_evaluated', 0):,}")
        inv_c4.metric("Buts sur tir", f"{inv.get('goals', 0):,}")
        with st.expander("📋 Consulter l'inventaire technique détaillé du corpus (JSON)"):
            st.json(inv)

        cal_bins = evaluation.get("calibration_bins") or {}
        if cal_bins:
            st.markdown("##### Courbe de fiabilité (Calibration des probabilités xG)")
            fig_cal, ax_cal = plt.subplots(figsize=(7.6, 4.6))
            fig_cal.patch.set_facecolor(DARK_PITCH_BG)
            ax_cal.set_facecolor("#0F172A")
            ax_cal.plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1.2, label="Calibration idéale (y = x)")
            cal_style = {
                "logistic_360_sigmoid": ("Avec 360 + Sigmoid", "#00E59B", "o-"),
                "logistic_sigmoid": ("Géométrique + Sigmoid", "#38BDF8", "s-"),
                "logistic": ("Logistique sans pondération", "#00E59B", "o-"),
                "logistic_balanced": ("Variante pondérée", "#F59E0B", "^--"),
            }
            max_coord = 0.45
            for v_key, b_data in cal_bins.items():
                mp = np.asarray(b_data.get("mean_predicted", []), dtype=float)
                fp = np.asarray(b_data.get("fraction_positive", []), dtype=float)
                if mp.size == 0 or fp.size == 0:
                    continue
                max_coord = max(max_coord, float(np.nanmax(mp)), float(np.nanmax(fp)))
                lbl_c, col_c, mk_c = cal_style.get(v_key, (v_key, "#38BDF8", "o-"))
                ax_cal.plot(mp, fp, mk_c, color=col_c, linewidth=2.1, markersize=6, label=lbl_c)
            upper_lim = min(1.0, max(0.5, round(max_coord + 0.12, 2)))
            ax_cal.set_xlim(0.0, upper_lim)
            ax_cal.set_ylim(0.0, upper_lim)
            ax_cal.set_xlabel("Probabilité moyenne prédite (xG)", color="#E2E8F0", fontsize=9.5)
            ax_cal.set_ylabel("Fréquence réelle de buts observée", color="#E2E8F0", fontsize=9.5)
            cal_title = (
                "Courbe de calibration sur le test réservé"
                if is_chronological
                else "Courbe de calibration hors match (Leave-One-Match-Out)"
            )
            ax_cal.set_title(cal_title, color="#F8FAFC", fontsize=11, weight="bold", pad=10)
            ax_cal.tick_params(colors="#CBD5E1", labelsize=8.8)
            ax_cal.grid(True, linestyle=":", color="#334155", alpha=0.65)
            for sp_name, sp in ax_cal.spines.items():
                sp.set_color("#334155")
                if sp_name in ("top", "right"):
                    sp.set_visible(False)
            ax_cal.legend(
                facecolor="#0B1220", edgecolor="#334155", labelcolor="#F8FAFC", fontsize=8.5, loc="upper left"
            )
            fig_cal.tight_layout()
            st.pyplot(fig_cal, clear_figure=True)
            plt.close(fig_cal)

        st.download_button(
            "Télécharger le protocole et les métriques vérifiées (JSON)",
            METRICS_PATH.read_bytes(),
            file_name="xg_evaluation.json",
            mime="application/json",
        )
    else:
        cmd_eval = (
            "python -m scripts.evaluate_wc2022"
            if is_wc360
            else ("python -m scripts.evaluate_season" if is_season else "python -m scripts.evaluate_xg")
        )
        st.info(f"Évaluation absente ou différente du modèle / corpus courant. Exécutez : `{cmd_eval}`")
    if xg_model is not None:
        with st.expander("🌍 Importance globale SHAP — tirs d'entraînement"):
            st.caption(
                "Ce classement agrège la moyenne des valeurs absolues SHAP sur la partition d'entraînement uniquement. "
                "Il quantifie l'influence des variables dans le modèle linéaire calibré (sans interprétation causale)."
            )
            if st.checkbox("Calculer l'importance globale SHAP", key=f"global_shap_{selected_corpus}"):
                try:
                    background_cols = FEATURE_COLUMNS_360 if is_wc360 else FEATURE_COLUMNS
                    global_background = current_xg_explanation_background()
                    global_importance = global_linear_shap_importance(
                        xg_model,
                        global_background,
                        feature_names=background_cols,
                    )
                    global_importance["Variable"] = (
                        global_importance["feature"].map(_feature_names_fr).fillna(global_importance["feature"])
                    )
                    render_sorted_shap_bar(
                        global_importance,
                        "mean_abs_shap_log_odds",
                        "SHAP moyen absolu (log-odds)",
                        "Importance globale SHAP — Modèle xG (tirs train)",
                    )
                    dataframe_full_width(
                        global_importance[["Variable", "mean_abs_shap_log_odds"]]
                        .rename(columns={"mean_abs_shap_log_odds": "SHAP moyen absolu (log-odds)"})
                        .round(4),
                        hide_index=True,
                        width="stretch",
                    )
                    if not is_chronological:
                        st.info(
                            "Sur l'échantillon de 10 matchs, l'importance globale porte sur les 221 tirs du corpus local."
                        )
                except (ValueError, TypeError, KeyError, OSError) as exc:
                    st.warning(f"Importance globale SHAP indisponible : {exc}")
    st.caption(
        "**Synthèse architecturale :** modèles xG linéaire calibré et Gradient Boosting monotone avec Shapley exact ($2^M$), "
        "Pitch Control dynamique par vitesses instantanées & EPV contextuel (`xT × Pitch Control`), scouting Per-90 minutes à Z-scores intra-ligue "
        "(7 rôles tactiques), télémétrie Computer Vision avec garde-fou parallaxe 3D ($z > 0$) et pont d'entités inter-sources."
    )
