import json
import hashlib
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mplsoccer import Pitch
import joblib

# Modules internes
from src.data_loader import load_match_catalog, load_events, STATSBOMB
from src.features import extract_shots_features
from src.wyscout_loader import load_wyscout_players, load_wyscout_teams
from src.tracking_loader import load_metrica_frame, available_metrica_games
from src.models_xg import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "xg_baseline.joblib"
METRICS_PATH = ROOT / "reports" / "xg_evaluation.json"

st.set_page_config(
    page_title="Football Tactical AI - Dashboard Décisionnel",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# En-tête officiel
st.title("⚽ Football Tactical AI")
st.markdown(
    "### **Système d'Aide à la Décision Tactique au Football**\n"
    "**Projet de 5ème Année · Ingénierie IA & Data Science (IADATA)**  \n"
    "👨‍💻 **Réalisé par :** Saad-Eddine ID HAISSOUN · Ziad ZARHOUN · Mahdi ELMESKINI  \n"
    "📌 **Jalon :** *Rapport d'avancement vérifié — Validation des données & Baseline xG*"
)
st.divider()

# Chargement mis en cache
def get_catalog():
    return load_match_catalog()

@st.cache_data
def get_events(match_id: int, event_stamp):
    return load_events(match_id)

@st.cache_resource
def get_xg_model(model_stamp):
    if MODEL_PATH.is_file():
        return joblib.load(MODEL_PATH)
    return None

@st.cache_data
def get_wyscout_data():
    try:
        players = load_wyscout_players()
        teams = load_wyscout_teams()
        return players, teams
    except Exception:
        return None, None

try:
    catalog = get_catalog()
    xg_model = get_xg_model(MODEL_PATH.stat().st_mtime_ns if MODEL_PATH.exists() else None)
    wyscout_players, wyscout_teams = get_wyscout_data()
except Exception as e:
    st.error(f"Erreur de chargement des données : {e}")
    st.stop()

# Metrics are only shown when they belong to the current model and corpus.
evaluation = None
if METRICS_PATH.is_file() and MODEL_PATH.is_file():
    try:
        candidate = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        model_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
        same_matches = set(catalog["match_id"]) == {m["match_id"] for m in candidate["matches"]}
        same_events = same_matches and all(
            hashlib.sha256((STATSBOMB / "events" / f"{mid}.json").read_bytes()).hexdigest() == digest
            for mid, digest in candidate["event_files_sha256"].items()
        )
        if model_hash == candidate["deployment_model"]["sha256"] and same_events:
            evaluation = candidate
    except (OSError, ValueError, KeyError, TypeError):
        evaluation = None

# 5 Onglets structurés selon les modules du Cahier des Charges
tab_eda, tab_xg, tab_spatial, tab_scouting, tab_report = st.tabs([
    "📊 Module 1 : Standardisation & EDA",
    "🎯 Module 2 : Expected Goals (xG)",
    "🕸️ Module 3 : Analyse Spatiale & Tracking",
    "🔍 Module 4 : Scouting & Joueurs (Wyscout)",
    "📑 Rapport d'Avancement Vérifié"
])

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
    col_d2.metric("Wyscout / Figshare", f"{len(wyscout_players) if wyscout_players is not None else 0:,} Joueurs", "5 Ligues + Mondial")
    col_d3.metric("Metrica Sports", f"{len(available_metrica_games())} matchs CSV lisibles", "Tracking 25 FPS")
    
    st.markdown("#### Formule de Standardisation des Coordonnées :")
    st.latex(r"x_{\text{std}} = x_{\text{source}} \times \frac{120}{L_{\text{source}}}, \quad y_{\text{std}} = y_{\text{source}} \times \frac{80}{W_{\text{source}}}")
    
    st.info(
        "💡 **Conformité technique :** "
        "Les données StatsBomb sont nativement en [0-120] × [0-80]. "
        "Les coordonnées Wyscout [0-100] sont converties par x × 1.2 et y × 0.8. "
        "Les positions de tracking Metrica [0-1] sont projetées par x × 120 et y × 80. "
        "*(Note de rigueur : les données StatsBomb 360 feront l'objet d'une intégration ultérieure)*."
    )
    
    st.markdown("---")
    st.markdown(f"#### Catalogue des {len(catalog)} Matchs StatsBomb actuellement disponibles :")
    st.dataframe(catalog[["match_id", "competition", "season", "label"]], width="stretch")

# ==============================================================================
# TAB 2 : MODULE 2 - EXPECTED GOALS (xG) & SHOT MAP
# ==============================================================================
with tab_xg:
    st.subheader("Module 2 : Modélisation Prédictive des Actions — Expected Goals (xG)")
    
    # Sélecteur de match
    match_options = dict(zip(catalog["label"], catalog["match_id"]))
    selected_label = st.selectbox("Sélectionner un match à analyser :", list(match_options.keys()))
    match_id = match_options[selected_label]
    
    events_df = get_events(match_id, (STATSBOMB / "events" / f"{match_id}.json").stat().st_mtime_ns)
    shots_df = extract_shots_features(events_df)
    
    # Appliquer le modèle xG
    if xg_model is not None and not shots_df.empty:
        feat_cols = FEATURE_COLUMNS
        shots_df["custom_xg"] = np.nan
        valid_features = shots_df[feat_cols].notna().all(axis=1)
        if valid_features.any():
            shots_df.loc[valid_features, "custom_xg"] = xg_model.predict_proba(shots_df.loc[valid_features, feat_cols])[:, 1]
        st.caption("Source xG : modèle logistique local réentraîné sur le corpus disponible. "
                   "Les métriques CV ci-dessous proviennent de modèles entraînés sans le match évalué.")
    else:
        if not shots_df.empty:
            shots_df["custom_xg"] = shots_df["shot.statsbomb_xg"] if "shot.statsbomb_xg" in shots_df.columns else np.nan
            st.warning("Modèle local absent : source xG = StatsBomb si disponible. Aucun xG constant n'est inventé.")
            
    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
    total_shots = len(shots_df)
    total_goals = int(shots_df["is_goal"].sum()) if not shots_df.empty else 0
    total_xg = shots_df["custom_xg"].sum(min_count=1) if not shots_df.empty else 0.0
    
    col_kpi1.metric("Tirs du match", f"{total_shots}")
    col_kpi2.metric("Buts réels", f"{total_goals} ⚽")
    col_kpi3.metric("Total xG estimé", f"{total_xg:.2f}")
    if evaluation is not None:
        score = evaluation["metrics"]["logistic"]
        col_kpi4.metric("ROC-AUC hors match (CV)", f"{score['roc_auc']:.3f}" if score['roc_auc'] is not None else "N/D",
                        f"Brier : {score['brier_score']:.3f}")
        st.caption(f"Leave-one-match-out : {len(evaluation['folds'])} plis ; validation exploratoire, sans test externe final.")
    else:
        col_kpi4.metric("Validation locale", "Non disponible")

    # Shot Map
    if not shots_df.empty:
        pitch = Pitch(pitch_type="statsbomb", pitch_color="#181b20", line_color="#a0aec0", goal_type="box")
        fig, ax = pitch.draw(figsize=(10, 6.5))
        
        goals = shots_df[shots_df["is_goal"] == 1]
        non_goals = shots_df[shots_df["is_goal"] == 0]
        
        sizes_non_goals = non_goals["custom_xg"].fillna(0) * 900 + 70
        sizes_goals = goals["custom_xg"].fillna(0) * 900 + 120
        
        if not non_goals.empty:
            pitch.scatter(
                non_goals["x"], non_goals["y"],
                s=sizes_non_goals, c="#38bdf8", alpha=0.75,
                edgecolors="#ffffff", linewidth=1.2, ax=ax, label="Tir (Non but)"
            )
        if not goals.empty:
            pitch.scatter(
                goals["x"], goals["y"],
                s=sizes_goals, c="#eab308", marker="*", alpha=0.95,
                edgecolors="#ffffff", linewidth=1.5, ax=ax, label="But Marqué ⚽"
            )
            
        ax.legend(facecolor="#181b20", edgecolor="none", labelcolor="white", loc="upper left")
        ax.set_title(f"Shot Map : {selected_label} | Total xG : {total_xg:.2f}", fontsize=13, color="white", pad=12)
        st.pyplot(fig)
        plt.close(fig)
        
        # Tableau détaillé
        st.markdown("#### Détail des Tirs et Calcul Géométrique (Distance & Angle Al-Kashi) :")
        cols_disp = [
            c for c in [
                "minute", "player.name", "team.name", "distance_to_goal",
                "shot_angle_deg", "body_part", "is_goal", "custom_xg", "shot.statsbomb_xg"
            ] if c in shots_df.columns
        ]
        st.dataframe(shots_df[cols_disp].round(2), width="stretch")

# ==============================================================================
# TAB 3 : MODULE 3 - ANALYSE SPATIALE & TRACKING METRICA
# ==============================================================================
with tab_spatial:
    st.subheader("Module 3 : Analyse Spatiale et Collective (Pass Networks & Tracking 25 FPS)")
    
    subtab1, subtab2 = st.tabs(["🕸️ Réseau de Passes (Pass Network)", "📍 Données de Tracking (Metrica Sports)"])
    
    with subtab1:
        st.markdown("#### Réseau de Passes pondéré par volume d'échanges :")
        team_options = sorted([t for t in events_df["team.name"].dropna().unique()])
        chosen_team = st.selectbox("Choisir une équipe :", team_options)
        
        passes = events_df[(events_df["type.name"] == "Pass") & (events_df["team.name"] == chosen_team)]
        valid_passes = passes[passes.get("pass.outcome.name", pd.Series(index=passes.index, dtype=object)).isna()].copy()
        
        if len(valid_passes) > 20 and "pass.recipient.name" in valid_passes.columns:
            player_locs = valid_passes.groupby("player.name")[["x", "y"]].mean().reset_index()
            player_counts = valid_passes["player.name"].value_counts().to_dict()
            player_locs["count"] = player_locs["player.name"].map(player_counts)
            
            pair_passes = valid_passes.groupby(["player.name", "pass.recipient.name"]).size().reset_index(name="pass_count")
            pair_passes = pair_passes[pair_passes["pass_count"] >= 3]
            
            pair_passes = pair_passes.merge(player_locs[["player.name", "x", "y"]], on="player.name")
            pair_passes = pair_passes.merge(player_locs[["player.name", "x", "y"]], left_on="pass.recipient.name", right_on="player.name", suffixes=("_start", "_end"))
            
            pitch = Pitch(pitch_type="statsbomb", pitch_color="#181b20", line_color="#a0aec0")
            fig, ax = pitch.draw(figsize=(10, 6.5))
            
            for _, row in pair_passes.iterrows():
                pitch.lines(
                    row["x_start"], row["y_start"], row["x_end"], row["y_end"],
                    lw=row["pass_count"] * 0.7, color="#38bdf8", alpha=0.6, ax=ax
                )
            pitch.scatter(
                player_locs["x"], player_locs["y"],
                s=player_locs["count"] * 10 + 80, c="#f97316", edgecolors="#ffffff", lw=1.5, ax=ax
            )
            for _, row in player_locs.iterrows():
                name_short = row["player.name"].split()[-1]
                ax.text(row["x"], row["y"] - 2.5, name_short, color="white", fontsize=8, ha="center", weight="bold")
                
            ax.set_title(f"Pass Network : {chosen_team}", fontsize=13, color="white", pad=12)
            st.pyplot(fig)
            plt.close(fig)
            st.caption("💡 Note : Le réseau est actuellement pondéré par le nombre d'échanges. La pondération par l'Expected Threat (xT) fait partie de la Phase 2.")
        else:
            st.info("Nombre de passes insuffisant pour tracer le réseau.")
            
    with subtab2:
        st.markdown("#### Visualisation Instantanée du Tracking (Metrica Sports - 25 FPS) :")
        st.caption("Positions réelles des 22 joueurs et du ballon projetées sur la grille standardisée 120 × 80.")
        
        tracking_games = available_metrica_games()
        tracking_game = st.selectbox("Match Metrica (indépendant du match StatsBomb) :", tracking_games) if tracking_games else None
        frame_slider = st.slider("Sélectionner la Frame temporelle (1 frame = 0.04s) :", min_value=1, max_value=300, value=50, step=5)
        
        try:
            home_df, away_df, ball_coord = load_metrica_frame(game_id=tracking_game, frame_idx=frame_slider)
            
            p_track = Pitch(pitch_type="statsbomb", pitch_color="#181b20", line_color="#a0aec0")
            fig_track, ax_track = p_track.draw(figsize=(10, 6.5))
            
            # Équipe Home (Bleu)
            p_track.scatter(home_df["x"], home_df["y"], s=180, c="#3b82f6", edgecolors="#ffffff", lw=1.5, ax=ax_track, label="Équipe Domicile")
            for _, r in home_df.iterrows():
                ax_track.text(r["x"], r["y"] + 2, r["player"].replace("Player", ""), color="#38bdf8", fontsize=8, ha="center")
                
            # Équipe Away (Rouge)
            p_track.scatter(away_df["x"], away_df["y"], s=180, c="#ef4444", edgecolors="#ffffff", lw=1.5, ax=ax_track, label="Équipe Extérieure")
            for _, r in away_df.iterrows():
                ax_track.text(r["x"], r["y"] + 2, r["player"].replace("Player", ""), color="#fca5a5", fontsize=8, ha="center")
                
            # Ballon
            if np.isfinite(ball_coord).all():
                p_track.scatter([ball_coord[0]], [ball_coord[1]], s=120, c="#facc15", marker="o", edgecolors="#000000", lw=1.5, ax=ax_track, label="Ballon")
            else:
                st.caption("Position du ballon non disponible pour cette frame.")
            
            ax_track.legend(facecolor="#181b20", edgecolor="none", labelcolor="white", loc="upper left")
            ax_track.set_title(f"Metrica Tracking Sample Game {tracking_game} — Frame {frame_slider} (t = {frame_slider*0.04:.2f}s)", fontsize=13, color="white", pad=12)
            st.pyplot(fig_track)
            plt.close(fig_track)
        except Exception as e:
            st.error(f"Erreur de lecture du tracking : {e}")

# ==============================================================================
# TAB 4 : MODULE 4 - SCOUTING & RECHERCHE JOUEURS (WYSCOUT)
# ==============================================================================
with tab_scouting:
    st.subheader("Module 4 : Base de Données Profilage & Scouting (Wyscout)")
    st.markdown("Consultation des joueurs Wyscout locaux. Le clustering et la similarité restent à développer.")
    
    if wyscout_players is not None:
        col_s1, col_s2, col_s3 = st.columns(3)
        role_filter = col_s1.selectbox("Filtrer par poste :", ["Tous les postes"] + sorted(list(wyscout_players["role"].dropna().unique())))
        country_filter = col_s2.selectbox("Filtrer par pays :", ["Tous les pays"] + sorted(list(wyscout_players["passport_country"].dropna().unique())))
        name_search = col_s3.text_input("Recherche par nom de joueur :", "")
        
        filtered_players = wyscout_players.copy()
        if role_filter != "Tous les postes":
            filtered_players = filtered_players[filtered_players["role"] == role_filter]
        if country_filter != "Tous les pays":
            filtered_players = filtered_players[filtered_players["passport_country"] == country_filter]
        if name_search:
            filtered_players = filtered_players[filtered_players["short_name"].str.contains(name_search, case=False, na=False, regex=False)]
            
        st.dataframe(
            filtered_players[["short_name", "role", "passport_country", "birth_date", "height", "weight", "foot"]].head(100),
            width="stretch"
        )
        st.caption(f"{len(filtered_players):,} joueurs correspondent aux filtres ; {min(len(filtered_players), 100)} lignes affichées.")
    else:
        st.info("Données Wyscout en cours de chargement.")

# ==============================================================================
# TAB 5 : RAPPORT D'AVANCEMENT POUR LE PROFESSEUR
# ==============================================================================
with tab_report:
    st.subheader("Avancement vérifiable — prototype analytique")
    st.markdown("""
    | Composant | État |
    | :--- | :--- |
    | StatsBomb, fiches Wyscout | Loaders implémentés et exécutés |
    | Coordonnées et caractéristiques des tirs | Conversions et variables géométriques implémentées |
    | Modèle xG | Régression logistique ; évaluation groupée par match |
    | Dashboard | Cartes des tirs, réseaux de passes, tracking CSV et filtres joueurs |
    | xT, Pitch Control, clustering, SHAP | À développer |
    """)
    if evaluation is not None:
        st.markdown("#### Résultats hors match — leave-one-match-out")
        labels = {"logistic": "Logistique sans pondération", "logistic_balanced": "Ancienne variante équilibrée",
                  "constant_train_prevalence": "Constante : taux de buts de l'entraînement"}
        st.dataframe(pd.DataFrame(evaluation["metrics"]).T.rename(index=labels).round(4), width="stretch")
        st.caption("Chaque tir est prédit une seule fois par un modèle entraîné sur les autres matchs. "
                   "La constante utilise seulement le taux de buts du pli d'entraînement. "
                   "Les modèles comparés ne font l'objet d'aucune recherche d'hyperparamètres.")
        st.json(evaluation["inventory"])
        calibration_path = ROOT / "reports" / "xg_calibration.png"
        if calibration_path.is_file():
            st.image(str(calibration_path), caption="Calibration descriptive hors match ; petit corpus.")
        st.download_button("Télécharger le protocole et les métriques (JSON)", METRICS_PATH.read_bytes(),
                           file_name="xg_evaluation.json", mime="application/json")
    else:
        st.info("Évaluation absente ou différente du modèle / corpus courant. Exécuter : python -m scripts.evaluate_xg")
    st.markdown("**Prochaines étapes :** élargir le corpus, confirmer les performances sur de nouveaux matchs, "
                "puis développer xT et le profilage explicable.")
