import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mplsoccer import Pitch
from pathlib import Path
import joblib

# Modules internes
from src.data_loader import load_match_catalog, load_events, STATSBOMB
from src.features import extract_shots_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "xg_baseline.joblib"

st.set_page_config(
    page_title="Football Tactical AI",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Header
st.title("⚽ Football Tactical AI")
st.markdown(
    "**Système d'Aide à la Décision Tactique au Football** | *Projet 5ème Année IADATA*\n\n"
    "👨‍💻 **Équipe :** Saad-Eddine ID HAISSOUN · Ziad ZARHOUN · Mahdi ELMESKINI"
)
st.divider()

# Vérification des données
if not STATSBOMB.is_dir() or not (STATSBOMB / "matches").is_dir():
    st.warning("⚠️ Les données StatsBomb ne sont pas encore présentes dans `open-data/`.")
    st.info("Exécutez `python scripts/download_statsbomb_starter.py` pour récupérer les matchs de démonstration.")
    st.stop()

@st.cache_data
def get_catalog():
    return load_match_catalog()

@st.cache_data
def get_events(match_id: int):
    return load_events(match_id)

@st.cache_resource
def get_xg_model():
    if MODEL_PATH.is_file():
        return joblib.load(MODEL_PATH)
    return None

try:
    catalog = get_catalog()
    xg_model = get_xg_model()
except Exception as e:
    st.error(f"Erreur de chargement : {e}")
    st.stop()

# Barre latérale (Sidebar) - Filtres
st.sidebar.header("🔍 Sélection du Match")

competitions = sorted(catalog["competition"].dropna().unique())
selected_comp = st.sidebar.selectbox("Compétition", competitions)

comp_df = catalog[catalog["competition"] == selected_comp]
seasons = sorted(comp_df["season"].dropna().unique())
selected_season = st.sidebar.selectbox("Saison", seasons)

season_df = comp_df[comp_df["season"] == selected_season]

# Dictionnaire label -> match_id
match_options = dict(zip(season_df["label"], season_df["match_id"]))
selected_label = st.sidebar.selectbox("Match", list(match_options.keys()))
match_id = match_options[selected_label]

events_df = get_events(match_id)

# Filtre par équipe
all_teams = ["Toutes les équipes"] + sorted([t for t in events_df["team.name"].dropna().unique()])
selected_team = st.sidebar.selectbox("Équipe", all_teams)

if selected_team != "Toutes les équipes":
    filtered_events = events_df[events_df["team.name"] == selected_team].copy()
else:
    filtered_events = events_df.copy()

# Extraction des tirs avec variables géométriques
shots_df = extract_shots_features(filtered_events)

# Prédiction avec notre propre modèle xG
if xg_model is not None and not shots_df.empty:
    feat_cols = ["distance_to_goal", "shot_angle_deg", "is_header", "is_penalty"]
    shots_df["custom_xg"] = xg_model.predict_proba(shots_df[feat_cols])[:, 1]
else:
    if not shots_df.empty:
        shots_df["custom_xg"] = shots_df["shot.statsbomb_xg"] if "shot.statsbomb_xg" in shots_df.columns else 0.1

passes_df = filtered_events[filtered_events["type.name"] == "Pass"].copy()
goals_count = int(shots_df["is_goal"].sum()) if not shots_df.empty else 0
total_custom_xg = shots_df["custom_xg"].sum() if not shots_df.empty else 0.0

# Métriques rapides (KPIs)
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Événements", f"{len(filtered_events):,}")
col2.metric("Passes", f"{len(passes_df):,}")
col3.metric("Tirs tentés", f"{len(shots_df)}")
col4.metric("Buts réels", f"{goals_count} ⚽")
col5.metric("Expected Goals (xG)", f"{total_custom_xg:.2f}")

st.markdown("---")

# Onglets principaux
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Carte des Tirs (xG)",
    "🕸️ Réseau de Passes (Module 3)",
    "📋 Données Détaillées",
    "🤖 Modèle xG & Explications"
])

# TAB 1: Shot Map
with tab1:
    st.subheader("Visualisation spatiale des tirs & xG")
    if shots_df.empty:
        st.info("Aucun tir pour cette sélection.")
    else:
        pitch = Pitch(pitch_type="statsbomb", pitch_color="#181b20", line_color="#a0aec0", goal_type="box")
        fig, ax = pitch.draw(figsize=(10, 6.5))
        
        goals = shots_df[shots_df["is_goal"] == 1]
        non_goals = shots_df[shots_df["is_goal"] == 0]
        
        # Taille proportionnelle au xG
        sizes_non_goals = non_goals["custom_xg"] * 800 + 70
        sizes_goals = goals["custom_xg"] * 800 + 100
        
        if not non_goals.empty:
            pitch.scatter(
                non_goals["x"], non_goals["y"],
                s=sizes_non_goals, c="#3b82f6", alpha=0.75,
                edgecolors="#ffffff", linewidth=1.2, ax=ax, label="Tir (Non but)"
            )
        if not goals.empty:
            pitch.scatter(
                goals["x"], goals["y"],
                s=sizes_goals, c="#eab308", marker="*", alpha=0.95,
                edgecolors="#ffffff", linewidth=1.5, ax=ax, label="But ⚽"
            )
            
        ax.legend(facecolor="#181b20", edgecolor="none", labelcolor="white", loc="upper left")
        ax.set_title(f"Shot Map : {selected_label} | xG Total : {total_custom_xg:.2f}", fontsize=13, color="white", pad=12)
        st.pyplot(fig)
        plt.close(fig)

# TAB 2: Pass Network
with tab2:
    st.subheader("Réseau de Passes (Pass Network)")
    if selected_team == "Toutes les équipes":
        st.info("💡 Veuillez sélectionner une équipe spécifique dans la barre latérale pour afficher son réseau de passes.")
    else:
        # Filtrer passes réussies de l'équipe (sans pass.outcome.name)
        team_passes = passes_df[passes_df["pass.outcome.name"].isna()].copy()
        
        if len(team_passes) > 20 and "pass.recipient.name" in team_passes.columns:
            # Position moyenne de chaque joueur
            player_locs = team_passes.groupby("player.name")[["x", "y"]].mean().reset_index()
            player_counts = team_passes["player.name"].value_counts().to_dict()
            player_locs["count"] = player_locs["player.name"].map(player_counts)
            
            # Échanges de passes entre paires
            pair_passes = team_passes.groupby(["player.name", "pass.recipient.name"]).size().reset_index(name="pass_count")
            pair_passes = pair_passes[pair_passes["pass_count"] >= 3] # Minimum 3 passes
            
            # Fusion des coordonnées
            pair_passes = pair_passes.merge(player_locs[["player.name", "x", "y"]], on="player.name")
            pair_passes = pair_passes.merge(player_locs[["player.name", "x", "y"]], left_on="pass.recipient.name", right_on="player.name", suffixes=("_start", "_end"))
            
            pitch = Pitch(pitch_type="statsbomb", pitch_color="#181b20", line_color="#a0aec0")
            fig, ax = pitch.draw(figsize=(10, 6.5))
            
            # Dessiner les lignes d'échanges
            for _, row in pair_passes.iterrows():
                pitch.lines(
                    row["x_start"], row["y_start"], row["x_end"], row["y_end"],
                    lw=row["pass_count"] * 0.8, color="#38bdf8", alpha=0.6, ax=ax
                )
                
            # Dessiner les nœuds joueurs
            pitch.scatter(
                player_locs["x"], player_locs["y"],
                s=player_locs["count"] * 12 + 100, c="#f97316", edgecolors="#ffffff", lw=1.5, ax=ax
            )
            for _, row in player_locs.iterrows():
                name_short = row["player.name"].split()[-1]
                ax.text(row["x"], row["y"] - 2.5, name_short, color="white", fontsize=8, ha="center", weight="bold")
                
            ax.set_title(f"Réseau de Passes : {selected_team}", fontsize=13, color="white", pad=12)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Données insuffisantes pour tracer le réseau de passes.")

# TAB 3: Data Table
with tab3:
    st.subheader("Détail des tirs et valeurs xG")
    if not shots_df.empty:
        cols_disp = [
            c for c in [
                "minute", "player.name", "team.name", "distance_to_goal",
                "shot_angle_deg", "body_part", "is_goal", "custom_xg", "shot.statsbomb_xg"
            ] if c in shots_df.columns
        ]
        shots_display = shots_df[cols_disp].copy()
        if "distance_to_goal" in shots_display.columns:
            shots_display["distance_to_goal"] = shots_display["distance_to_goal"].round(1)
        if "shot_angle_deg" in shots_display.columns:
            shots_display["shot_angle_deg"] = shots_display["shot_angle_deg"].round(1)
        if "custom_xg" in shots_display.columns:
            shots_display["custom_xg"] = shots_display["custom_xg"].round(3)
        if "shot.statsbomb_xg" in shots_display.columns:
            shots_display["shot.statsbomb_xg"] = shots_display["shot.statsbomb_xg"].round(3)
            
        st.dataframe(shots_display, use_container_width=True)
        
        csv_bytes = shots_display.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Télécharger le tableau des tirs (CSV)", csv_bytes, f"shots_{match_id}.csv", "text/csv")

# TAB 4: Model info
with tab4:
    st.subheader("Modèle Prédictif xG (Baseline Régression Logistique)")
    if xg_model is not None:
        st.success("✅ Modèle chargé depuis `models/xg_baseline.joblib` (ROC-AUC : ~0.817)")
        features_list = ["distance_to_goal", "shot_angle_deg", "is_header", "is_penalty"]
        coefs = pd.DataFrame({
            "Variable (Feature)": features_list,
            "Impact (Coefficient)": xg_model.coef_[0]
        }).sort_values(by="Impact (Coefficient)", ascending=False)
        st.table(coefs)
        st.caption(
            "💡 Interprétation : Plus la distance est grande, plus l'impact est négatif (difficile de marquer de loin). "
            "Plus l'angle d'ouverture est grand, plus la chance de marquer augmente."
        )
    else:
        st.info("Le modèle sera entraîné et sauvegardé dès l'exécution de `notebooks/01_exploration_and_xg_baseline.ipynb`.")
