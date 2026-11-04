import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mplsoccer import Pitch
from pathlib import Path

# Importer les fonctions de chargement
from src.data_loader import load_match_catalog, load_events, STATSBOMB

st.set_page_config(
    page_title="Football Tactical AI",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Header
st.title("⚽ Football Tactical AI")
st.markdown(
    "**Système d'Aide à la Décision Tactique au Football** | *IADATA - Projet 5ème Année*\n\n"
    "👨‍💻 **Équipe :** Saad-Eddine ID HAISSOUN · Ziad ZARHOUN · Mahdi ELMESKINI"
)
st.divider()

# Vérification de l'état des données
if not STATSBOMB.is_dir() or not (STATSBOMB / "matches").is_dir():
    st.warning("⏳ Le dossier `open-data` (StatsBomb) est en cours de téléchargement ou introuvable.")
    st.info(
        "Dès que le clone git ou le dézippage de StatsBomb est terminé dans `open-data/`, "
        "rafraîchissez cette page (F5 ou bouton R en haut à droite) pour explorer les matchs !"
    )
    st.stop()

@st.cache_data
def get_catalog():
    return load_match_catalog()

@st.cache_data
def get_events(match_id: int):
    return load_events(match_id)

try:
    with st.spinner("Chargement du catalogue des matchs StatsBomb..."):
        catalog = get_catalog()
except Exception as e:
    st.error(f"Erreur lors du chargement des données : {e}")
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

# Charger les événements du match sélectionné
with st.spinner(f"Chargement des événements du match ({match_id})..."):
    events_df = get_events(match_id)

# Filtre par équipe
all_teams = ["Toutes les équipes"] + sorted([t for t in events_df["team.name"].dropna().unique()])
selected_team = st.sidebar.selectbox("Filtrer par équipe", all_teams)

if selected_team != "Toutes les équipes":
    filtered_events = events_df[events_df["team.name"] == selected_team].copy()
else:
    filtered_events = events_df.copy()

# Métriques globales
total_events = len(filtered_events)
shots_df = filtered_events[filtered_events["type.name"] == "Shot"].copy()
passes_df = filtered_events[filtered_events["type.name"] == "Pass"].copy()
goals_count = int(filtered_events["is_goal"].sum()) if "is_goal" in filtered_events.columns else 0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Événements totaux", f"{total_events:,}")
col2.metric("Passes enregistrées", f"{len(passes_df):,}")
col3.metric("Tirs tentés", f"{len(shots_df)}")
col4.metric("Buts marqués", f"{goals_count} ⚽")

st.markdown("---")

# Onglets principaux
tab1, tab2, tab3 = st.tabs(["🎯 Carte des Tirs (Shot Map)", "📋 Tableau des Événements", "📖 Modules & Roadmap"])

with tab1:
    st.subheader("Visualisation spatiale des tirs")
    
    if len(shots_df) == 0:
        st.info("Aucun tir enregistré pour ce filtre.")
    else:
        # Création du terrain mplsoccer (Système StatsBomb 120 x 80)
        pitch = Pitch(
            pitch_type="statsbomb",
            pitch_color="#1a1d24",
            line_color="#c7d5e0",
            goal_type="box"
        )
        fig, ax = pitch.draw(figsize=(10, 6.5))
        
        # Séparer les buts et les tirs non cadrés / arrêtés
        goals = shots_df[shots_df["is_goal"] == 1]
        non_goals = shots_df[shots_df["is_goal"] == 0]

        # Taille du marqueur basée sur le xG StatsBomb si disponible
        def get_sizes(df_sub):
            if "shot.statsbomb_xg" in df_sub.columns:
                return df_sub["shot.statsbomb_xg"].fillna(0.08) * 600 + 60
            return [100] * len(df_sub)

        # Plot non-buts
        if not non_goals.empty and "x" in non_goals.columns and "y" in non_goals.columns:
            pitch.scatter(
                non_goals["x"],
                non_goals["y"],
                s=get_sizes(non_goals),
                c="#3b82f6",
                alpha=0.7,
                edgecolors="#ffffff",
                linewidth=1,
                ax=ax,
                label="Tir (Non but)"
            )

        # Plot buts
        if not goals.empty and "x" in goals.columns and "y" in goals.columns:
            pitch.scatter(
                goals["x"],
                goals["y"],
                s=get_sizes(goals),
                c="#eab308",
                marker="*",
                alpha=0.95,
                edgecolors="#ffffff",
                linewidth=1.5,
                ax=ax,
                label="But ⚽"
            )

        ax.legend(facecolor="#1a1d24", edgecolor="none", labelcolor="white", loc="upper left")
        ax.set_title(
            f"Shot Map : {selected_label}\n{selected_team}",
            fontsize=13,
            color="white",
            pad=10
        )
        st.pyplot(fig)
        plt.close(fig)

with tab2:
    st.subheader("Exploration des données brutes filtrées")
    
    cols_to_show = [
        c for c in [
            "index", "period", "minute", "second", "type.name",
            "team.name", "player.name", "x", "y",
            "pass.length", "pass.recipient.name",
            "shot.outcome.name", "shot.statsbomb_xg", "is_goal"
        ] if c in filtered_events.columns
    ]
    
    st.dataframe(filtered_events[cols_to_show].head(200), use_container_width=True)
    
    csv_data = filtered_events[cols_to_show].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Télécharger les événements (CSV)",
        data=csv_data,
        file_name=f"events_match_{match_id}.csv",
        mime="text/csv"
    )

with tab3:
    st.subheader("Architecture fonctionnelle (Cahier des charges)")
    st.markdown("""
    | Module | Intitulé | Responsable | Statut |
    | :--- | :--- | :--- | :--- |
    | **Module 1** | **Ingénierie & standardisation** (Extraction JSON, normalisation 120x80) | Saad-Eddine | 🟢 En cours (Phase 1) |
    | **Module 2** | **Modélisation xG & xT** (Supervised ML + Grille 12x8 Markov) | Ziad | ⏳ Prévu Semaines 3-5 |
    | **Module 3** | **Analyse spatiale & collective** (Réseau de passes, Voronoï Metrica) | Saad & Mahdi | ⏳ Prévu Semaines 6-7 |
    | **Module 4** | **Scouting & Explicabilité XAI** (Clustering tactique + SHAP values) | Mahdi & Ziad | ⏳ Prévu Semaines 6-8 |
    """)
