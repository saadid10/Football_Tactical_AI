"""Standalone SkillCorner Open Data dashboard; existing app.py remains untouched."""

from __future__ import annotations

import math
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
import pandas as pd
import streamlit as st

from src.skillcorner_loader import (
    DEFAULT_DATA_ROOT,
    build_tracking_index,
    load_dynamic_events,
    load_match_metadata,
    load_phases_of_play,
    load_skillcorner_catalog,
    load_tracking_frame,
    nearest_available_frame,
    summarize_tracking_match,
    tracking_player_rows,
)

st.set_page_config(page_title="Football Tactical AI · SkillCorner", page_icon="⚽", layout="wide")
st.markdown(
    """
    <style>
    :root { --fta-bg:#070B14; --fta-panel:#0F172A; --fta-line:#1E293B; --fta-green:#00E59B; --fta-muted:#94A3B8; }
    #MainMenu, footer, [data-testid="stDecoration"], [data-testid="stDeployButton"] { display:none !important; }
    .stApp { background:radial-gradient(circle at 12% 6%, rgba(0,229,155,.08), transparent 36%), #070B14; color:#F1F5F9; }
    [data-testid="stHeader"] { background:transparent !important; }
    .block-container { max-width:1420px; padding-top:1.4rem; padding-bottom:2.5rem; }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#080E1C,#0A1324); border-right:1px solid rgba(255,255,255,.08); }
    [data-testid="stSidebar"] h2 { color:#F8FAFC; font-size:1.08rem; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#94A3B8; }
    h1,h2,h3 { letter-spacing:-.025em; color:#F8FAFC; }
    .fta-match-card {
      margin:.6rem 0 1.1rem; padding:1rem 1.25rem 1.15rem;
      border:1px solid rgba(56,189,248,.25); border-radius:18px;
      background:linear-gradient(135deg,rgba(15,23,42,.95),rgba(11,20,38,.95));
      box-shadow:0 12px 30px rgba(0,0,0,.36);
    }
    .fta-match-meta { display:flex; justify-content:space-between; gap:1rem; color:#94A3B8; font-size:.82rem; }
    .fta-match-meta strong { color:var(--fta-green); font-weight:700; }
    .fta-scoreboard { display:grid; grid-template-columns:1fr auto 1fr; align-items:center; gap:1.1rem; margin-top:.7rem; }
    .fta-team { display:flex; align-items:center; gap:.65rem; color:#F8FAFC; font-size:1.08rem; font-weight:700; }
    .fta-team.away { justify-content:flex-end; text-align:right; }
    .fta-dot { width:10px; height:10px; flex:0 0 10px; border-radius:50%; background:#00E59B; }
    .fta-dot.away { background:#38BDF8; }
    .fta-score { min-width:130px; text-align:center; color:#00E59B; font-size:1.9rem; font-weight:800; letter-spacing:.06em; }
    .fta-score small { display:block; color:#94A3B8; font-size:.65rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
    div[data-testid="stMetric"] {
      padding:.8rem .95rem; border:1px solid rgba(255,255,255,.08); border-top:2.5px solid #00E59B; border-radius:14px; background:#0F172A;
    }
    div[data-testid="stMetricLabel"] { color:#94A3B8; }
    div[data-testid="stMetricValue"] { color:#F8FAFC; }
    .stButton > button { border:none; border-radius:11px; background:linear-gradient(135deg,#00E59B,#0EA5E9); color:#041218; font-weight:750; }
    .stButton > button:hover { filter:brightness(1.08); color:#041218; }
    [data-testid="stTabs"] [role="tablist"] { gap:.45rem; border-bottom:1px solid #1E293B; }
    [data-testid="stTabs"] button[role="tab"] { padding:.65rem 1rem; border-radius:10px 10px 0 0; color:#94A3B8; }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color:#00E59B; border-bottom:3px solid #00E59B; }
    [data-testid="stDataFrame"] { border:1px solid rgba(255,255,255,.08); border-radius:12px; overflow:hidden; }
    [data-testid="stExpander"] details { border:1px solid rgba(255,255,255,.09); border-radius:12px; background:#0F172A; }
    @media(max-width:720px) { .fta-scoreboard{gap:.4rem}.fta-team{font-size:.84rem}.fta-score{min-width:90px;font-size:1.5rem}.fta-match-meta{flex-direction:column} }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("⚽ Football Tactical AI")
st.caption("Centre d’analyse de match · SkillCorner Open Data")

DATA_ROOT = DEFAULT_DATA_ROOT


@st.cache_data(show_spinner="Lecture du catalogue SkillCorner…")
def cached_catalog(data_root: str):
    return load_skillcorner_catalog(data_root)


@st.cache_data(show_spinner="Indexation des frames du match…", max_entries=4)
def cached_frame_index(path: str, file_size: int, modified_ns: int):
    return build_tracking_index(path)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_metadata(data_root: str, match_id: int):
    return load_match_metadata(match_id, data_root)


@st.cache_data(show_spinner="Lecture des événements…", max_entries=8)
def cached_events(data_root: str, match_id: int, file_size: int, modified_ns: int):
    return load_dynamic_events(match_id, data_root)


@st.cache_data(show_spinner=False, max_entries=8)
def cached_phases(data_root: str, match_id: int, file_size: int, modified_ns: int):
    return load_phases_of_play(match_id, data_root)


@st.cache_data(show_spinner="Calcul du résumé du match (un seul fichier)…", max_entries=4)
def cached_match_summary(data_root: str, path: str, file_size: int, modified_ns: int, match_id: int):
    metadata = cached_metadata(data_root, int(match_id))
    return summarize_tracking_match(path, metadata)


@st.cache_data(show_spinner=False, max_entries=64)
def cached_player_trace(
    path: str,
    file_size: int,
    modified_ns: int,
    match_id: int,
    period_number: int,
    target_frame: int,
    player_id: int,
):
    index = cached_frame_index(path, file_size, modified_ns)
    frame_numbers, _offsets, periods = index
    candidates = [
        frame
        for frame, period in zip(frame_numbers, periods)
        if period == int(period_number) and int(target_frame) - 30 <= frame <= int(target_frame)
    ]
    if not candidates:
        return []
    stride = max(1, len(candidates) // 12)
    sampled = candidates[::stride]
    if sampled[-1] != candidates[-1]:
        sampled.append(candidates[-1])

    metadata = cached_metadata(str(DATA_ROOT), int(match_id))
    trace = []
    for frame_number in sampled:
        record = load_tracking_frame(path, frame_number, index)
        for player in tracking_player_rows(record, metadata):
            if player["player_id"] == int(player_id):
                trace.append((player["x"], player["y"]))
                break
    return trace


def draw_pitch(ax):
    """Draw a 105 x 68 m pitch in SkillCorner's center-origin coordinates."""
    line_color = "#e5f4ed"
    ax.set_facecolor("#176b48")
    for stripe_index in range(7):
        if stripe_index % 2 == 0:
            ax.add_patch(
                Rectangle(
                    (-52.5 + stripe_index * 15, -34), 15, 68,
                    facecolor="#d5f4dc", edgecolor="none", alpha=0.045, zorder=0,
                )
            )
    ax.add_patch(Rectangle((-52.5, -34), 105, 68, fill=False, edgecolor=line_color, linewidth=1.5))
    ax.plot([0, 0], [-34, 34], color=line_color, linewidth=1.0)
    ax.add_patch(Circle((0, 0), 9.15, fill=False, edgecolor=line_color, linewidth=1.0))
    ax.scatter([0], [0], color=line_color, s=10, zorder=3)
    for side in (-1, 1):
        penalty_x = -52.5 if side < 0 else 36.0
        six_x = -52.5 if side < 0 else 47.0
        ax.add_patch(Rectangle((penalty_x, -20.16), 16.5, 40.32, fill=False, edgecolor=line_color, linewidth=1.0))
        ax.add_patch(Rectangle((six_x, -9.16), 5.5, 18.32, fill=False, edgecolor=line_color, linewidth=1.0))
        goal_x = -52.5 if side < 0 else 52.5
        ax.plot([goal_x, goal_x], [-3.66, 3.66], color="#facc15", linewidth=2.0)
    ax.set_xlim(-56, 56)
    ax.set_ylim(-37, 37)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def draw_frame(players, ball, metadata, selected_player_id=None, show_names=False, trace=None):
    fig, ax = plt.subplots(figsize=(11, 7))
    fig.patch.set_facecolor("#0b1710")
    draw_pitch(ax)
    home = metadata.get("home_team") or {}
    away = metadata.get("away_team") or {}
    team_colors = {
        int(home["id"]): "#79e39a",
        int(away["id"]): "#f3c969",
    }
    for team_id, group in players.groupby("team_id", dropna=False):
        color = team_colors.get(team_id, "#cbd5e1")
        ax.scatter(
            group["x"], group["y"], s=95, color=color, edgecolors="white", linewidths=0.9,
            zorder=4, label=group["team_name"].iloc[0],
        )
        if show_names:
            for row in group.itertuples():
                ax.text(row.x, row.y + 1.6, row.name, color="white", fontsize=6.5, ha="center", zorder=6)

    if trace:
        trace_x, trace_y = zip(*trace)
        ax.plot(trace_x, trace_y, color="#fde047", linewidth=2.2, marker=".", markersize=5, zorder=5, label="Trajectoire · 3 s")
    if selected_player_id is not None and not players.empty:
        selected = players.loc[players["player_id"].eq(int(selected_player_id))]
        if not selected.empty:
            ax.scatter(
                selected["x"], selected["y"], s=260, facecolors="none", edgecolors="#fde047",
                linewidths=2.2, marker="o", zorder=7, label="Joueur sélectionné",
            )

    if ball:
        try:
            bx, by = float(ball.get("x")), float(ball.get("y"))
        except (TypeError, ValueError):
            bx = by = math.nan
        if math.isfinite(bx) and math.isfinite(by):
            ax.scatter([bx], [by], s=120, c="#fde047", marker="*", edgecolors="#111827", linewidths=0.8, zorder=8, label="Ballon")
    ax.legend(
        facecolor="#10251a", edgecolor="#42634a", labelcolor="white",
        loc="upper center", bbox_to_anchor=(0.5, -0.015), ncol=3, fontsize=8,
    )
    return fig


try:
    catalog = cached_catalog(str(DATA_ROOT))
except (OSError, ValueError, KeyError) as error:
    st.error(f"Impossible de charger les matchs SkillCorner : {error}")
    st.stop()

if catalog.empty:
    st.warning("Aucun match complet trouvé.")
    st.stop()

st.sidebar.title("Réglages du match")
st.sidebar.caption("Sélectionnez la rencontre, la période et le mode de navigation.")
selected_label = st.sidebar.selectbox("Match", catalog["label"].tolist(), key="skillcorner_match")
match_row = catalog.loc[catalog["label"].eq(selected_label)].iloc[0]
match_id = int(match_row["match_id"])
tracking_path = Path(match_row["tracking_path"])
tracking_stat = tracking_path.stat()
metadata = cached_metadata(str(DATA_ROOT), match_id)
events_path = match_row.get("events_path")
phases_path = match_row.get("phases_path")
events_stat = Path(events_path).stat() if events_path else None
phases_stat = Path(phases_path).stat() if phases_path else None

home = metadata.get("home_team") or {}
away = metadata.get("away_team") or {}
home_name = home.get("short_name") or home.get("name") or "Domicile"
away_name = away.get("short_name") or away.get("name") or "Extérieur"
edition = metadata.get("competition_edition") or {}
competition = edition.get("competition") or {}
season = edition.get("season") or {}
score_home = metadata.get("home_team_score", "N/D")
score_away = metadata.get("away_team_score", "N/D")
competition_name = str(competition.get("name", "A-League"))
season_name = str(season.get("name", "2024/2025"))
match_date = str(metadata.get("date_time", ""))[:10] or "Date inconnue"
st.markdown(
    f"""
    <section class="fta-match-card">
      <div class="fta-match-meta">
        <strong>{escape(competition_name)} · {escape(season_name)}</strong>
        <span>{escape(match_date)} · Tracking 10 images/s</span>
      </div>
      <div class="fta-scoreboard">
        <div class="fta-team"><span class="fta-dot"></span>{escape(home_name)}</div>
        <div class="fta-score">{escape(str(score_home))} : {escape(str(score_away))}<small>Score source</small></div>
        <div class="fta-team away">{escape(away_name)}<span class="fta-dot away"></span></div>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)
st.caption("Données SkillCorner historiques de l’échantillon fourni ; les matchs actuels ne sont pas inclus.")
col1, col2, col3 = st.columns(3)
col1.metric("Joueurs dans le roster", f"{len(metadata.get('players') or [])}")
col2.metric("Compétition", competition_name)
col3.metric("Saison", season_name)
st.info(
    "Guide : sélectionnez une rencontre à gauche, ouvrez **Terrain** pour animer le tracking 10 FPS, "
    "puis **Joueurs & rapport** ou **Événements** pour les analyses complémentaires."
)

try:
    frame_index = cached_frame_index(str(tracking_path), tracking_stat.st_size, tracking_stat.st_mtime_ns)
except (OSError, ValueError) as error:
    st.error(f"Impossible d'indexer ce tracking : {error}")
    st.stop()

all_frames, _all_offsets, all_periods = frame_index
period_options = sorted({int(period) for period in all_periods if int(period) > 0})
if not period_options:
    st.error("Aucune période exploitable trouvée dans le fichier tracking.")
    st.stop()
period_number = st.sidebar.selectbox(
    "Période", period_options, format_func=lambda value: f"Mi-temps {value}",
    key=f"skillcorner_period_{match_id}",
)
period_frames = [frame for frame, period in zip(all_frames, all_periods) if period == int(period_number)]
if not period_frames:
    st.error(f"Aucune frame disponible pour la période {period_number}.")
    st.stop()

if events_path:
    events = cached_events(str(DATA_ROOT), match_id, events_stat.st_size, events_stat.st_mtime_ns)
else:
    events = pd.DataFrame()
if phases_path:
    phases = cached_phases(str(DATA_ROOT), match_id, phases_stat.st_size, phases_stat.st_mtime_ns)
else:
    phases = pd.DataFrame()

period_events = events.copy()
if not period_events.empty and "period" in period_events:
    period_events = period_events.loc[period_events["period"].eq(int(period_number))]

event_types = sorted(period_events["event_type"].dropna().astype(str).unique()) if "event_type" in period_events else []
selected_event_type = st.sidebar.selectbox(
    "Type d’action", ["Tous"] + event_types,
    key=f"skillcorner_event_type_{match_id}_{period_number}",
)
teams = sorted(period_events["team_shortname"].dropna().astype(str).unique()) if "team_shortname" in period_events else []
selected_team = st.sidebar.selectbox(
    "Équipe", ["Toutes"] + teams,
    key=f"skillcorner_event_team_{match_id}_{period_number}",
)
filtered_events = period_events
if selected_event_type != "Tous" and "event_type" in filtered_events:
    filtered_events = filtered_events.loc[filtered_events["event_type"].astype(str).eq(selected_event_type)]
if selected_team != "Toutes" and "team_shortname" in filtered_events:
    filtered_events = filtered_events.loc[filtered_events["team_shortname"].astype(str).eq(selected_team)]

navigation_mode = st.sidebar.radio(
    "Mode de navigation", ["Frame / lecture", "Événement"],
    key=f"skillcorner_navigation_{match_id}_{period_number}",
)
selected_event = None
play_key = f"skillcorner_playing_{match_id}_{period_number}"
frame_key = f"skillcorner_frame_{match_id}_{period_number}"
speed_key = f"skillcorner_speed_{match_id}_{period_number}"
st.session_state.setdefault(play_key, False)

if navigation_mode == "Événement" and not filtered_events.empty:
    valid_events = filtered_events.loc[filtered_events["frame_start"].notna()].copy() if "frame_start" in filtered_events else pd.DataFrame()
    if not valid_events.empty:
        event_labels = {}
        for row_index, row in valid_events.iterrows():
            event_labels[row_index] = (
                f"{row.get('time_start', '')} · {row.get('event_type', '')} "
                f"{row.get('event_subtype', '')} · {row.get('player_name', '')} "
                f"({row.get('team_shortname', '')})"
            )
        chosen_index = st.sidebar.selectbox(
            "Choisir une action", valid_events.index.tolist(), format_func=event_labels.get,
            key=f"skillcorner_event_{match_id}_{period_number}",
        )
        selected_event = valid_events.loc[chosen_index]

st.sidebar.divider()
st.sidebar.caption("Données historiques de l’échantillon SkillCorner — pas de matchs en direct.")


def render_tracking_frame(requested_frame: int, *, is_playing: bool = False):
    actual_frame = nearest_available_frame(period_frames, requested_frame)
    try:
        frame_record = load_tracking_frame(str(tracking_path), actual_frame, frame_index)
    except (OSError, KeyError, ValueError) as error:
        st.error(f"Lecture de la frame impossible : {error}")
        return

    player_rows = tracking_player_rows(frame_record, metadata)
    players = pd.DataFrame(
        player_rows,
        columns=["player_id", "name", "team_id", "team_name", "role", "x", "y", "is_detected"],
    )
    ball = frame_record.get("ball_data") or {}
    possession = frame_record.get("possession") or {}
    player_labels = {}
    for player in metadata.get("players") or []:
        try:
            player_id = int(player["id"])
        except (KeyError, TypeError, ValueError):
            continue
        team_id = player.get("team_id")
        team = home_name if team_id == home.get("id") else away_name if team_id == away.get("id") else "Équipe inconnue"
        role = (player.get("player_role") or {}).get("acronym", "")
        player_labels[player_id] = f"{player.get('short_name') or player_id} · {role} · {team}"

    detected_count = int(players["is_detected"].sum()) if not players.empty else 0
    metric1, metric2, metric3, metric4 = st.columns(4)
    timestamp_label = frame_record.get("timestamp") or "horodatage N/D"
    metric1.metric("Frame · horodatage", f"{actual_frame} · {timestamp_label}")
    metric2.metric("Joueurs positionnés", f"{len(players)}")
    metric3.metric("Détectés à l’image", f"{detected_count}/{len(players)}")
    possession_group = possession.get("group")
    possession_player = possession.get("player_id")
    if possession_player is not None:
        possessor = player_labels.get(int(possession_player), f"Joueur {possession_player}")
    elif possession_group:
        possessor = str(possession_group)
    else:
        possessor = "Non renseignée"
    metric4.metric("Possession source", possessor)

    if players.empty:
        st.warning("Aucun joueur avec des coordonnées valides dans cette frame.")
    else:
        selected_player_id = None
        if player_labels:
            player_options = sorted(player_labels)
            active_ids = [int(value) for value in players["player_id"] if int(value) in player_labels]
            default_player_id = active_ids[0] if active_ids else player_options[0]
            selected_player_id = st.selectbox(
                "Joueur à suivre :", player_options,
                index=player_options.index(default_player_id),
                format_func=player_labels.get,
                key=f"skillcorner_player_{match_id}",
            )
        show_names = st.checkbox("Afficher les noms sur le terrain", value=False, key=f"skillcorner_names_{match_id}")
        show_trace = st.checkbox("Tracer les 3 secondes précédentes du joueur choisi", value=True, key=f"skillcorner_trace_{match_id}")
        trace = []
        if show_trace and selected_player_id is not None and not is_playing:
            trace = cached_player_trace(
                str(tracking_path), tracking_stat.st_size, tracking_stat.st_mtime_ns,
                match_id, int(period_number), actual_frame, int(selected_player_id),
            )
        elif show_trace and is_playing:
            st.caption("La trajectoire reste masquée pendant la lecture pour garder l’animation fluide.")
        fig = draw_frame(players, ball, metadata, selected_player_id, show_names, trace)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    if not phases.empty and {"frame_start", "frame_end"}.issubset(phases.columns):
        active_phases = phases.loc[
            phases["frame_start"].le(actual_frame) & phases["frame_end"].ge(actual_frame)
        ]
        if "period" in active_phases:
            active_phases = active_phases.loc[active_phases["period"].eq(int(period_number))]
        if not active_phases.empty:
            phase_columns = [
                column for column in (
                    "team_in_possession_shortname",
                    "team_in_possession_phase_type",
                    "team_out_of_possession_phase_type",
                    "time_start",
                    "time_end",
                    "team_possession_lead_to_shot",
                    "team_possession_lead_to_goal",
                ) if column in active_phases.columns
            ]
            st.markdown("#### Phase de jeu qui contient cette frame")
            st.dataframe(active_phases[phase_columns], hide_index=True, width="stretch")


tab_pitch, tab_players, tab_events = st.tabs(
    ["⚽ Terrain", "👥 Joueurs & rapport", "📊 Événements"]
)

with tab_pitch:
    if selected_event is not None:
        st.session_state[play_key] = False
        requested_frame = int(selected_event["frame_start"])
        actual_frame = nearest_available_frame(period_frames, requested_frame)
        st.info(
            f"Événement choisi : {selected_event.get('event_type', '')} · "
            f"{selected_event.get('player_name', '')} · frame source {requested_frame}. "
            f"Frame tracking affichée : {actual_frame}."
        )
        render_tracking_frame(requested_frame)
    else:
        if navigation_mode == "Événement":
            st.warning("Aucun événement filtré avec une frame. Passez en sélection manuelle pour lire le tracking.")
        st.caption("Le schéma animé est reconstruit à partir des positions tracking ; ce n’est pas la vidéo du match.")
        first_frame, last_frame = int(period_frames[0]), int(period_frames[-1])
        default_init_frame = first_frame
        if not period_events.empty and "frame_start" in period_events and period_events["frame_start"].notna().any():
            default_init_frame = nearest_available_frame(period_frames, int(period_events["frame_start"].dropna().iloc[0]))
        elif len(period_frames) > 120:
            default_init_frame = int(period_frames[120])
        st.session_state.setdefault(frame_key, default_init_frame)
        if first_frame == last_frame:
            st.caption(f"Une seule frame disponible dans cette période : {first_frame}.")
        else:
            control_play, control_speed = st.columns([1, 2])
            play_label = "⏸ Mettre en pause" if st.session_state.get(play_key, False) else "▶ Lancer l’animation"
            if control_play.button(play_label, key=f"skillcorner_play_button_{match_id}_{period_number}"):
                currently_playing = bool(st.session_state.get(play_key, False))
                if not currently_playing and int(st.session_state.get(frame_key, first_frame)) >= last_frame:
                    st.session_state[frame_key] = first_frame
                st.session_state[play_key] = not currently_playing
                st.rerun()
            speed_label = control_speed.selectbox(
                "Vitesse de lecture :", ["0,5×", "1×", "2×"], index=1,
                key=speed_key,
            )
            frame_steps = {"0,5×": 5, "1×": 5, "2×": 10}
            speed_intervals = {"0,5×": "1s", "1×": "500ms", "2×": "500ms"}
            run_every = speed_intervals[speed_label] if st.session_state.get(play_key, False) else None

            @st.fragment(run_every=run_every)
            def tracking_playback():
                if st.session_state.get(play_key, False):
                    current_frame = int(st.session_state.get(frame_key, first_frame))
                    next_frame = current_frame + frame_steps.get(speed_label, 5)
                    st.session_state[frame_key] = first_frame if next_frame > last_frame else next_frame
                requested_frame = int(
                    st.slider(
                        "Timeline · frame tracking (10 images par seconde)",
                        min_value=first_frame,
                        max_value=last_frame,
                        step=1,
                        key=frame_key,
                    )
                )
                if st.session_state.get(play_key, False):
                    progress = (requested_frame - first_frame) / max(1, last_frame - first_frame)
                    st.progress(progress, text=f"Lecture · frame {requested_frame:,} / {last_frame:,}")
                render_tracking_frame(requested_frame, is_playing=bool(st.session_state.get(play_key, False)))

            tracking_playback()

with tab_events:
    st.subheader("Actions et événements")
    if filtered_events.empty:
        st.info("Aucun événement ne correspond à ces filtres.")
    else:
        display_columns = [
            column for column in (
                "time_start", "minute_start", "event_type", "event_subtype",
                "player_name", "team_shortname", "lead_to_shot", "lead_to_goal", "xthreat",
            ) if column in filtered_events.columns
        ]
        st.dataframe(
            filtered_events[display_columns].reset_index(drop=True),
            hide_index=True,
            width="stretch",
            height=360,
        )

with tab_players:
    st.subheader("Joueurs et résumé du match")
    st.caption(
        "Le premier calcul parcourt uniquement le tracking de ce match (environ 80–100 MB), "
        "puis le résultat est mis en cache. Il ne charge pas les 20 matchs ensemble."
    )
    summary_key = f"skillcorner_summary_ready_{match_id}"
    if st.button("Calculer le résumé de ce match", key=f"skillcorner_summary_button_{match_id}"):
        st.session_state[summary_key] = True

    if st.session_state.get(summary_key, False):
        summary = cached_match_summary(
            str(DATA_ROOT),
            str(tracking_path),
            tracking_stat.st_size,
            tracking_stat.st_mtime_ns,
            match_id,
        )
        sum_col1, sum_col2, sum_col3 = st.columns(3)
        sum_col1.metric("Frames des deux périodes", f"{summary['indexed_frames']:,}")
        sum_col2.metric("Joueurs suivis dans le roster", f"{sum(row['observations'] > 0 for row in summary['players'])}")
        sum_col3.metric("Positions hors terrain écartées", f"{summary['out_of_pitch_observations']:,}")
        st.caption(
            f"Frames disponibles par période : "
            f"{summary['period_frames'].get(1, 0):,} en première mi-temps et "
            f"{summary['period_frames'].get(2, 0):,} en deuxième mi-temps."
        )

        team_table = pd.DataFrame(summary["teams"])
        if not team_table.empty:
            team_table = team_table.rename(
                columns={
                    "team_name": "Équipe",
                    "mean_length_m": "Longueur moyenne (m)",
                    "mean_width_m": "Largeur moyenne (m)",
                    "frames_with_8plus_players": "Frames avec 8+ joueurs",
                }
            )
            st.markdown("#### Écartement géométrique moyen des équipes")
            st.dataframe(
                team_table[["Équipe", "Longueur moyenne (m)", "Largeur moyenne (m)", "Frames avec 8+ joueurs"]].round(1),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Longueur et largeur = étendue des positions des joueurs observés dans chaque frame. "
                "C'est un résumé géométrique, pas une note de qualité tactique ni une formation fixe."
            )

        player_table = pd.DataFrame(summary["players"])
        player_table = player_table.loc[player_table["observations"].gt(0)].copy()
        if not player_table.empty:
            player_table = player_table.sort_values(["team_name", "name"])
            display_players = player_table.rename(
                columns={
                    "name": "Joueur",
                    "team_name": "Équipe",
                    "role": "Poste",
                    "minutes_played": "Minutes jouées (source)",
                    "observations": "Frames suivies",
                    "detected_pct": "Détection à l'image (%)",
                    "mean_x": "Position moyenne X (m)",
                    "mean_y": "Position moyenne Y (m)",
                }
            )
            st.markdown("#### Tableau des joueurs")
            st.dataframe(
                display_players[
                    [
                        "Joueur", "Équipe", "Poste", "Minutes jouées (source)",
                        "Frames suivies", "Détection à l'image (%)",
                        "Position moyenne X (m)", "Position moyenne Y (m)",
                    ]
                ].round(1),
                hide_index=True,
                width="stretch",
                height=360,
            )

            player_options = {
                int(row.player_id): f"{row.name} · {row.team_name} · {row.role or 'poste N/D'}"
                for row in player_table.itertuples()
            }
            selected_summary_player = st.selectbox(
                "Choisir un joueur pour sa fiche :",
                sorted(player_options),
                format_func=player_options.get,
                key=f"skillcorner_summary_player_{match_id}",
            )
            selected_row = next(
                row for row in summary["players"] if int(row["player_id"]) == int(selected_summary_player)
            )
            player_metrics = st.columns(4)
            minutes = selected_row["minutes_played"]
            player_metrics[0].metric(
                "Minutes jouées (source)",
                f"{float(minutes):.1f}" if minutes is not None and pd.notna(minutes) else "N/D",
            )
            player_metrics[1].metric("Frames suivies", f"{selected_row['observations']:,}")
            detected_pct = selected_row["detected_pct"]
            player_metrics[2].metric(
                "Détection à l'image",
                f"{detected_pct:.1f} %" if detected_pct is not None else "N/D",
            )
            mean_position = (
                f"X {selected_row['mean_x']:.1f} · Y {selected_row['mean_y']:.1f} m"
                if selected_row["mean_x"] is not None
                else "N/D"
            )
            player_metrics[3].metric("Position moyenne", mean_position)

            heatmap = np.asarray(selected_row["heatmap"], dtype=float)
            heatmap_total = float(heatmap.sum())
            if heatmap_total > 0:
                fig_heat, ax_heat = plt.subplots(figsize=(9, 5.8))
                fig_heat.patch.set_facecolor("#101820")
                image = ax_heat.imshow(
                    100.0 * heatmap / heatmap_total,
                    extent=(-summary["pitch_length"] / 2, summary["pitch_length"] / 2,
                            -summary["pitch_width"] / 2, summary["pitch_width"] / 2),
                    origin="lower",
                    cmap="YlOrRd",
                    interpolation="nearest",
                    alpha=0.78,
                    zorder=0,
                )
                draw_pitch(ax_heat)
                colorbar = fig_heat.colorbar(image, ax=ax_heat, fraction=0.035, pad=0.02)
                colorbar.set_label("% des frames du joueur", color="white")
                colorbar.ax.yaxis.set_tick_params(color="white")
                plt.setp(colorbar.ax.get_yticklabels(), color="white")
                st.markdown("#### Zones d'occupation du joueur")
                st.pyplot(fig_heat, width="stretch")
                plt.close(fig_heat)
                st.caption(
                    "La couleur montre la part des positions suivies dans chaque zone, "
                    "pas les touches de balle ni la qualité des actions."
                )

            if not events.empty and "player_id" in events and "event_type" in events:
                player_events = events.loc[events["player_id"].eq(int(selected_summary_player))]
                if not player_events.empty:
                    event_counts = (
                        player_events.groupby("event_type")
                        .size()
                        .sort_values(ascending=False)
                        .rename("Nombre de lignes source")
                        .rename_axis("Type SkillCorner")
                        .reset_index()
                    )
                    st.markdown("#### Événements de ce joueur dans la source")
                    st.dataframe(event_counts, hide_index=True, width="stretch")
                    st.caption(
                        "Ce sont des occurrences dans le fichier d'événements, pas une note ni forcément "
                        "le nombre de passes réussies."
                    )
        else:
            st.info("Aucune position joueur valide à résumer pour ce match.")

st.caption(
    "Lecture prudente : le terrain utilise des coordonnées en mètres centrées au milieu du terrain. "
    "Les événements, phases et tracking restent les données source SkillCorner ; cette page ne calcule pas "
    "un nouveau xG et ne prétend pas suivre un match en direct."
)
