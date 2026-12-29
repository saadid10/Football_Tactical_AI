"""One-page vector PDF tactical sheet generator (Match xG/xT & Player Scouting).

Uses Matplotlib's native `PdfPages` backend (Agg) and `mplsoccer.Pitch` so no
external PDF binary dependency is required. Every figure is closed strictly.
"""

from __future__ import annotations

from datetime import datetime, timezone
import io
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from mplsoccer import Pitch
import numpy as np
import pandas as pd


def _truncate(text: Any, max_len: int = 24) -> str:
    value = str(text or "").strip()
    return value if len(value) <= max_len else value[: max_len - 1] + "…"


def _style_table(table, header_color: str = "#0f172a") -> None:
    table.auto_set_font_size(False)
    table.set_fontsize(7.6)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        cell.set_linewidth(0.5)
        if row == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color="white", weight="bold")
            cell.set_height(0.115)
        else:
            cell.set_facecolor("#f8fafc" if row % 2 == 1 else "#ffffff")
            cell.set_text_props(color="#0f172a")
            cell.set_height(0.098)


def build_match_pdf_bytes(
    match_label: str,
    fixture: pd.Series | dict[str, Any],
    shots_df: pd.DataFrame,
    player_xt_df: pd.DataFrame | None = None,
    corpus_label: str = "StatsBomb",
    kpi_metric_label: str = "Validation xG",
    kpi_metric_value: str = "N/D",
    uses_360: bool = False,
) -> bytes:
    """Render a crisp 1-page A4 landscape PDF summarizing a match's xG, shot map, and xT."""
    home_team = str(fixture["home_team"])
    away_team = str(fixture["away_team"])
    home_score = int(fixture["home_score"])
    away_score = int(fixture["away_score"])

    home_xg = (
        float(shots_df.loc[shots_df["team.name"].eq(home_team), "custom_xg"].sum())
        if not shots_df.empty and "custom_xg" in shots_df.columns
        else 0.0
    )
    away_xg = (
        float(shots_df.loc[shots_df["team.name"].eq(away_team), "custom_xg"].sum())
        if not shots_df.empty and "custom_xg" in shots_df.columns
        else 0.0
    )
    total_shots = int(len(shots_df))
    shot_goals = int(shots_df["is_goal"].sum()) if not shots_df.empty and "is_goal" in shots_df.columns else 0

    buf = io.BytesIO()
    fig = plt.figure(figsize=(11.69, 8.27), facecolor="#ffffff")  # A4 Landscape
    try:
        # Top Header Banner
        ax_head = fig.add_axes([0.03, 0.875, 0.94, 0.095])
        ax_head.set_facecolor("#0f2922")
        ax_head.set_xticks([])
        ax_head.set_yticks([])
        for spine in ax_head.spines.values():
            spine.set_visible(False)

        mode_badge = "MODÈLE xG + STATSBOMB 360" if uses_360 else "MODÈLE xG GÉOMÉTRIQUE"
        ax_head.text(
            0.02,
            0.66,
            f"FOOTBALL TACTICAL AI — FICHE D'ANALYSE DE MATCH ({mode_badge})",
            color="#86efac",
            fontsize=9.5,
            weight="bold",
            transform=ax_head.transAxes,
        )
        ax_head.text(
            0.02,
            0.22,
            f"{home_team}  {home_score} - {away_score}  {away_team}   |   {match_label}",
            color="#ffffff",
            fontsize=13.5,
            weight="bold",
            transform=ax_head.transAxes,
        )
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        ax_head.text(
            0.98,
            0.66,
            f"Corpus : {_truncate(corpus_label, 38)}",
            color="#cbd5e1",
            fontsize=8.5,
            ha="right",
            transform=ax_head.transAxes,
        )
        ax_head.text(
            0.98,
            0.24,
            f"{kpi_metric_label} : {kpi_metric_value}  ·  Export {stamp}",
            color="#e2e8f0",
            fontsize=8.5,
            ha="right",
            transform=ax_head.transAxes,
        )

        # KPI Summary Strip
        ax_kpi = fig.add_axes([0.03, 0.785, 0.94, 0.075])
        ax_kpi.set_facecolor("#f1f5f9")
        ax_kpi.set_xticks([])
        ax_kpi.set_yticks([])
        for spine in ax_kpi.spines.values():
            spine.set_edgecolor("#cbd5e1")

        kpis = [
            ("SCORE OFFICIEL", f"{home_score} - {away_score} ({shot_goals} sur tir)"),
            (f"xG {_truncate(home_team, 16).upper()}", f"{home_xg:.2f} xG"),
            (f"xG {_truncate(away_team, 16).upper()}", f"{away_xg:.2f} xG"),
            ("TIRS ÉVALUÉS", f"{total_shots} tirs (total {home_xg + away_xg:.2f} xG)"),
        ]
        for idx, (k_label, k_val) in enumerate(kpis):
            x_pos = 0.02 + idx * 0.245
            ax_kpi.text(x_pos, 0.65, k_label, color="#475569", fontsize=7.8, weight="bold", transform=ax_kpi.transAxes)
            ax_kpi.text(x_pos, 0.20, k_val, color="#0f172a", fontsize=11.0, weight="bold", transform=ax_kpi.transAxes)

        # Left Panel: Shot Map on StatsBomb Pitch
        ax_pitch = fig.add_axes([0.03, 0.13, 0.47, 0.62])
        pitch = Pitch(pitch_type="statsbomb", pitch_color="#181b20", line_color="#cbd5e1", goal_type="box")
        pitch.draw(ax=ax_pitch)
        if not shots_df.empty and "custom_xg" in shots_df.columns:
            goals = shots_df[shots_df["is_goal"] == 1]
            non_goals = shots_df[shots_df["is_goal"] == 0]
            if not non_goals.empty:
                pitch.scatter(
                    non_goals["x"],
                    non_goals["y"],
                    s=non_goals["custom_xg"].fillna(0) * 650 + 45,
                    c="#38bdf8",
                    alpha=0.78,
                    edgecolors="#ffffff",
                    linewidth=1.0,
                    ax=ax_pitch,
                    label="Tir (non converti)",
                )
            if not goals.empty:
                pitch.scatter(
                    goals["x"],
                    goals["y"],
                    s=goals["custom_xg"].fillna(0) * 650 + 95,
                    c="#eab308",
                    marker="*",
                    alpha=0.95,
                    edgecolors="#ffffff",
                    linewidth=1.2,
                    ax=ax_pitch,
                    label="But sur tir",
                )
            ax_pitch.legend(facecolor="#181b20", edgecolor="none", labelcolor="white", loc="upper left", fontsize=7.5)
        ax_pitch.set_title(
            f"Carte des tirs (120×80) — Total xG : {home_xg + away_xg:.2f}",
            fontsize=10.5,
            weight="bold",
            color="#0f172a",
            pad=8,
        )

        # Top-Right Panel: Top 6 Shots by xG
        ax_t1 = fig.add_axes([0.53, 0.45, 0.44, 0.30])
        ax_t1.axis("off")
        ax_t1.text(
            0.0,
            1.02,
            "Top 6 occasions du match (classées par xG)",
            fontsize=10,
            weight="bold",
            color="#0f172a",
            transform=ax_t1.transAxes,
        )
        if not shots_df.empty and "custom_xg" in shots_df.columns and shots_df["custom_xg"].notna().any():
            top_s = shots_df.dropna(subset=["custom_xg"]).sort_values("custom_xg", ascending=False).head(6)
            rows_s = []
            for _, d in top_s.iterrows():
                rows_s.append(
                    [
                        f"{int(d.get('minute', 0))}'",
                        _truncate(d.get("player.name", ""), 18),
                        _truncate(d.get("team.name", ""), 13),
                        f"{float(d.get('distance_to_goal', 0.0)):.1f} u",
                        "BUT" if int(d.get("is_goal", 0)) == 1 else "Tir",
                        f"{float(d.get('custom_xg', 0.0)):.3f}",
                    ]
                )
            tbl1 = ax_t1.table(
                cellText=rows_s,
                colLabels=["Min", "Joueur", "Équipe", "Dist.", "Issue", "xG"],
                colWidths=[0.09, 0.31, 0.23, 0.13, 0.11, 0.13],
                loc="upper center",
                cellLoc="center",
            )
            _style_table(tbl1)
        else:
            ax_t1.text(0.0, 0.5, "Aucun tir évalué disponible pour ce match.", fontsize=8.5, color="#475569")

        # Bottom-Right Panel: Top 6 xT Contributors
        ax_t2 = fig.add_axes([0.53, 0.12, 0.44, 0.29])
        ax_t2.axis("off")
        ax_t2.text(
            0.0,
            1.02,
            "Top 6 progressions offensives — Expected Threat (xT net)",
            fontsize=10,
            weight="bold",
            color="#0f172a",
            transform=ax_t2.transAxes,
        )
        if player_xt_df is not None and not player_xt_df.empty:
            top_xt = player_xt_df.sort_values("xT_net", ascending=False).head(6)
            rows_xt = []
            for _, d in top_xt.iterrows():
                rows_xt.append(
                    [
                        _truncate(d.get("player.name", ""), 22),
                        _truncate(d.get("team.name", ""), 16),
                        str(int(d.get("actions_reussies", 0))),
                        f"{float(d.get('xT_net', 0.0)):+.4f}",
                    ]
                )
            tbl2 = ax_t2.table(
                cellText=rows_xt,
                colLabels=["Joueur", "Équipe", "Passes/Conduites", "xT net cumulé"],
                colWidths=[0.38, 0.26, 0.18, 0.18],
                loc="upper center",
                cellLoc="center",
            )
            _style_table(tbl2, header_color="#1e3a5f")
        else:
            ax_t2.text(0.0, 0.5, "Grille xT non disponible pour ce corpus.", fontsize=8.5, color="#475569")

        # Methodological Footer
        fig.text(
            0.03,
            0.04,
            "Note méthodologique (Football Tactical AI — Rapport Analytique) : xG estime une probabilité historique conditionnelle sur [0-120]×[0-80] (non causale). "
            "xT somme la valeur territoriale ajoutée des passes et conduites réussies, sans normalisation par temps de jeu.",
            fontsize=7.3,
            color="#475569",
        )

        with PdfPages(buf) as pdf:
            pdf.savefig(fig)
    finally:
        plt.close(fig)

    return buf.getvalue()


def build_player_pdf_bytes(
    target_row: pd.Series,
    similar_df: pd.DataFrame,
    scouting_metadata: dict[str, Any],
    style_names_fr: dict[str, str],
    cluster_table: pd.DataFrame | None = None,
    bio_row: pd.Series | None = None,
    same_cluster_only: bool = False,
) -> bytes:
    """Render a crisp 1-page A4 landscape PDF scouting card for a Wyscout player profile."""
    player_name = str(target_row["short_name"])
    competition = str(target_row["competition"])
    clubs = str(target_row.get("observed_teams", ""))
    cluster_id = int(target_row["cluster"])
    obs_matches = int(target_row["observed_matches"])
    obs_events = int(target_row["events"])

    features = list(scouting_metadata["features"])
    means = np.asarray(scouting_metadata["mean"], dtype=float)
    scales = np.asarray(scouting_metadata["scale"], dtype=float)
    raw_vals = np.asarray([float(target_row[f]) for f in features], dtype=float)
    z_scores = (raw_vals - means) / np.where(scales == 0, 1.0, scales)

    buf = io.BytesIO()
    fig = plt.figure(figsize=(11.69, 8.27), facecolor="#ffffff")
    try:
        # Header Banner
        ax_head = fig.add_axes([0.03, 0.875, 0.94, 0.095])
        ax_head.set_facecolor("#172554")
        ax_head.set_xticks([])
        ax_head.set_yticks([])
        for spine in ax_head.spines.values():
            spine.set_visible(False)

        ax_head.text(
            0.02,
            0.66,
            "FOOTBALL TACTICAL AI — FICHE SCOUTING & SIMILARITÉ DE STYLE (WYSCOUT 2017/18)",
            color="#93c5fd",
            fontsize=9.5,
            weight="bold",
            transform=ax_head.transAxes,
        )
        ax_head.text(
            0.02,
            0.22,
            f"{player_name}   ·   {clubs} ({competition})",
            color="#ffffff",
            fontsize=14.0,
            weight="bold",
            transform=ax_head.transAxes,
        )
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        bio_str = ""
        if bio_row is not None:
            role = bio_row.get("role", "")
            foot = bio_row.get("foot", "")
            country = bio_row.get("passport_country", "")
            bio_str = f"Poste : {role}  ·  Pied : {foot}  ·  Pays : {country}"
        ax_head.text(
            0.98,
            0.66,
            bio_str or f"Profil ID : {target_row.get('profile_id', '')}",
            color="#dbeafe",
            fontsize=8.5,
            ha="right",
            transform=ax_head.transAxes,
        )
        ax_head.text(
            0.98,
            0.24,
            f"Groupe KMeans : Cluster {cluster_id}  ·  Export {stamp}",
            color="#e2e8f0",
            fontsize=8.5,
            ha="right",
            transform=ax_head.transAxes,
        )

        # KPI Strip
        ax_kpi = fig.add_axes([0.03, 0.785, 0.94, 0.075])
        ax_kpi.set_facecolor("#f1f5f9")
        ax_kpi.set_xticks([])
        ax_kpi.set_yticks([])
        for spine in ax_kpi.spines.values():
            spine.set_edgecolor("#cbd5e1")

        top_sim_str = (
            f"{_truncate(similar_df.iloc[0]['short_name'], 15)} ({float(similar_df.iloc[0]['cosine_similarity']):.3f})"
            if not similar_df.empty
            else "N/D"
        )
        kpis = [
            ("GROUPE DE STYLE (KMEANS)", f"Cluster {cluster_id} (k={scouting_metadata['selected_k']})"),
            ("VOLUME OBSERVÉ (2017/18)", f"{obs_matches} matchs · {obs_events:,} événements"),
            ("PROFIL LE PLUS PROCHE", top_sim_str),
            (
                "FILTRE DE COMPARAISON",
                "Même cluster uniquement" if same_cluster_only else "5 championnats (tous clusters)",
            ),
        ]
        for idx, (k_label, k_val) in enumerate(kpis):
            x_pos = 0.02 + idx * 0.245
            ax_kpi.text(x_pos, 0.65, k_label, color="#475569", fontsize=7.8, weight="bold", transform=ax_kpi.transAxes)
            ax_kpi.text(x_pos, 0.20, k_val, color="#0f172a", fontsize=10.5, weight="bold", transform=ax_kpi.transAxes)

        # Left Panel: 12-Feature Standardized Z-Score Horizontal Bar Chart
        ax_bar = fig.add_axes([0.18, 0.14, 0.31, 0.59])
        labels_fr = [_truncate(style_names_fr.get(f, f), 26) for f in features]
        order = np.argsort(z_scores)
        ordered_labels = [labels_fr[i] for i in order]
        ordered_z = z_scores[order]
        colors = ["#0284c7" if val >= 0 else "#f59e0b" for val in ordered_z]

        ax_bar.barh(ordered_labels, ordered_z, color=colors, height=0.64, edgecolor="#0f172a", linewidth=0.4)
        ax_bar.axvline(0.0, color="#334155", linewidth=1.0, linestyle="--")
        ax_bar.set_xlabel("Écart standardisé (z-score vs moyenne des 5 ligues)", fontsize=8.0, color="#0f172a")
        ax_bar.set_title(
            "Signature statistique sur les 12 variables de style", fontsize=9.8, weight="bold", color="#0f172a", pad=8
        )
        ax_bar.tick_params(axis="both", labelsize=7.5, colors="#0f172a")
        ax_bar.grid(axis="x", linestyle=":", alpha=0.5)
        for spine in ("top", "right"):
            ax_bar.spines[spine].set_visible(False)

        # Top-Right Panel: Top 8 Similar Players (Cosine)
        ax_sim = fig.add_axes([0.53, 0.42, 0.44, 0.33])
        ax_sim.axis("off")
        ax_sim.text(
            0.0,
            1.02,
            "Top joueurs au style similaire (Similarité Cosinus)",
            fontsize=10,
            weight="bold",
            color="#0f172a",
            transform=ax_sim.transAxes,
        )
        if not similar_df.empty:
            top_m = similar_df.head(7)
            rows_m = []
            for rank, r in enumerate(top_m.itertuples(index=False), start=1):
                d = r._asdict()
                rows_m.append(
                    [
                        f"#{rank}",
                        _truncate(d.get("short_name", ""), 18),
                        _truncate(d.get("competition", ""), 10),
                        _truncate(d.get("observed_teams", ""), 16),
                        f"C{int(d.get('cluster', 0))}",
                        f"{float(d.get('cosine_similarity', 0.0)):.3f}",
                    ]
                )
            tbl_sim = ax_sim.table(
                cellText=rows_m,
                colLabels=["#", "Joueur", "Ligue", "Club(s)", "Grp", "Cosinus"],
                colWidths=[0.07, 0.29, 0.16, 0.25, 0.09, 0.14],
                loc="upper center",
                cellLoc="center",
            )
            _style_table(tbl_sim, header_color="#172554")
        else:
            ax_sim.text(0.0, 0.5, "Aucun profil similaire disponible.", fontsize=8.5, color="#475569")

        # Bottom-Right Panel: SHAP Cluster Affinity Top Drivers
        ax_shap = fig.add_axes([0.53, 0.12, 0.44, 0.25])
        ax_shap.axis("off")
        ax_shap.text(
            0.0,
            1.02,
            f"Facteurs clés SHAP — Affinité au Cluster {cluster_id}",
            fontsize=10,
            weight="bold",
            color="#0f172a",
            transform=ax_shap.transAxes,
        )
        if cluster_table is not None and not cluster_table.empty:
            top_c = cluster_table.head(5)
            rows_c = []
            for r in top_c.itertuples(index=False):
                d = r._asdict()
                contrib = float(d.get("Contribution SHAP (affinité cluster)", 0.0))
                rows_c.append(
                    [
                        _truncate(d.get("Variable", ""), 26),
                        f"{float(d.get('Valeur observée', 0.0)):.3f}",
                        f"{float(d.get('Écart standardisé (z)', 0.0)):+.2f}",
                        f"{contrib:+.4f}",
                    ]
                )
            tbl_c = ax_shap.table(
                cellText=rows_c,
                colLabels=["Variable de style", "Observé", "Score z", "SHAP affinité"],
                colWidths=[0.46, 0.18, 0.16, 0.20],
                loc="upper center",
                cellLoc="center",
            )
            _style_table(tbl_c, header_color="#0f2922")
        else:
            ax_shap.text(0.0, 0.5, "Décomposition SHAP non chargée.", fontsize=8.5, color="#475569")

        fig.text(
            0.03,
            0.04,
            "Note méthodologique (Football Tactical AI — Scouting Wyscout 2017/18) : fréquences observées par événement (non normalisées par 90 min, sans ajustement de force entre ligues). "
            "Les groupes KMeans et le score cosinus mesurent la proximité statistique de style et doivent être croisés avec l'observation vidéo d'un analyste.",
            fontsize=7.3,
            color="#475569",
        )

        with PdfPages(buf) as pdf:
            pdf.savefig(fig)
    finally:
        plt.close(fig)

    return buf.getvalue()
