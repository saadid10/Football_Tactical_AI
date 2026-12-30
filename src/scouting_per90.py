"""Per-90 Minutes Wyscout Scouting, Intra-League Z-Score Adjustment, 7 Named Tactical Roles & Dark Radar.

Upgrades the baseline 3-cluster event-share scouting module by:
  1. Reconstructing official minutes played (`official_minutes`, `nineties`) from the 1,826
     Wyscout match sheets (starting XI, exact substitution minutes, red-card exits).
  2. Computing true Per-90 volume & efficiency indicators (`passes_per90`, `progressive_passes_per90`,
     `shots_per90`, `accelerations_per90`, `defensive_duels_per90`, `aerial_duels_per90`, etc.).
  3. Applying intra-league Z-score standardization (`England`, `France`, `Germany`, `Italy`, `Spain`)
     to neutralize league tempo biases during cross-league cosine similarity search.
  4. Partitioning outfield players into 7 position-conditioned tactical archetypes with
     percentile ranks and a Dark Stadium Pro dual-player polar radar comparison chart.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

COMPETITIONS = ("England", "France", "Germany", "Italy", "Spain")

PER90_FEATURES: list[str] = [
    "passes_per90",
    "progressive_passes_per90",
    "pass_accuracy",
    "final_third_per90",
    "crosses_per90",
    "shots_per90",
    "accelerations_per90",
    "defensive_duels_per90",
    "aerial_duels_per90",
    "mean_start_x",
    "wide_share",
]

RADAR_LABELS_FR: dict[str, str] = {
    "passes_per90": "Passes / 90",
    "progressive_passes_per90": "Passes prog. / 90",
    "pass_accuracy": "Précision passes",
    "final_third_per90": "Dernier tiers / 90",
    "crosses_per90": "Centres / 90",
    "shots_per90": "Tirs / 90",
    "accelerations_per90": "Accélérations / 90",
    "defensive_duels_per90": "Duels déf. / 90",
    "aerial_duels_per90": "Duels aériens / 90",
    "mean_start_x": "Hauteur moyenne",
    "wide_share": "Jeu de couloir",
}


def _load_competition_matches(wyscout_dir: Path, competition: str) -> list[dict[str, Any]]:
    json_file = wyscout_dir / "matches" / f"matches_{competition}.json"
    if json_file.is_file():
        return json.loads(json_file.read_text(encoding="utf-8"))
    zip_file = wyscout_dir / "matches.zip"
    if zip_file.is_file():
        with zipfile.ZipFile(zip_file) as zf:
            target = f"matches_{competition}.json"
            for name in zf.namelist():
                if Path(name).name == target:
                    return json.loads(zf.read(name).decode("utf-8"))
    raise FileNotFoundError(f"Wyscout match catalogue missing for {competition}")


def extract_official_minutes(wyscout_dir: Path) -> pd.DataFrame:
    """Reconstruct exact official minutes played per (competition, player_id) across 1,826 matches."""
    minutes_map: dict[tuple[str, int], float] = defaultdict(float)
    starts_map: dict[tuple[str, int], int] = defaultdict(int)
    apps_map: dict[tuple[str, int], int] = defaultdict(int)

    for comp in COMPETITIONS:
        matches = _load_competition_matches(wyscout_dir, comp)
        for match in matches:
            duration_tag = str(match.get("duration", "Regular"))
            match_end = 120.0 if duration_tag in ("ExtraTime", "Penalties") else 90.0
            teams_data = match.get("teamsData") or {}
            for td in teams_data.values():
                formation = td.get("formation") or {}
                lineup = formation.get("lineup") or []
                bench = formation.get("bench") or []
                subs = formation.get("substitutions")
                subs_list = subs if isinstance(subs, list) else []

                # Track entry/exit intervals for everyone on the match sheet
                entry_min: dict[int, float] = {}
                exit_min: dict[int, float] = {}
                red_min: dict[int, float] = {}

                for p in lineup:
                    pid = int(p.get("playerId", 0))
                    if not pid:
                        continue
                    entry_min[pid] = 0.0
                    exit_min[pid] = match_end
                    starts_map[(comp, pid)] += 1
                    rc = str(p.get("redCards", "0"))
                    if rc.isdigit() and int(rc) > 0:
                        red_min[pid] = float(min(int(rc), int(match_end)))

                for p in bench:
                    pid = int(p.get("playerId", 0))
                    if not pid:
                        continue
                    rc = str(p.get("redCards", "0"))
                    if rc.isdigit() and int(rc) > 0:
                        red_min[pid] = float(min(int(rc), int(match_end)))

                for sub in subs_list:
                    if not isinstance(sub, dict):
                        continue
                    p_in = int(sub.get("playerIn", 0) or 0)
                    p_out = int(sub.get("playerOut", 0) or 0)
                    s_min = float(max(0, min(int(sub.get("minute", 90) or 90), int(match_end))))
                    if p_out in exit_min:
                        exit_min[p_out] = min(exit_min[p_out], s_min)
                    if p_in:
                        entry_min[p_in] = s_min
                        exit_min.setdefault(p_in, match_end)

                for pid, t0 in entry_min.items():
                    t1 = exit_min.get(pid, match_end)
                    if pid in red_min:
                        t1 = min(t1, red_min[pid])
                    played = max(1.0, t1 - t0) if t1 >= t0 else 1.0
                    minutes_map[(comp, pid)] += played
                    apps_map[(comp, pid)] += 1

    rows = [
        {
            "competition": comp,
            "player_id": pid,
            "official_minutes": round(mins, 1),
            "nineties": round(mins / 90.0, 3),
            "official_appearances": apps_map[(comp, pid)],
            "official_starts": starts_map[(comp, pid)],
        }
        for (comp, pid), mins in minutes_map.items()
    ]
    return pd.DataFrame(rows)


def _name_defender_clusters(centers_df: pd.DataFrame) -> dict[int, str]:
    wide_winner = int(centers_df["wide_share"].idxmax())
    return {
        wide_winner: "Latéral / Piston de Couloir",
        1 - wide_winner: "Stoppeur & Récupérateur Aérien",
    }


def _name_forward_clusters(centers_df: pd.DataFrame) -> dict[int, str]:
    wing_score = (
        centers_df["wide_share"]
        + centers_df["accelerations_per90"]
        + centers_df["crosses_per90"]
        - centers_df["aerial_duels_per90"]
    )
    winger_id = int(wing_score.idxmax())
    return {
        winger_id: "Ailier de Percussion & Dribble",
        1 - winger_id: "Avant-Centre Finisseur / Pivot",
    }


def _name_midfielder_clusters(centers_df: pd.DataFrame) -> dict[int, str]:
    names: dict[int, str] = {}
    remaining = set(centers_df.index.tolist())

    # 1. Offensive creator: highest final_third_per90 + shots_per90 + accelerations_per90
    att_score = centers_df["final_third_per90"] + centers_df["shots_per90"] + 0.8 * centers_df["accelerations_per90"]
    att_id = int(att_score.idxmax())
    names[att_id] = "Créateur Offensif / Milieu Haut"
    remaining.remove(att_id)

    # 2. Deep-lying playmaker / Regista: higher passes_per90 + progressive_passes_per90 + pass_accuracy among remaining
    rem_list = sorted(remaining)
    regista_score = {
        cid: float(
            centers_df.loc[cid, "passes_per90"]
            + centers_df.loc[cid, "progressive_passes_per90"]
            + centers_df.loc[cid, "pass_accuracy"]
        )
        for cid in rem_list
    }
    regista_id = max(rem_list, key=lambda cid: regista_score[cid])
    names[regista_id] = "Meneur Reculé / Regista"
    remaining.remove(regista_id)

    # 3. Remaining midfielder cluster: Box-to-Box / Ball-Winning Midfielder
    b2b_id = next(iter(remaining))
    names[int(b2b_id)] = "Milieu Box-to-Box & Harcèlement"
    return names


def build_per90_tactical_profiles(
    base_profiles: pd.DataFrame,
    minutes_df: pd.DataFrame,
    min_minutes: float = 450.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Enrich eligible Wyscout profiles with Per-90 rates, intra-league Z-scores, and 7 named roles."""
    df = base_profiles.merge(minutes_df, on=["competition", "player_id"], how="left")
    # Fallback if any profile misses match-sheet minutes: 75 min * observed_matches
    fallback_mins = df["observed_matches"].astype(float) * 75.0
    df["official_minutes"] = df["official_minutes"].fillna(fallback_mins).clip(lower=90.0)
    df["nineties"] = (df["official_minutes"] / 90.0).clip(lower=1.0)

    df = df.loc[df["official_minutes"] >= min_minutes].copy().reset_index(drop=True)

    # Compute Per-90 volume metrics from exact event counts in scouting_profiles.csv
    df["passes_per90"] = df["passes"] / df["nineties"]
    df["progressive_passes_per90"] = df["progressive_passes"] / df["nineties"]
    df["final_third_per90"] = df["final_third"] / df["nineties"]
    df["crosses_per90"] = df["crosses"] / df["nineties"]
    df["shots_per90"] = df["shots"] / df["nineties"]
    df["shot_goals_per90"] = df["shot_goals"] / df["nineties"]
    df["accelerations_per90"] = df["accelerations"] / df["nineties"]
    df["defensive_duels_per90"] = df["defensive_duels"] / df["nineties"]
    df["aerial_duels_per90"] = df["aerial_duels"] / df["nineties"]

    # 1. Global Z-scores across all 5 leagues
    global_scaler = StandardScaler()
    z_global = global_scaler.fit_transform(df[PER90_FEATURES].to_numpy(dtype=float))
    for idx, feat in enumerate(PER90_FEATURES):
        df[f"z_global_{feat}"] = z_global[:, idx]

    # 2. Intra-League Z-scores (neutralizes league tempo / possession structure bias)
    z_league = np.zeros_like(z_global)
    for comp, grp in df.groupby("competition"):
        loc_idx = grp.index.to_numpy()
        sc = StandardScaler()
        z_league[loc_idx] = sc.fit_transform(grp[PER90_FEATURES].to_numpy(dtype=float))
    for idx, feat in enumerate(PER90_FEATURES):
        df[f"z_league_{feat}"] = z_league[:, idx]

    # 3. Position-conditioned 7 Tactical Archetypes (2 Defender + 3 Midfielder + 2 Forward)
    df["tactical_role"] = "Milieu Box-to-Box & Harcèlement"
    df["tactical_role_id"] = 0
    line_silhouettes: dict[str, float] = {}
    role_counter = 0
    role_summaries: list[dict[str, Any]] = []

    line_specs = [
        ("Defender", 2, _name_defender_clusters),
        ("Midfielder", 3, _name_midfielder_clusters),
        ("Forward", 2, _name_forward_clusters),
    ]
    for line_role, k_sub, naming_fn in line_specs:
        mask = df["role"].eq(line_role)
        sub_idx = df.index[mask].to_numpy()
        if len(sub_idx) < k_sub + 2:
            continue
        X_line = StandardScaler().fit_transform(df.loc[sub_idx, PER90_FEATURES].to_numpy(dtype=float))
        km = KMeans(n_clusters=k_sub, random_state=42, n_init=15)
        sub_labels = km.fit_predict(X_line)
        sil = float(silhouette_score(X_line, sub_labels, random_state=42))
        line_silhouettes[line_role] = round(sil, 4)

        centers_df = pd.DataFrame(km.cluster_centers_, columns=PER90_FEATURES)
        name_map = naming_fn(centers_df)
        for local_cid, r_name in name_map.items():
            chosen = sub_idx[sub_labels == local_cid]
            df.loc[chosen, "tactical_role"] = r_name
            df.loc[chosen, "tactical_role_id"] = role_counter
            top_sig = centers_df.loc[local_cid].sort_values(ascending=False).head(3)
            role_summaries.append(
                {
                    "role_id": role_counter,
                    "tactical_role": r_name,
                    "positional_line": line_role,
                    "count": int(len(chosen)),
                    "signature_traits": [RADAR_LABELS_FR.get(f, f) for f in top_sig.index],
                }
            )
            role_counter += 1

    # 4. Positional-line percentiles (0..99) for Polar Radar rendering
    for feat in PER90_FEATURES:
        df[f"pct_{feat}"] = (
            df.groupby("role")[feat].rank(pct=True, method="average").mul(100.0).clip(1.0, 99.0).round(1)
        )

    weighted_sil = sum(line_silhouettes.get(lr, 0.0) * int(df["role"].eq(lr).sum()) for lr, _, _ in line_specs) / max(
        1, len(df)
    )

    meta = {
        "features_per90": PER90_FEATURES,
        "eligible_per90_profiles": int(len(df)),
        "min_official_minutes": min_minutes,
        "n_tactical_roles": len(role_summaries),
        "positional_line_silhouettes": line_silhouettes,
        "weighted_hierarchical_silhouette": round(float(weighted_sil), 4),
        "baseline_global_k3_silhouette": 0.2892,
        "roles": role_summaries,
    }
    return df, meta


def similar_players_per90(
    per90_df: pd.DataFrame,
    profile_id: str,
    top_n: int = 10,
    league_adjusted: bool = True,
    same_tactical_role: bool = False,
) -> pd.DataFrame:
    """Cosine similarity over Per-90 features using either Intra-League or Global Z-scores."""
    prefix = "z_league_" if league_adjusted else "z_global_"
    z_cols = [f"{prefix}{f}" for f in PER90_FEATURES]
    hits = per90_df.index[per90_df["profile_id"].eq(profile_id)]
    if len(hits) != 1:
        raise KeyError(f"Profil Per-90 introuvable : {profile_id}")
    t_idx = int(hits[0])
    mat = per90_df[z_cols].to_numpy(dtype=float)
    vec = mat[t_idx]
    norms = np.linalg.norm(mat, axis=1) * np.linalg.norm(vec)
    sims = np.divide(mat @ vec, norms, out=np.full(len(per90_df), np.nan), where=norms > 0)

    out = per90_df.copy()
    out["cosine_per90"] = sims
    target_pid = int(per90_df.loc[t_idx, "player_id"])
    out = out.loc[out["player_id"].ne(target_pid) & out["cosine_per90"].notna()]
    if same_tactical_role:
        out = out.loc[out["tactical_role"].eq(per90_df.loc[t_idx, "tactical_role"])]
    return out.sort_values(["cosine_per90", "profile_id"], ascending=[False, True]).head(top_n)


def plot_player_comparison_radar(
    target_row: pd.Series,
    candidate_row: pd.Series | None = None,
    target_label: str = "Joueur cible",
    candidate_label: str | None = None,
) -> plt.Figure:
    """Render a Dark Stadium Pro polar percentile radar comparing 1 or 2 players on 11 Per-90 metrics."""
    pct_cols = [f"pct_{f}" for f in PER90_FEATURES]
    labels = [RADAR_LABELS_FR[f] for f in PER90_FEATURES]
    n = len(PER90_FEATURES)
    angles = np.linspace(0, 2 * math.pi, n, endpoint=False).tolist()
    angles_closed = angles + [angles[0]]

    vals_t = [float(target_row.get(c, 50.0)) for c in pct_cols]
    vals_t_closed = vals_t + [vals_t[0]]

    fig, ax = plt.subplots(figsize=(6.8, 6.2), subplot_kw={"polar": True})
    fig.patch.set_facecolor("#0B1220")
    ax.set_facecolor("#0F172A")
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_xticks(angles)
    ax.set_xticklabels(labels, color="#E2E8F0", fontsize=8.3, weight="bold")
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 95])
    ax.set_yticklabels(["25e", "50e", "75e", "95e"], color="#64748B", fontsize=7.2)
    ax.yaxis.grid(True, color="#334155", linestyle=":", linewidth=0.8)
    ax.xaxis.grid(True, color="#334155", linestyle="-", linewidth=0.7)
    ax.spines["polar"].set_color("#334155")

    ax.plot(angles_closed, vals_t_closed, "o-", color="#00E59B", linewidth=2.3, markersize=5, label=target_label)
    ax.fill(angles_closed, vals_t_closed, color="#00E59B", alpha=0.22)

    if candidate_row is not None:
        vals_c = [float(candidate_row.get(c, 50.0)) for c in pct_cols]
        vals_c_closed = vals_c + [vals_c[0]]
        c_lbl = candidate_label or str(candidate_row.get("short_name", "Profil comparé"))
        ax.plot(angles_closed, vals_c_closed, "s--", color="#38BDF8", linewidth=2.1, markersize=4.5, label=c_lbl)
        ax.fill(angles_closed, vals_c_closed, color="#38BDF8", alpha=0.16)

    pos_line = str(target_row.get("role", "Joueur de champ"))
    ax.set_title(
        f"Radar Centiles Per-90 (référentiel ligne : {pos_line})",
        color="#F8FAFC",
        fontsize=10.8,
        weight="bold",
        pad=18,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=2,
        facecolor="#0B1220",
        edgecolor="#334155",
        labelcolor="#F8FAFC",
        fontsize=8.5,
    )
    fig.tight_layout()
    return fig
