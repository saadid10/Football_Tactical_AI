"""Broadcast Video Tracking (YOLO + ByteTrack + Homography) loader and Tactical AI analyzer.

Loads standardized 120x80 tracking JSON exported from the Google Colab computer-vision
notebook (`notebooks/botola_video_to_tracking_colab.ipynb`) and runs our project's own
models on it:
  1. Bounded Voronoi geometric pitch control (`src/spatial.py`)
  2. StatsBomb-360-compatible shot freeze-frame extraction (`src/features_360.py`)
  3. Calibrated xG + 360 + exact SHAP (`src/tactical_simulation.py`)
  4. Expected Threat (xT 12x8) ball progression (`src/tactical_simulation.py`)
"""

from __future__ import annotations

import html
import json
import math
import struct
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Polygon
import matplotlib.pyplot as plt
from mplsoccer import Pitch
import numpy as np

from src.features import GOAL_POST_LEFT, GOAL_POST_RIGHT, GOAL_X, GOAL_Y_CENTER
from src.features_360 import point_in_triangle
from src.spatial import SB_TO_METERS_X, SB_TO_METERS_Y, bounded_voronoi, dynamic_pitch_control
from src.tactical_autopsy import _place_pitch_label
from src.tactical_simulation import simulate_move_xt, simulate_shot_xg
import re

_CONTAINER_ATOMS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"udta"}


def _patch_moov_chunk_offsets(moov: bytearray, start: int, end: int, delta: int) -> None:
    """Recursively shift every stco/co64 chunk offset inside a moov atom by `delta` bytes."""
    pos = start
    while pos + 8 <= end:
        sz, typ = struct.unpack(">I4s", moov[pos : pos + 8])
        hdr = 8
        if sz == 1 and pos + 16 <= end:
            sz = struct.unpack(">Q", moov[pos + 8 : pos + 16])[0]
            hdr = 16
        elif sz == 0:
            sz = end - pos
        if sz < hdr or pos + sz > end:
            break
        if typ in _CONTAINER_ATOMS:
            _patch_moov_chunk_offsets(moov, pos + hdr, pos + sz, delta)
        elif typ == b"stco" and pos + hdr + 8 <= pos + sz:
            count = struct.unpack(">I", moov[pos + hdr + 4 : pos + hdr + 8])[0]
            tbl_start = pos + hdr + 8
            for i in range(count):
                off_pos = tbl_start + i * 4
                if off_pos + 4 <= pos + sz:
                    old_val = struct.unpack(">I", moov[off_pos : off_pos + 4])[0]
                    struct.pack_into(">I", moov, off_pos, old_val + delta)
        elif typ == b"co64" and pos + hdr + 8 <= pos + sz:
            count = struct.unpack(">I", moov[pos + hdr + 4 : pos + hdr + 8])[0]
            tbl_start = pos + hdr + 8
            for i in range(count):
                off_pos = tbl_start + i * 8
                if off_pos + 8 <= pos + sz:
                    old_val = struct.unpack(">Q", moov[off_pos : off_pos + 8])[0]
                    struct.pack_into(">Q", moov, off_pos, old_val + delta)
        pos += sz


def ensure_mp4_faststart(data: bytes) -> bytes:
    """Move a trailing MP4 `moov` atom ahead of `mdat` so browsers decode video instantly on refresh."""
    if not data or len(data) < 24 or data[4:8] != b"ftyp":
        return data
    atoms: list[tuple[bytes, int, int]] = []
    pos = 0
    n = len(data)
    while pos + 8 <= n:
        sz, typ = struct.unpack(">I4s", data[pos : pos + 8])
        hdr = 8
        if sz == 1 and pos + 16 <= n:
            sz = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
            hdr = 16
        elif sz == 0:
            sz = n - pos
        if sz < hdr or pos + sz > n:
            return data
        atoms.append((typ, pos, sz))
        pos += sz

    moov_idx = next((i for i, (t, _, _) in enumerate(atoms) if t == b"moov"), None)
    mdat_idx = next((i for i, (t, _, _) in enumerate(atoms) if t == b"mdat"), None)
    if moov_idx is None or mdat_idx is None or moov_idx < mdat_idx:
        return data

    _, moov_pos, moov_sz = atoms[moov_idx]
    moov_buf = bytearray(data[moov_pos : moov_pos + moov_sz])
    _patch_moov_chunk_offsets(moov_buf, 8, len(moov_buf), moov_sz)

    out = bytearray()
    for i, (typ, a_pos, a_sz) in enumerate(atoms):
        if i == moov_idx:
            continue
        if i == mdat_idx:
            out.extend(moov_buf)
        out.extend(data[a_pos : a_pos + a_sz])
    return bytes(out)


def load_video_tracking_json(source: str | Path | bytes) -> dict[str, Any]:
    """Load and validate a standardized 120x80 video tracking JSON payload."""
    if isinstance(source, (str, Path)):
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    elif isinstance(source, (bytes, bytearray)):
        raw = json.loads(source.decode("utf-8"))
    else:
        raise TypeError("Source must be a file path or JSON bytes.")

    if not isinstance(raw, dict) or not isinstance(raw.get("frames"), list) or not raw["frames"]:
        raise ValueError("Format JSON invalide : une liste non vide 'frames' est requise.")

    meta = raw.get("metadata")
    if not isinstance(meta, dict):
        meta = {}
        raw["metadata"] = meta
    meta.setdefault("match_title", "Clip Tactique — Analyse Vidéo")
    meta.setdefault("attacking_team", "Équipe Attaque")
    meta.setdefault("defending_team", "Équipe Défense")
    meta.setdefault("fps", 25.0)
    meta.setdefault("shot_frame_idx", len(raw["frames"]) - 1)
    meta.setdefault("shooter_label", "Tireur (Attaque)")
    meta.setdefault("shooter_name", "")
    return raw


def compute_frame_voronoi(frame: dict[str, Any], attacking_team: str, defending_team: str) -> dict[str, Any]:
    """Compute bounded Voronoi pitch control percentages for a single video-tracking frame."""
    players = [
        p
        for p in (frame.get("players") or [])
        if p.get("team") in (attacking_team, defending_team)
        and math.isfinite(float(p.get("x", math.nan)))
        and math.isfinite(float(p.get("y", math.nan)))
    ]
    if len(players) < 4:
        return {
            "players": players,
            "cells": [],
            "attacking_pct": 0.0,
            "defending_pct": 0.0,
        }

    coords = np.array(
        [[min(120.0, max(0.0, float(p["x"]))), min(80.0, max(0.0, float(p["y"])))] for p in players],
        dtype=float,
    )
    cells = bounded_voronoi(coords)
    areas = {attacking_team: 0.0, defending_team: 0.0}
    for player, cell in zip(players, cells):
        areas[player["team"]] += float(cell["area"])

    total = max(areas[attacking_team] + areas[defending_team], 1e-6)
    return {
        "players": players,
        "cells": cells,
        "attacking_pct": round(100.0 * areas[attacking_team] / total, 1),
        "defending_pct": round(100.0 * areas[defending_team] / total, 1),
    }


def compute_video_frame_velocities_and_pitch_control(
    tracking_data: dict[str, Any],
    frame_idx: int,
    attacking_team: str,
    defending_team: str,
    lookback_frames: int = 6,
) -> dict[str, Any] | None:
    """Estimate player velocity vectors (vx, vy, km/h) on a video clip frame and compute Dynamic Pitch Control."""
    frames = tracking_data.get("frames") or []
    if not frames or frame_idx < 0 or frame_idx >= len(frames):
        return None
    fps = float((tracking_data.get("metadata") or {}).get("fps", 25.0))
    cur = frames[frame_idx]
    prev_i = max(0, frame_idx - lookback_frames)
    prev = frames[prev_i]
    dt = max((frame_idx - prev_i) / max(fps, 1.0), 1.0 / max(fps, 1.0))

    prev_pos = {
        int(p["track_id"]): (float(p["x"]), float(p["y"]))
        for p in (prev.get("players") or [])
        if p.get("track_id") is not None
        and math.isfinite(float(p.get("x", math.nan)))
        and math.isfinite(float(p.get("y", math.nan)))
    }

    att_xy, att_vel, def_xy, def_vel = [], [], [], []
    player_kinematics = []
    for p in cur.get("players") or []:
        team = p.get("team")
        if team not in (attacking_team, defending_team):
            continue
        x, y = float(p.get("x", math.nan)), float(p.get("y", math.nan))
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        tid = int(p["track_id"]) if p.get("track_id") is not None else -1
        if frame_idx > prev_i and tid in prev_pos:
            px, py = prev_pos[tid]
            vx, vy = (x - px) / dt, (y - py) / dt
        else:
            vx, vy = 0.0, 0.0
        sp_mps = math.hypot(vx * SB_TO_METERS_X, vy * SB_TO_METERS_Y)
        if sp_mps > 10.8:
            sc = 10.8 / sp_mps
            vx *= sc
            vy *= sc
            sp_mps = 10.8
        if team == attacking_team:
            att_xy.append([x, y])
            att_vel.append([vx, vy])
        else:
            def_xy.append([x, y])
            def_vel.append([vx, vy])
        player_kinematics.append(
            {
                "track_id": tid,
                "team": team,
                "x": x,
                "y": y,
                "vx": vx,
                "vy": vy,
                "speed_kmh": round(sp_mps * 3.6, 1),
            }
        )

    if not att_xy or not def_xy:
        return None

    pc = dynamic_pitch_control(
        np.asarray(att_xy),
        np.asarray(att_vel),
        np.asarray(def_xy),
        np.asarray(def_vel),
    )
    return {
        "attacking_control_pct": pc["home_control_pct"],
        "defending_control_pct": pc["away_control_pct"],
        "attacking_prob_grid": pc["home_prob_grid"],
        "x_edges": pc["x_edges"],
        "y_edges": pc["y_edges"],
        "player_kinematics": player_kinematics,
    }


def evaluate_cv_tracking_telemetry(tracking_data: dict[str, Any], camera_elevation_deg: float = 22.0) -> dict[str, Any]:
    """Compute quantitative Computer Vision tracking metrics & 3D aerial-ball (z > 0) parallax diagnostics."""
    meta = tracking_data.get("metadata") or {}
    frames = tracking_data.get("frames") or []
    n_frames = max(1, len(frames))
    fps = float(meta.get("fps", 25.0))

    # 1. Homography reprojection RMSE in physical UEFA meters
    h_mode = str(meta.get("homography_mode") or meta.get("pipeline") or "")
    is_29kp = "29-Keypoint" in h_mode
    m_err = re.search(r"err\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*u", h_mode)
    iso_scale = math.sqrt(0.5 * (SB_TO_METERS_X**2 + SB_TO_METERS_Y**2))
    if m_err:
        rmse_sb = float(m_err.group(1))
        rmse_m = round(rmse_sb * iso_scale, 3)
        calib_tier = "Haute précision (29 repères terrain)"
    elif is_29kp:
        rmse_sb = 0.45
        rmse_m = round(rmse_sb * iso_scale, 3)
        calib_tier = "Calibré 29 repères terrain"
    else:
        rmse_sb = 1.35
        rmse_m = round(rmse_sb * iso_scale, 3)
        calib_tier = "Homographie planaire 4–6 repères"

    # 2. ByteTrack continuity, fragmentation & kinematic plausibility (<= 11.5 m/s)
    track_counts: dict[int, int] = {}
    last_track_pos: dict[int, tuple[int, float, float]] = {}
    valid_steps = 0
    total_steps = 0
    players_per_frame = []
    ball_frames = 0
    ball_speeds_mps: list[float] = []
    last_ball: tuple[int, float, float] | None = None

    for f_i, fr in enumerate(frames):
        pls = fr.get("players") or []
        players_per_frame.append(len(pls))
        for p in pls:
            tid = p.get("track_id")
            x, y = p.get("x"), p.get("y")
            if tid is None or x is None or y is None:
                continue
            tid_int = int(tid)
            xf, yf = float(x), float(y)
            if not (math.isfinite(xf) and math.isfinite(yf)):
                continue
            track_counts[tid_int] = track_counts.get(tid_int, 0) + 1
            if tid_int in last_track_pos:
                pf_i, px, py = last_track_pos[tid_int]
                df_i = max(1, f_i - pf_i)
                if df_i <= 5:
                    dt = df_i / max(fps, 1.0)
                    sp_m = math.hypot((xf - px) * SB_TO_METERS_X, (yf - py) * SB_TO_METERS_Y) / dt
                    total_steps += 1
                    if sp_m <= 11.5:
                        valid_steps += 1
            last_track_pos[tid_int] = (f_i, xf, yf)

        b = fr.get("ball")
        if isinstance(b, (list, tuple)) and len(b) >= 2 and math.isfinite(float(b[0])) and math.isfinite(float(b[1])):
            ball_frames += 1
            bx, by = float(b[0]), float(b[1])
            if last_ball is not None:
                bf_i, pbx, pby = last_ball
                dbf = max(1, f_i - bf_i)
                if dbf <= 4:
                    b_dt = dbf / max(fps, 1.0)
                    b_sp = math.hypot((bx - pbx) * SB_TO_METERS_X, (by - pby) * SB_TO_METERS_Y) / b_dt
                    ball_speeds_mps.append(b_sp)
            last_ball = (f_i, bx, by)

    lifespans = list(track_counts.values())
    mean_lifespan_frames = float(np.mean(lifespans)) if lifespans else 0.0
    mean_lifespan_s = round(mean_lifespan_frames / max(fps, 1.0), 2)
    persistence_pct = round(min(100.0, 100.0 * mean_lifespan_frames / n_frames), 1)
    kinematic_pct = round(100.0 * valid_steps / max(1, total_steps), 1) if total_steps > 0 else 100.0
    ball_cov_pct = round(100.0 * ball_frames / n_frames, 1)

    # 3. 3D Aerial Ball (z > 0) Planar Parallax Diagnostic
    peak_ball_mps = round(float(np.percentile(ball_speeds_mps, 95)), 1) if ball_speeds_mps else 0.0
    aerial_frames = sum(1 for s in ball_speeds_mps if s > 27.5)
    cot_theta = 1.0 / math.tan(math.radians(max(8.0, min(65.0, camera_elevation_deg))))
    parallax_1m = round(1.0 * cot_theta, 2)  # planar offset in meters per 1m ball altitude

    return {
        "homography_rmse_m": rmse_m,
        "homography_rmse_sb": round(rmse_sb, 2),
        "calibration_tier": calib_tier,
        "unique_tracks": len(track_counts),
        "mean_players_per_frame": round(float(np.mean(players_per_frame)), 1),
        "mean_track_duration_s": mean_lifespan_s,
        "track_persistence_pct": persistence_pct,
        "kinematic_plausibility_pct": kinematic_pct,
        "ball_coverage_pct": ball_cov_pct,
        "peak_ball_speed_mps": peak_ball_mps,
        "suspected_aerial_ball_segments": int(aerial_frames),
        "parallax_offset_per_1m_height_m": parallax_1m,
        "aerial_warning": (
            f"Trajectoire aérienne détectée sur {aerial_frames} transition(s) (vitesse apparente 95e centile = {peak_ball_mps} m/s) : "
            f"à θ_cam ≈ {camera_elevation_deg:.0f}°, une hauteur de balle z = 1,0 m induit un décalage planaire Δr ≈ {parallax_1m} m "
            "(les pieds des 22 joueurs restent strictement sur le plan z = 0, donc le xG 360 et Voronoï ne sont pas affectés)."
            if aerial_frames > 0
            else (
                f"Balle majoritairement au sol (vitesse apparente 95e centile = {peak_ball_mps} m/s, 0 saut de parallaxe détecté). "
                f"Borne théorique z > 0 à θ_cam ≈ {camera_elevation_deg:.0f}° : Δr ≈ {parallax_1m} m par mètre d'altitude du ballon."
            )
        ),
    }


def analyze_video_shot_frame(
    frame: dict[str, Any],
    attacking_team: str,
    defending_team: str,
    shooter_xy: tuple[float, float] | None = None,
    is_header: bool = False,
    model_key: str = "wc_2022_360",
) -> dict[str, Any]:
    """Extract 360-compatible spatial pressure from a video tracking frame and run our xG + SHAP model."""
    players = frame.get("players") or []
    ball = frame.get("ball")

    # Determine shooter coordinates: explicit override -> ball position -> attacking player closest to ball -> closest attacker to goal
    if shooter_xy is not None:
        sx, sy = float(shooter_xy[0]), float(shooter_xy[1])
    elif (
        isinstance(ball, (list, tuple))
        and len(ball) >= 2
        and math.isfinite(float(ball[0]))
        and math.isfinite(float(ball[1]))
    ):
        sx, sy = float(ball[0]), float(ball[1])
    else:
        attackers = [p for p in players if p.get("team") == attacking_team]
        if not attackers:
            raise ValueError("Aucun joueur de l'équipe attaquante détecté sur cette frame.")
        closest = min(attackers, key=lambda p: math.hypot(GOAL_X - float(p["x"]), GOAL_Y_CENTER - float(p["y"])))
        sx, sy = float(closest["x"]), float(closest["y"])

    sx = min(119.5, max(0.5, sx))
    sy = min(79.5, max(0.5, sy))

    defenders_in_cone = 0
    opponents_within_3m = 0
    outfield_dists: list[float] = []
    gk_in_cone: bool | None = None
    gk_dist_to_goal: float | None = None

    defenders = [p for p in players if p.get("team") == defending_team]
    # Auto-detect GK if not explicitly tagged: defending player closest to (120, 40) inside 6-yard/penalty area
    explicit_gk = any(bool(p.get("is_gk")) for p in defenders)
    auto_gk_id = None
    if not explicit_gk and defenders:
        nearest_goal_def = min(
            defenders,
            key=lambda p: math.hypot(GOAL_X - float(p["x"]), GOAL_Y_CENTER - float(p["y"])),
        )
        if float(nearest_goal_def["x"]) >= 106.0:
            auto_gk_id = id(nearest_goal_def)

    for p in defenders:
        px, py = float(p["x"]), float(p["y"])
        if not (math.isfinite(px) and math.isfinite(py)):
            continue
        in_cone = point_in_triangle(px, py, sx, sy, GOAL_X, GOAL_POST_LEFT, GOAL_X, GOAL_POST_RIGHT)
        is_gk = bool(p.get("is_gk")) or (id(p) == auto_gk_id)
        if is_gk:
            gk_dist_to_goal = round(math.hypot(GOAL_X - px, GOAL_Y_CENTER - py), 2)
            gk_in_cone = bool(in_cone)
        else:
            dist = math.hypot(px - sx, py - sy)
            outfield_dists.append(dist)
            if dist <= 3.0:
                opponents_within_3m += 1
            if in_cone:
                defenders_in_cone += 1

    nearest_def = round(min(outfield_dists), 2) if outfield_dists else None

    xg_result = simulate_shot_xg(
        x=sx,
        y=sy,
        is_header=is_header,
        is_penalty=False,
        model_key=model_key,
        defenders_in_cone=defenders_in_cone,
        nearest_defender_dist=nearest_def,
        opponents_within_3m=opponents_within_3m,
        gk_in_cone=gk_in_cone,
        gk_dist_to_goal=gk_dist_to_goal,
    )
    xg_result["extracted_360"] = {
        "defenders_in_cone": defenders_in_cone,
        "nearest_defender_dist": nearest_def,
        "opponents_within_3m": opponents_within_3m,
        "gk_in_cone": gk_in_cone,
        "gk_dist_to_goal": gk_dist_to_goal,
    }
    return xg_result


def analyze_video_ball_xt(
    tracking_data: dict[str, Any], shot_frame_idx: int, corpus_key: str = "wc_2022"
) -> dict[str, Any] | None:
    """Compute Expected Threat (xT) added from the first visible ball point up to the shot frame."""
    frames = tracking_data.get("frames") or []
    ball_points = []
    for f in frames:
        if int(f.get("frame_idx", 0)) > shot_frame_idx:
            break
        b = f.get("ball")
        if isinstance(b, (list, tuple)) and len(b) >= 2:
            bx, by = float(b[0]), float(b[1])
            if math.isfinite(bx) and math.isfinite(by) and 0.0 <= bx <= 120.0 and 0.0 <= by <= 80.0:
                ball_points.append((bx, by))
    if len(ball_points) < 2:
        return None
    start_x, start_y = ball_points[0]
    end_x, end_y = ball_points[-1]
    if math.hypot(end_x - start_x, end_y - start_y) < 1.5:
        return None
    return simulate_move_xt(
        start_x=start_x,
        start_y=start_y,
        end_x=end_x,
        end_y=end_y,
        action_type="Carry",
        corpus_key=corpus_key,
    )


def plot_video_tracking_frame(
    frame: dict[str, Any],
    attacking_team: str,
    defending_team: str,
    voronoi_info: dict[str, Any] | None = None,
    show_voronoi: bool = True,
    show_shot_cone: bool = False,
    shooter_xy: tuple[float, float] | None = None,
    title: str = "",
    display_att: str | None = None,
    display_def: str | None = None,
    shooter_name: str | None = None,
) -> plt.Figure:
    """Plot a 120x80 tactical pitch for one broadcast-video tracking frame."""
    att_label = (display_att or attacking_team).strip() or attacking_team
    def_label = (display_def or defending_team).strip() or defending_team
    shooter_lbl = f"{shooter_name.strip()} (★)" if shooter_name and shooter_name.strip() else "Tireur sélectionné (★)"

    pitch = Pitch(pitch_type="statsbomb", pitch_color="#0B1220", line_color="#94A3B8", goal_type="box")
    fig, ax = pitch.draw(figsize=(9.2, 5.8))
    fig.patch.set_facecolor("#0B1220")

    if show_voronoi and voronoi_info and voronoi_info.get("cells"):
        for player, cell in zip(voronoi_info["players"], voronoi_info["cells"]):
            if cell.get("polygon"):
                color = "#F43F5E" if player["team"] == attacking_team else "#38BDF8"
                ax.add_patch(
                    Polygon(
                        cell["polygon"],
                        closed=True,
                        facecolor=color,
                        edgecolor="#ffffff",
                        linewidth=0.5,
                        alpha=0.22,
                        zorder=1,
                    )
                )

    ball = frame.get("ball")
    cone_origin = None
    if shooter_xy is not None:
        cone_origin = (float(shooter_xy[0]), float(shooter_xy[1]))
    elif (
        isinstance(ball, (list, tuple))
        and len(ball) >= 2
        and math.isfinite(float(ball[0]))
        and math.isfinite(float(ball[1]))
    ):
        cone_origin = (float(ball[0]), float(ball[1]))

    if show_shot_cone and cone_origin is not None:
        ax.add_patch(
            Polygon(
                [cone_origin, (GOAL_X, GOAL_POST_LEFT), (GOAL_X, GOAL_POST_RIGHT)],
                closed=True,
                facecolor="#F59E0B",
                edgecolor="#F59E0B",
                linewidth=1.2,
                alpha=0.18,
                zorder=2,
                label="Cône de tir",
            )
        )

    players = frame.get("players") or []
    att = [p for p in players if p.get("team") == attacking_team]
    dfn = [p for p in players if p.get("team") == defending_team and not p.get("is_gk")]
    gks = [p for p in players if p.get("team") == defending_team and p.get("is_gk")]

    if att:
        pitch.scatter(
            [float(p["x"]) for p in att],
            [float(p["y"]) for p in att],
            s=190,
            c="#F43F5E",
            edgecolors="#ffffff",
            lw=1.4,
            ax=ax,
            zorder=4,
            label=att_label,
        )
    if dfn:
        pitch.scatter(
            [float(p["x"]) for p in dfn],
            [float(p["y"]) for p in dfn],
            s=190,
            c="#38BDF8",
            edgecolors="#e2e8f0",
            lw=1.4,
            ax=ax,
            zorder=4,
            label=def_label,
        )
    if gks:
        pitch.scatter(
            [float(p["x"]) for p in gks],
            [float(p["y"]) for p in gks],
            s=210,
            c="#00E59B",
            marker="D",
            edgecolors="#ffffff",
            lw=1.4,
            ax=ax,
            zorder=5,
            label=f"Gardien ({def_label})",
        )

    placed_boxes: list[tuple[float, float, float, float]] = [(0.0, 0.0, 38.0, 24.0)]
    if (
        isinstance(ball, (list, tuple))
        and len(ball) >= 2
        and math.isfinite(float(ball[0]))
        and math.isfinite(float(ball[1]))
    ):
        bx_f, by_f = float(ball[0]), float(ball[1])
        placed_boxes.append((bx_f - 2.2, by_f - 2.2, bx_f + 2.2, by_f + 2.2))

    for p in att + dfn + gks:
        tid = p.get("track_id", "")
        if tid != "":
            px_f, py_f = float(p["x"]), float(p["y"])
            placed_boxes.append((px_f - 1.6, py_f - 1.6, px_f + 1.6, py_f + 1.6))

    for p in att + dfn + gks:
        tid = p.get("track_id", "")
        if tid != "":
            lbl_txt = f"#{tid}"
            lx, ly = _place_pitch_label(
                float(p["x"]),
                float(p["y"]),
                lbl_txt,
                placed_boxes,
                candidate_offsets=[
                    (0.0, -3.2),
                    (0.0, 3.2),
                    (3.4, -2.0),
                    (-3.4, -2.0),
                    (3.4, 2.0),
                    (-3.4, 2.0),
                    (0.0, -5.8),
                    (0.0, 5.8),
                ],
                char_width=0.95,
                line_height=2.8,
            )
            ax.text(
                lx,
                ly,
                lbl_txt,
                color="#f8fafc",
                fontsize=7.4,
                weight="bold",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="#0f172a", alpha=0.76, edgecolor="none"),
                zorder=6,
            )

    if shooter_xy is not None:
        pitch.scatter(
            [float(shooter_xy[0])],
            [float(shooter_xy[1])],
            s=320,
            c="#F59E0B",
            marker="*",
            edgecolors="#000000",
            lw=1.4,
            ax=ax,
            zorder=7,
            label=shooter_lbl,
        )
    if (
        isinstance(ball, (list, tuple))
        and len(ball) >= 2
        and math.isfinite(float(ball[0]))
        and math.isfinite(float(ball[1]))
        and (
            shooter_xy is None
            or math.hypot(float(ball[0]) - float(shooter_xy[0]), float(ball[1]) - float(shooter_xy[1])) >= 1.8
        )
    ):
        pitch.scatter(
            [float(ball[0])],
            [float(ball[1])],
            s=125,
            c="#FDE047",
            marker="o",
            edgecolors="#0F172A",
            lw=1.6,
            ax=ax,
            zorder=8,
            label="Ballon",
        )

    ax.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC", loc="upper left", fontsize=8)
    ax.set_title(
        title or f"{att_label} vs {def_label} — Frame {frame.get('frame_idx', 0)}",
        color="#F8FAFC",
        fontsize=11.5,
        weight="bold",
        pad=10,
    )
    return fig


def build_animated_radar_html(
    tracking_data: dict[str, Any],
    display_att: str | None = None,
    display_def: str | None = None,
    shooter_tid: int | None = None,
    shooter_name: str | None = None,
) -> str:
    """Build a self-contained HTML5 Canvas animated 2D tactical radar with Play/Pause, speed, and live Voronoi."""
    meta = tracking_data.get("metadata") or {}
    frames = tracking_data.get("frames") or []
    att_team = str(meta.get("attacking_team", "Équipe Attaque"))
    def_team = str(meta.get("defending_team", "Équipe Défense"))
    att_label = (display_att or att_team).strip() or att_team
    def_label = (display_def or def_team).strip() or def_team
    fps = float(meta.get("fps", 30.0))
    shot_idx = int(meta.get("shot_frame_idx", max(0, len(frames) - 1)))
    effective_tid = shooter_tid if shooter_tid is not None else meta.get("default_shooter_track_id")
    star_name = (shooter_name or "").strip()

    def _clean_ball(b: Any) -> list[float] | None:
        if isinstance(b, (list, tuple)) and len(b) >= 2:
            bx, by = float(b[0]), float(b[1])
            if math.isfinite(bx) and math.isfinite(by):
                return [round(bx, 2), round(by, 2)]
        return None

    compact_frames = [
        {
            "i": int(f.get("frame_idx", idx)),
            "t": round(float(f.get("time_s", idx / max(fps, 1.0))), 2),
            "b": _clean_ball(f.get("ball")),
            "p": [
                [
                    round(float(pl["x"]), 2),
                    round(float(pl["y"]), 2),
                    1 if pl.get("team") == att_team else 0,
                    1 if pl.get("is_gk") else 0,
                    int(pl.get("track_id", 0)),
                ]
                for pl in (f.get("players") or [])
                if pl.get("team") in (att_team, def_team)
            ],
        }
        for idx, f in enumerate(frames)
    ]

    data_json = json.dumps(
        {
            "att": att_label,
            "def": def_label,
            "fps": fps,
            "shotIdx": shot_idx,
            "shooterTid": effective_tid,
            "shooterName": star_name,
            "frames": compact_frames,
        },
        ensure_ascii=False,
    )
    # Prevent </script> breakout XSS when embedding JSON inside an inline <script> tag
    data_json = (
        data_json.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )

    safe_att = html.escape(att_label)
    safe_def = html.escape(def_label)

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<style>
  * {{ box-sizing: border-box; font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }}
  body {{ margin: 0; padding: 0; background: #070B14; color: #F8FAFC; }}
  .wrap {{
    background: linear-gradient(145deg, #0F172A, #0B1220);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 14px;
    padding: 12px 14px 14px 14px;
  }}
  .top-bar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 9px;
    font-size: 12.5px;
    color: #CBD5E1;
  }}
  .pill {{
    background: rgba(0, 229, 155, 0.12);
    border: 1px solid rgba(0, 229, 155, 0.35);
    padding: 3px 10px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 11.5px;
    color: #00E59B;
  }}
  canvas {{
    width: 100%;
    height: auto;
    display: block;
    border-radius: 10px;
    background: #0B1220;
    border: 1px solid rgba(255,255,255,0.09);
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-top: 10px;
  }}
  button {{
    background: linear-gradient(135deg, #00E59B, #059669);
    color: #06131F;
    border: none;
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 12.5px;
    font-weight: 800;
    cursor: pointer;
  }}
  button:hover {{ filter: brightness(1.08); }}
  button.sec {{ background: #1E293B; color: #F1F5F9; border: 1px solid rgba(255,255,255,0.12); }}
  button.sec:hover {{ background: #334155; }}
  input[type="range"] {{
    flex: 1;
    min-width: 140px;
    accent-color: #00E59B;
    cursor: pointer;
  }}
  label.chk {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    color: #CBD5E1;
    cursor: pointer;
  }}
  .overlays {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    margin-top: 8px;
    padding-top: 7px;
    border-top: 1px solid rgba(255,255,255,0.08);
  }}
  select {{
    background: #1E293B;
    color: #F8FAFC;
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 8px;
    padding: 5px 8px;
    font-size: 12px;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="top-bar">
    <div><strong style="color:#F8FAFC;">Radar Tactique 2D Animé (120×80)</strong> · <span style="color:#F43F5E;">● {safe_att}</span> vs <span style="color:#38BDF8;">● {safe_def}</span> · <span style="color:#00E59B;">◆ Gardien</span> · <span style="color:#FDE047;">● Ballon</span></div>
    <div class="pill" id="hudClock">Frame 0 · 0.00 s</div>
  </div>
  <canvas id="radarCanvas" width="760" height="500"></canvas>
  <div class="controls">
    <button id="btnPlay">▶ Play</button>
    <button id="btnReset" class="sec">⏮ 0s</button>
    <button id="btnShot" class="sec">★ Tir</button>
    <input type="range" id="scrubber" min="0" max="{max(0, len(compact_frames) - 1)}" value="0" />
    <select id="speedSel" title="Vitesse">
      <option value="0.5">0.5× Ralenti</option>
      <option value="1.0" selected>1.0× Normal</option>
      <option value="1.5">1.5× Rapide</option>
    </select>
  </div>
  <div class="overlays">
    <label class="chk"><input type="checkbox" id="chkVoronoi" checked /> Voronoï live</label>
    <label class="chk"><input type="checkbox" id="chkLines" checked /> Lignes défensives</label>
    <label class="chk"><input type="checkbox" id="chkShape" /> Bloc équipe (Hull)</label>
    <label class="chk"><input type="checkbox" id="chkSpeed" /> Vitesse (km/h)</label>
  </div>
</div>

<script>
const DATA = {data_json};
const canvas = document.getElementById('radarCanvas');
const ctx = canvas.getContext('2d');
const btnPlay = document.getElementById('btnPlay');
const btnReset = document.getElementById('btnReset');
const btnShot = document.getElementById('btnShot');
const scrubber = document.getElementById('scrubber');
const speedSel = document.getElementById('speedSel');
const chkVoronoi = document.getElementById('chkVoronoi');
const chkLines = document.getElementById('chkLines');
const chkShape = document.getElementById('chkShape');
const chkSpeed = document.getElementById('chkSpeed');
const hudClock = document.getElementById('hudClock');

// Offscreen 96x64 Voronoi raster for smooth 30fps geometric control shading
const vCanvas = document.createElement('canvas');
vCanvas.width = 96;
vCanvas.height = 64;
const vCtx = vCanvas.getContext('2d');
const vImg = vCtx.createImageData(96, 64);

const PAD_X = 28, PAD_Y = 20;
const PW = canvas.width - 2 * PAD_X;
const PH = canvas.height - 2 * PAD_Y;
const toX = (x) => PAD_X + (x / 120.0) * PW;
const toY = (y) => PAD_Y + (y / 80.0) * PH;

let curIdx = 0;
let playing = false;
let lastTs = 0;
let accMs = 0;

function drawPitchLines() {{
  ctx.fillStyle = '#0B1220';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  ctx.strokeStyle = '#94a3b8';
  ctx.lineWidth = 1.6;
  // Outer boundary
  ctx.strokeRect(toX(0), toY(0), PW, PH);
  // Halfway line & center circle
  ctx.beginPath();
  ctx.moveTo(toX(60), toY(0));
  ctx.lineTo(toX(60), toY(80));
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(toX(60), toY(40), (10 / 120) * PW, 0, Math.PI * 2);
  ctx.stroke();

  // Left & Right penalty areas (18-yard)
  ctx.strokeRect(toX(0), toY(18), (18 / 120) * PW, (44 / 80) * PH);
  ctx.strokeRect(toX(102), toY(18), (18 / 120) * PW, (44 / 80) * PH);
  // 6-yard boxes
  ctx.strokeRect(toX(0), toY(30), (6 / 120) * PW, (20 / 80) * PH);
  ctx.strokeRect(toX(114), toY(30), (6 / 120) * PW, (20 / 80) * PH);
  // Goals
  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 2.4;
  ctx.strokeRect(toX(120), toY(36), 8, (8 / 80) * PH);
  ctx.strokeRect(toX(0) - 8, toY(36), 8, (8 / 80) * PH);
}}

function drawLiveVoronoi(players) {{
  if (!chkVoronoi.checked || players.length < 3) return;
  const buf = vImg.data;
  for (let py = 0; py < 64; py++) {{
    const wy = ((py + 0.5) / 64.0) * 80.0;
    for (let px = 0; px < 96; px++) {{
      const wx = ((px + 0.5) / 96.0) * 120.0;
      let bestD = 1e9, bestTeam = 0;
      for (let k = 0; k < players.length; k++) {{
        const dx = wx - players[k][0];
        const dy = wy - players[k][1];
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD) {{ bestD = d2; bestTeam = players[k][2]; }}
      }}
      const off = (py * 96 + px) * 4;
      if (bestTeam === 1) {{
        buf[off] = 239; buf[off + 1] = 68; buf[off + 2] = 68; buf[off + 3] = 56;
      }} else {{
        buf[off] = 59; buf[off + 1] = 130; buf[off + 2] = 246; buf[off + 3] = 56;
      }}
    }}
  }}
  vCtx.putImageData(vImg, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(vCanvas, toX(0), toY(0), PW, PH);
  ctx.restore();
}}

function computeConvexHull(pts) {{
  if (pts.length < 3) return pts;
  const sorted = pts.slice().sort((a, b) => a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const p of sorted) {{
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }}
  const upper = [];
  for (let i = sorted.length - 1; i >= 0; i--) {{
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }}
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}}

function drawTeamShapeHulls(players) {{
  if (!chkShape.checked) return;
  const groups = [
    {{ pts: players.filter(p => p[2] === 1 && p[3] === 0).map(p => [p[0], p[1]]), fill: 'rgba(244, 63, 94, 0.16)', stroke: 'rgba(244, 63, 94, 0.85)' }},
    {{ pts: players.filter(p => p[2] === 0 && p[3] === 0).map(p => [p[0], p[1]]), fill: 'rgba(56, 189, 248, 0.16)', stroke: 'rgba(56, 189, 248, 0.85)' }},
  ];
  for (const g of groups) {{
    if (g.pts.length < 3) continue;
    const hull = computeConvexHull(g.pts);
    if (hull.length < 3) continue;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(toX(hull[0][0]), toY(hull[0][1]));
    for (let i = 1; i < hull.length; i++) ctx.lineTo(toX(hull[i][0]), toY(hull[i][1]));
    ctx.closePath();
    ctx.fillStyle = g.fill;
    ctx.fill();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = g.stroke;
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.restore();
  }}
}}

function drawDefensiveLines(players) {{
  if (!chkLines.checked) return;
  const attOut = players.filter(p => p[2] === 1 && p[3] === 0);
  const defOut = players.filter(p => p[2] === 0 && p[3] === 0);
  const drawLine = (xVal, color, label, topOffset) => {{
    const lx = toX(xVal);
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(lx, toY(0));
    ctx.lineTo(lx, toY(80));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = 'bold 9.5px Segoe UI, sans-serif';
    ctx.textAlign = 'center';
    const meters = Math.round(xVal * 105 / 120);
    const txt = `${{label}} (${{meters}}m)`;
    const tw = ctx.measureText(txt).width + 10;
    const bx = Math.max(PAD_X + tw / 2, Math.min(canvas.width - PAD_X - tw / 2, lx));
    ctx.fillStyle = 'rgba(11, 18, 32, 0.88)';
    ctx.fillRect(bx - tw / 2, toY(topOffset) - 10, tw, 15);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.strokeRect(bx - tw / 2, toY(topOffset) - 10, tw, 15);
    ctx.fillStyle = color;
    ctx.fillText(txt, bx, toY(topOffset) + 1);
    ctx.restore();
  }};
  // Attacking team's deepest outfield player (minimum x)
  if (attOut.length >= 2) {{
    const attBackX = Math.min(...attOut.map(p => p[0]));
    drawLine(attBackX, '#FB7185', 'Ligne ' + DATA.att, 4.5);
  }}
  // Defending team's deepest outfield defender (maximum x, excluding GK)
  if (defOut.length >= 2) {{
    const defBackX = Math.max(...defOut.map(p => p[0]));
    drawLine(defBackX, '#38BDF8', 'Ligne ' + DATA.def, 76.5);
  }}
}}

function estimatePlayerSpeedKmh(fIdx, tid) {{
  const win = 3;
  const i0 = Math.max(0, fIdx - win);
  const i1 = Math.min(DATA.frames.length - 1, fIdx + win);
  if (i1 <= i0) return null;
  const p0 = (DATA.frames[i0].p || []).find(pl => pl[4] === tid);
  const p1 = (DATA.frames[i1].p || []).find(pl => pl[4] === tid);
  if (!p0 || !p1) return null;
  const dt = (i1 - i0) / Math.max(DATA.fps, 10.0);
  if (dt <= 0) return null;
  const dxM = (p1[0] - p0[0]) * (105.0 / 120.0);
  const dyM = (p1[1] - p0[1]) * (68.0 / 80.0);
  const kmh = (Math.hypot(dxM, dyM) / dt) * 3.6;
  return Math.min(36.0, Math.max(0.0, kmh));
}}

function renderFrame(idx) {{
  if (!DATA.frames.length) return;
  curIdx = Math.max(0, Math.min(DATA.frames.length - 1, idx));
  const fr = DATA.frames[curIdx];
  const players = fr.p || [];

  drawPitchLines();
  drawLiveVoronoi(players);
  drawTeamShapeHulls(players);
  drawDefensiveLines(players);

  // Redraw crisp white lines on top of Voronoi
  ctx.strokeStyle = 'rgba(203,213,225,0.65)';
  ctx.lineWidth = 1.2;
  ctx.strokeRect(toX(0), toY(0), PW, PH);
  ctx.strokeRect(toX(102), toY(18), (18 / 120) * PW, (44 / 80) * PH);
  ctx.strokeRect(toX(114), toY(30), (6 / 120) * PW, (20 / 80) * PH);

  // Shooting cone around the shot window if default shooter is visible
  const shooter = players.find(pl => pl[4] === DATA.shooterTid);
  if (shooter && Math.abs(curIdx - DATA.shotIdx) <= 22) {{
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(toX(shooter[0]), toY(shooter[1]));
    ctx.lineTo(toX(120), toY(36));
    ctx.lineTo(toX(120), toY(44));
    ctx.closePath();
    ctx.fillStyle = 'rgba(250, 204, 21, 0.22)';
    ctx.strokeStyle = 'rgba(250, 204, 21, 0.85)';
    ctx.lineWidth = 1.4;
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }}

  // Draw players & GK
  for (let k = 0; k < players.length; k++) {{
    const [x, y, isAtt, isGk, tid] = players[k];
    const cx = toX(x), cy = toY(y);
    const isStar = (DATA.shooterTid !== null && tid === DATA.shooterTid);

    ctx.save();
    if (isGk === 1) {{
      ctx.translate(cx, cy);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = '#00E59B';
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.8;
      ctx.fillRect(-7, -7, 14, 14);
      ctx.strokeRect(-7, -7, 14, 14);
    }} else {{
      ctx.beginPath();
      ctx.arc(cx, cy, isStar ? 10 : 8, 0, Math.PI * 2);
      ctx.fillStyle = isStar ? '#F59E0B' : (isAtt === 1 ? '#F43F5E' : '#38BDF8');
      ctx.fill();
      ctx.lineWidth = isStar ? 2.4 : 1.6;
      ctx.strokeStyle = isStar ? '#0F172A' : '#FFFFFF';
      ctx.stroke();
    }}
    ctx.restore();

    ctx.font = 'bold 9.5px Segoe UI, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillStyle = isStar ? '#FDE68A' : '#F8FAFC';
    const starLabel = DATA.shooterName ? ('★ ' + DATA.shooterName) : ('★ #' + tid);
    const labelText = isStar ? starLabel : ('#' + tid);
    const halfW = Math.ceil(ctx.measureText(labelText).width / 2) + 4;
    const lx = Math.max(8 + halfW, Math.min(canvas.width - 8 - halfW, cx));
    let ly = (cy < PAD_Y + 18) ? (cy + 19) : (cy - 12);
    if (ly > canvas.height - 8) ly = cy - 13;
    ctx.fillText(labelText, lx, ly);

    if (chkSpeed.checked && isGk === 0) {{
      const kmh = estimatePlayerSpeedKmh(curIdx, tid);
      if (kmh !== null) {{
        const isSprint = kmh >= 21.0;
        const speedTxt = `${{kmh.toFixed(0)}} km/h`;
        const spY = (ly > cy) ? (cy - 12) : Math.min(canvas.height - 6, cy + 18);
        ctx.font = 'bold 8.5px JetBrains Mono, Consolas, monospace';
        ctx.fillStyle = isSprint ? '#00E59B' : '#CBD5E1';
        ctx.fillText(speedTxt, lx, spY);
      }}
    }}
  }}

  // Helper: resolve ball position (tracked ball OR tactical shot flight into goal right after shotIdx)
  function getBallAt(fIdx) {{
    if (fIdx < 0 || fIdx >= DATA.frames.length) return null;
    const fObj = DATA.frames[fIdx];
    if (fObj.b && fObj.b.length >= 2) return fObj.b;
    if (fIdx >= DATA.shotIdx && fIdx <= DATA.shotIdx + 16 && DATA.shotIdx < DATA.frames.length) {{
      const shotPlayers = DATA.frames[DATA.shotIdx].p || [];
      const sh = shotPlayers.find(pl => pl[4] === DATA.shooterTid);
      if (sh) {{
        const alpha = Math.min(1.0, (fIdx - DATA.shotIdx) / 15.0);
        return [sh[0] + alpha * (120.0 - sh[0]), sh[1] + alpha * (40.0 - sh[1])];
      }}
    }}
    return null;
  }}

  // Dashed tactical shot trajectory line during shot flight window
  if (curIdx >= DATA.shotIdx && curIdx <= DATA.shotIdx + 18 && DATA.shotIdx < DATA.frames.length) {{
    const shotPlayers = DATA.frames[DATA.shotIdx].p || [];
    const sh = shotPlayers.find(pl => pl[4] === DATA.shooterTid);
    if (sh) {{
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(toX(sh[0]), toY(sh[1]));
      ctx.lineTo(toX(120), toY(40));
      ctx.strokeStyle = 'rgba(253, 224, 71, 0.85)';
      ctx.lineWidth = 2.0;
      ctx.stroke();
      ctx.restore();
    }}
  }}

  // Draw glowing 12-frame ball comet trail + live football marker
  const curBall = getBallAt(curIdx);
  if (curBall) {{
    const trailPts = [];
    for (let tBack = Math.max(0, curIdx - 12); tBack <= curIdx; tBack++) {{
      const bp = getBallAt(tBack);
      if (bp) trailPts.push(bp);
    }}
    if (trailPts.length >= 2) {{
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(toX(trailPts[0][0]), toY(trailPts[0][1]));
      for (let m = 1; m < trailPts.length; m++) {{
        ctx.lineTo(toX(trailPts[m][0]), toY(trailPts[m][1]));
      }}
      ctx.strokeStyle = 'rgba(250, 204, 21, 0.68)';
      ctx.lineWidth = 2.6;
      ctx.lineCap = 'round';
      ctx.stroke();
      ctx.restore();
    }}
    const bx = toX(curBall[0]), by = toY(curBall[1]);
    ctx.save();
    ctx.beginPath();
    ctx.arc(bx, by, 7.2, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(250, 204, 21, 0.35)';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(bx, by, 5.2, 0, Math.PI * 2);
    ctx.fillStyle = '#FFFFFF';
    ctx.fill();
    ctx.lineWidth = 2.0;
    ctx.strokeStyle = '#FACC15';
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(bx, by, 2.0, 0, Math.PI * 2);
    ctx.fillStyle = '#0F172A';
    ctx.fill();
    ctx.restore();
  }}

  scrubber.value = curIdx;
  hudClock.textContent = `Frame #${{fr.i}} / ${{DATA.frames.length - 1}} · ${{fr.t.toFixed(2)}} s`;
}}

function loop(ts) {{
  if (!playing) return;
  if (!lastTs) lastTs = ts;
  const dt = ts - lastTs;
  lastTs = ts;
  accMs += dt * parseFloat(speedSel.value);
  const frameMs = 1000.0 / Math.max(DATA.fps, 10.0);
  if (accMs >= frameMs) {{
    const step = Math.floor(accMs / frameMs);
    accMs -= step * frameMs;
    const nextIdx = curIdx + step;
    if (nextIdx >= DATA.frames.length) {{
      curIdx = 0;
    }} else {{
      curIdx = nextIdx;
    }}
    renderFrame(curIdx);
  }}
  requestAnimationFrame(loop);
}}

btnPlay.addEventListener('click', () => {{
  playing = !playing;
  btnPlay.textContent = playing ? '⏸ Pause' : '▶ Play';
  if (playing) {{
    lastTs = 0;
    accMs = 0;
    requestAnimationFrame(loop);
  }}
}});

btnReset.addEventListener('click', () => {{
  playing = false;
  btnPlay.textContent = '▶ Play';
  renderFrame(0);
}});

btnShot.addEventListener('click', () => {{
  playing = false;
  btnPlay.textContent = '▶ Play';
  renderFrame(DATA.shotIdx);
}});

scrubber.addEventListener('input', (e) => {{
  playing = false;
  btnPlay.textContent = '▶ Play';
  renderFrame(parseInt(e.target.value, 10));
}});

chkVoronoi.addEventListener('change', () => renderFrame(curIdx));
chkLines.addEventListener('change', () => renderFrame(curIdx));
chkShape.addEventListener('change', () => renderFrame(curIdx));
chkSpeed.addEventListener('change', () => renderFrame(curIdx));

renderFrame(DATA.shotIdx);
</script>
</body>
</html>"""
