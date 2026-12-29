"""Tactical Formations (Starting XI & Tactical Shifts) and Goal Autopsy ('Autopsie Tactique des Buts').

Extracts chronological formations and shape changes from raw StatsBomb event JSONs,
and reconstructs the defensive/tactical sequence preceding every match goal (including
180-degree coordinate alignment into the scoring team's attacking frame and optional
StatsBomb 360 freeze-frame context).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Polygon
import matplotlib.pyplot as plt
from mplsoccer import Pitch

from src.features import GOAL_POST_LEFT, GOAL_POST_RIGHT, GOAL_X, GOAL_Y_CENTER
from src.features_360 import _summarize_shot_frame, point_in_triangle
from src.player_labels import ALIASES as PLAYER_ALIASES

SHORT_NAME_OVERRIDES: dict[str, str] = {
    **PLAYER_ALIASES,
    "Cristiano Ronaldo dos Santos Aveiro": "C. Ronaldo",
    "Achraf Hakimi Mouh": "Hakimi",
    "Yahia Attiyat Allah": "Attiyat Allah",
    "Munir Mohand Mohamedi": "Munir",
    "João Félix Sequeira": "João Félix",
    "Vinícius José Paixão de Oliveira Júnior": "Vinícius Jr",
    "Rodrygo Silva de Goes": "Rodrygo",
    "Raphael Dias Belloli": "Raphinha",
    "Richarlison de Andrade": "Richarlison",
    "Carlos Henrique Casimiro": "Casemiro",
    "Bruno Miguel Borges Fernandes": "B. Fernandes",
    "Bernardo Mota Veiga de Carvalho e Silva": "B. Silva",
    "Rafael Alexandre da Conceição Leão": "Rafael Leão",
    "Pedro González López": "Pedri",
    "Pablo Martín Páez Gavira": "Gavi",
    "Álvaro Borja Morata Martín": "Morata",
    "Ferrán Torres García": "Ferran Torres",
    "Daniel Olmo Carvajal": "Dani Olmo",
    "Marco Asensio Willemsen": "Asensio",
    "Sergio Busquets i Burgos": "Busquets",
    "Rodrigo Hernández Cascante": "Rodri",
    "Jordi Alba Ramos": "Jordi Alba",
    "Daniel Carvajal Ramos": "Carvajal",
    "Unai Simón Mendibil": "Unai Simón",
    "Enzo Jeremías Fernández": "Enzo Fernández",
    "Ángel Fabián Di María Hernández": "Di María",
    "Rodrigo Javier De Paul": "De Paul",
    "Damián Emiliano Martínez": "E. Martínez",
}

# Standard StatsBomb 25 tactical positions mapped to a 120x80 horizontal pitch (Left -> Right)
POSITION_COORDS: dict[str, tuple[float, float]] = {
    "Goalkeeper": (9.0, 40.0),
    "Right Back": (29.0, 69.0),
    "Right Wing Back": (45.0, 71.0),
    "Right Center Back": (26.0, 52.0),
    "Center Back": (24.0, 40.0),
    "Left Center Back": (26.0, 28.0),
    "Left Back": (29.0, 11.0),
    "Left Wing Back": (45.0, 9.0),
    "Right Defensive Midfield": (48.0, 52.0),
    "Center Defensive Midfield": (46.0, 40.0),
    "Left Defensive Midfield": (48.0, 28.0),
    "Right Midfield": (65.0, 69.0),
    "Right Center Midfield": (64.0, 54.0),
    "Center Midfield": (62.0, 40.0),
    "Left Center Midfield": (64.0, 26.0),
    "Left Midfield": (65.0, 11.0),
    "Right Attacking Midfield": (82.0, 56.0),
    "Center Attacking Midfield": (82.0, 40.0),
    "Left Attacking Midfield": (82.0, 24.0),
    "Right Wing": (92.0, 68.0),
    "Left Wing": (92.0, 12.0),
    "Right Center Forward": (102.0, 50.0),
    "Center Forward": (104.0, 40.0),
    "Left Center Forward": (102.0, 30.0),
    "Secondary Striker": (92.0, 40.0),
}

FAULT_META: dict[str, dict[str, str]] = {
    "Error": {"label": "Erreur directe", "severity": "critical", "marker": "error"},
    "Miscontrol": {"label": "Contrôle manqué", "severity": "major", "marker": "error"},
    "Dispossessed": {"label": "Ballon perdu sous pression", "severity": "major", "marker": "error"},
    "Dribbled Past": {"label": "Défenseur éliminé (1v1)", "severity": "warning", "marker": "beaten"},
    "Foul Committed": {"label": "Faute en zone dangereuse", "severity": "warning", "marker": "error"},
}


def load_raw_match_events(match_id: int, data_root: str | Path) -> list[dict[str, Any]]:
    """Load the raw StatsBomb events JSON list for a match."""
    ev_path = Path(data_root) / "events" / f"{int(match_id)}.json"
    if not ev_path.is_file():
        return []
    data = json.loads(ev_path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []


def format_formation_code(code: Any) -> str:
    """Convert StatsBomb numeric formation (e.g. 433, 4411) to readable string ('4-3-3', '4-4-1-1')."""
    text = str(code or "").strip()
    if not text:
        return "N/D"
    if "-" in text:
        return text
    return "-".join(list(text))


def short_player_name(full_name: str) -> str:
    """Shorten a full StatsBomb name for readable pitch labels."""
    clean = str(full_name or "").strip()
    if not clean:
        return ""
    if clean == "But contre son camp (CSC)":
        return "CSC"
    if clean.startswith("CSC (") and clean.endswith(")"):
        inner = clean[5:-1].strip()
        return f"CSC {short_player_name(inner)}" if inner else "CSC"
    if clean in SHORT_NAME_OVERRIDES:
        return SHORT_NAME_OVERRIDES[clean][:16]
    parts = clean.split()
    if len(parts) == 1:
        return parts[0][:14]
    # Keep last token (or last two if short particle like 'de', 'el', 'al')
    if len(parts) >= 3 and parts[-2].lower() in ("el", "al", "de", "da", "van", "von", "di", "la", "le", "ben"):
        return f"{parts[-2]} {parts[-1]}"[:16]
    return parts[-1][:14]


def _to_attacking_frame(loc: list[float] | tuple[float, float], is_scoring_team: bool) -> tuple[float, float]:
    """Align coordinates into the scoring team's attacking orientation (Left -> Right, goal at x=120)."""
    x, y = float(loc[0]), float(loc[1])
    if is_scoring_team:
        return x, y
    return 120.0 - x, 80.0 - y


def extract_tactical_formations(raw_events: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract Starting XI and all Tactical Shifts per team with shape-change detection."""
    snapshots: list[dict[str, Any]] = []
    last_formation_by_team: dict[str, str] = {}
    last_players_by_team: dict[str, set[str]] = {}

    for ev in raw_events:
        ev_type = (ev.get("type") or {}).get("name", "")
        if ev_type not in ("Starting XI", "Tactical Shift"):
            continue
        tactics = ev.get("tactics") or {}
        team = (ev.get("team") or {}).get("name", "Inconnu")
        formation = format_formation_code(tactics.get("formation"))
        minute = int(ev.get("minute", 0))
        second = int(ev.get("second", 0))
        period = int(ev.get("period", 1))

        lineup_out = []
        current_names: set[str] = set()
        for entry in tactics.get("lineup") or []:
            p_name = (entry.get("player") or {}).get("name", "")
            pos_name = (entry.get("position") or {}).get("name", "")
            jersey = entry.get("jersey_number", "")
            px, py = POSITION_COORDS.get(pos_name, (60.0, 40.0))
            lineup_out.append(
                {
                    "player_name": p_name,
                    "short_name": short_player_name(p_name),
                    "position": pos_name,
                    "jersey_number": jersey,
                    "x": px,
                    "y": py,
                }
            )
            current_names.add(p_name)

        prev_form = last_formation_by_team.get(team)
        prev_players = last_players_by_team.get(team, set())
        if ev_type == "Starting XI":
            change_kind = "XI de départ"
            change_summary = f"Système initial {formation}"
        elif prev_form and prev_form != formation:
            change_kind = "Changement de système"
            change_summary = f"{prev_form} → {formation}"
        else:
            entered = sorted(current_names - prev_players)
            if entered:
                change_kind = "Ajustement post-remplacement"
                change_summary = f"Maintien {formation} (+{short_player_name(entered[0])})"
            else:
                change_kind = "Réorganisation des postes"
                change_summary = f"Permutation interne en {formation}"

        last_formation_by_team[team] = formation
        last_players_by_team[team] = current_names

        snapshots.append(
            {
                "team": team,
                "event_type": ev_type,
                "period": period,
                "minute": minute,
                "second": second,
                "clock": f"{minute:02d}:{second:02d}",
                "formation": formation,
                "previous_formation": prev_form,
                "change_kind": change_kind,
                "change_summary": change_summary,
                "lineup": lineup_out,
            }
        )

    by_team: dict[str, list[dict[str, Any]]] = {}
    for snap in snapshots:
        by_team.setdefault(snap["team"], []).append(snap)

    return {
        "teams": list(by_team.keys()),
        "snapshots": snapshots,
        "by_team": by_team,
    }


def extract_goal_autopsies(
    raw_events: list[dict[str, Any]],
    three_sixty_map: dict[str, dict[str, Any]] | None = None,
    lookback_seconds: int = 15,
    max_buildup_actions: int = 8,
) -> list[dict[str, Any]]:
    """Build a structured tactical autopsy for every non-shootout goal in a match."""
    ts_map = three_sixty_map or {}
    autopsies: list[dict[str, Any]] = []

    for idx, ev in enumerate(raw_events):
        ev_type = (ev.get("type") or {}).get("name", "")
        period = int(ev.get("period", 1))
        if period == 5:  # Exclude penalty shootouts
            continue

        is_shot_goal = ev_type == "Shot" and ((ev.get("shot") or {}).get("outcome") or {}).get("name") == "Goal"
        is_own_goal = ev_type == "Own Goal For"
        if not (is_shot_goal or is_own_goal):
            continue

        scoring_team = (ev.get("team") or {}).get("name", "Inconnu")
        goal_minute = int(ev.get("minute", 0))
        goal_second = int(ev.get("second", 0))
        goal_time_sec = goal_minute * 60 + goal_second
        goal_loc = ev.get("location") or [114.0, 40.0]
        gx, gy = float(goal_loc[0]), float(goal_loc[1])

        # Identify scorer or own-goal defender
        own_goal_defender = None
        if is_own_goal:
            scorer_name = "But contre son camp (CSC)"
            # Prefer paired 'Own Goal Against' (may appear right before or right after 'Own Goal For')
            neighbor_indices = [
                k for k in (idx + 1, idx - 1, idx + 2, idx - 2, idx - 3) if 0 <= k < len(raw_events) and k != idx
            ]
            for nb in neighbor_indices:
                nb_ev = raw_events[nb]
                nb_team = (nb_ev.get("team") or {}).get("name", "")
                nb_type = (nb_ev.get("type") or {}).get("name", "")
                if nb_team != scoring_team and nb_type == "Own Goal Against":
                    own_goal_defender = (nb_ev.get("player") or {}).get("name")
                    if own_goal_defender:
                        scorer_name = f"CSC ({own_goal_defender})"
                        break
            if not own_goal_defender:
                for back in range(max(0, idx - 3), idx):
                    prev_ev = raw_events[back]
                    prev_team = (prev_ev.get("team") or {}).get("name", "")
                    prev_type = (prev_ev.get("type") or {}).get("name", "")
                    if prev_team != scoring_team and prev_type in ("Clearance", "Block"):
                        own_goal_defender = (prev_ev.get("player") or {}).get("name")
                        if own_goal_defender:
                            scorer_name = f"CSC ({own_goal_defender})"
                            break
        else:
            scorer_name = (ev.get("player") or {}).get("name", "Inconnu")

        # Scan events in the lookback window (same period, within lookback_seconds)
        window_events: list[tuple[int, dict[str, Any], int]] = []
        for j in range(max(0, idx - 35), idx):
            pe = raw_events[j]
            if int(pe.get("period", 0)) != period:
                continue
            p_sec = int(pe.get("minute", 0)) * 60 + int(pe.get("second", 0))
            dt = goal_time_sec - p_sec
            if 0 <= dt <= lookback_seconds:
                window_events.append((j, pe, dt))

        # 1. Extract defensive faults & beaten defenders (conceding team only, rotated 180 deg)
        defensive_faults: list[dict[str, Any]] = []
        beaten_defenders: list[dict[str, Any]] = []
        pressing_triggers: list[dict[str, Any]] = []
        conceding_team_name = ""

        for j, pe, dt in window_events:
            p_team = (pe.get("team") or {}).get("name", "")
            p_type = (pe.get("type") or {}).get("name", "")
            p_player = (pe.get("player") or {}).get("name", "")
            p_loc = pe.get("location")
            is_scoring = p_team == scoring_team

            if not is_scoring and p_team:
                conceding_team_name = p_team

            if is_scoring and p_type == "Pressure" and p_loc:
                ax, ay = _to_attacking_frame(p_loc, True)
                pressing_triggers.append(
                    {
                        "index": j,
                        "dt": dt,
                        "clock": f"{int(pe.get('minute', 0)):02d}:{int(pe.get('second', 0)):02d}",
                        "player": p_player,
                        "x": ax,
                        "y": ay,
                    }
                )

            if not is_scoring and p_loc and p_type in FAULT_META:
                ax, ay = _to_attacking_frame(p_loc, False)
                # Filter fouls outside dangerous half/zone unless directly leading to set-piece goal
                if p_type == "Foul Committed" and ax < 78.0:
                    continue
                meta = FAULT_META[p_type]
                item = {
                    "index": j,
                    "dt": dt,
                    "clock": f"{int(pe.get('minute', 0)):02d}:{int(pe.get('second', 0)):02d}",
                    "event_type": p_type,
                    "label": meta["label"],
                    "severity": meta["severity"],
                    "marker": meta["marker"],
                    "team": p_team,
                    "player": p_player,
                    "short_name": short_player_name(p_player),
                    "x": ax,
                    "y": ay,
                }
                defensive_faults.append(item)
                if p_type == "Dribbled Past":
                    beaten_defenders.append(item)

            # Dangerous failed pass by conceding team inside their defensive third right before turnover
            if not is_scoring and p_type == "Pass" and p_loc:
                pass_out = ((pe.get("pass") or {}).get("outcome") or {}).get("name")
                if pass_out == "Incomplete":
                    ax, ay = _to_attacking_frame(p_loc, False)
                    if ax >= 82.0 and dt <= 10:
                        defensive_faults.append(
                            {
                                "index": j,
                                "dt": dt,
                                "clock": f"{int(pe.get('minute', 0)):02d}:{int(pe.get('second', 0)):02d}",
                                "event_type": "Turnover Pass",
                                "label": "Relance manquée en zone défensive",
                                "severity": "major",
                                "marker": "error",
                                "team": p_team,
                                "player": p_player,
                                "short_name": short_player_name(p_player),
                                "x": ax,
                                "y": ay,
                            }
                        )

        # Select primary fault: prioritize 'critical' (Error), then closest 'major' (Miscontrol/Dispossessed/Turnover), else closest 'warning'
        severity_rank = {"critical": 0, "major": 1, "warning": 2}
        defensive_faults_sorted = sorted(
            defensive_faults,
            key=lambda f: (severity_rank.get(f["severity"], 9), f["dt"]),
        )
        primary_fault = defensive_faults_sorted[0] if defensive_faults_sorted else None

        # 2. Extract attacking build-up sequence (Pass, Carry, Ball Recovery, Dribble)
        # If there is a clear critical/major turnover in the window, start build-up right from that point
        # so the pitch stays super crisp (otherwise keep the last `max_buildup_actions` scoring-team actions).
        cutoff_index = -1
        if primary_fault is not None and primary_fault["severity"] in ("critical", "major"):
            cutoff_index = primary_fault["index"]

        raw_buildup: list[dict[str, Any]] = []
        for j, pe, dt in window_events:
            if j < cutoff_index:
                continue
            p_team = (pe.get("team") or {}).get("name", "")
            if p_team != scoring_team:
                continue
            p_type = (pe.get("type") or {}).get("name", "")
            p_loc = pe.get("location")
            if not p_loc:
                continue
            p_player = (pe.get("player") or {}).get("name", "")
            if p_type == "Pass":
                pass_info = pe.get("pass") or {}
                end_loc = pass_info.get("end_location")
                if not end_loc:
                    continue
                # Keep completed passes, OR final incomplete cross on own-goal
                outcome = (pass_info.get("outcome") or {}).get("name")
                if outcome is not None and not is_own_goal:
                    continue
                sx, sy = _to_attacking_frame(p_loc, True)
                ex, ey = _to_attacking_frame(end_loc, True)
                dist = math.hypot(ex - sx, ey - sy)
                raw_buildup.append(
                    {
                        "index": j,
                        "dt": dt,
                        "clock": f"{int(pe.get('minute', 0)):02d}:{int(pe.get('second', 0)):02d}",
                        "kind": "Pass",
                        "player": p_player,
                        "short_name": short_player_name(p_player),
                        "x": sx,
                        "y": sy,
                        "end_x": ex,
                        "end_y": ey,
                        "distance": round(dist, 1),
                        "is_cross": bool(pass_info.get("cross")),
                    }
                )
            elif p_type == "Carry":
                end_loc = (pe.get("carry") or {}).get("end_location")
                if not end_loc:
                    continue
                sx, sy = _to_attacking_frame(p_loc, True)
                ex, ey = _to_attacking_frame(end_loc, True)
                dist = math.hypot(ex - sx, ey - sy)
                if dist < 2.0:  # Skip micro-carries (< 2u) to keep diagram uncluttered
                    continue
                raw_buildup.append(
                    {
                        "index": j,
                        "dt": dt,
                        "clock": f"{int(pe.get('minute', 0)):02d}:{int(pe.get('second', 0)):02d}",
                        "kind": "Carry",
                        "player": p_player,
                        "short_name": short_player_name(p_player),
                        "x": sx,
                        "y": sy,
                        "end_x": ex,
                        "end_y": ey,
                        "distance": round(dist, 1),
                        "is_cross": False,
                    }
                )
            elif p_type == "Ball Recovery":
                sx, sy = _to_attacking_frame(p_loc, True)
                raw_buildup.append(
                    {
                        "index": j,
                        "dt": dt,
                        "clock": f"{int(pe.get('minute', 0)):02d}:{int(pe.get('second', 0)):02d}",
                        "kind": "Recovery",
                        "player": p_player,
                        "short_name": short_player_name(p_player),
                        "x": sx,
                        "y": sy,
                        "end_x": sx,
                        "end_y": sy,
                        "distance": 0.0,
                        "is_cross": False,
                    }
                )

        buildup_steps = raw_buildup[-max_buildup_actions:]

        # 3. StatsBomb 360 context on the goal shot (when available)
        context_360: dict[str, Any] = {"available": False}
        if is_shot_goal and ev.get("id") in ts_map:
            frame = ts_map[ev["id"]]
            summ = _summarize_shot_frame(gx, gy, frame)
            gk_loc = None
            in_cone_locs: list[tuple[float, float]] = []
            out_cone_locs: list[tuple[float, float]] = []
            for p in frame.get("freeze_frame") or []:
                loc = p.get("location")
                if not (isinstance(loc, list) and len(loc) >= 2):
                    continue
                px, py = float(loc[0]), float(loc[1])
                if p.get("actor") or p.get("teammate"):
                    continue
                if p.get("keeper"):
                    gk_loc = (px, py)
                elif point_in_triangle(px, py, gx, gy, GOAL_X, GOAL_POST_LEFT, GOAL_X, GOAL_POST_RIGHT):
                    in_cone_locs.append((px, py))
                else:
                    out_cone_locs.append((px, py))

            def _clean_float(val):
                return (
                    None
                    if (val is None or (isinstance(val, float) and not math.isfinite(val)))
                    else round(float(val), 1)
                )

            context_360 = {
                "available": True,
                "defenders_in_cone": int(summ["defenders_in_cone"]) if math.isfinite(summ["defenders_in_cone"]) else 0,
                "nearest_defender_dist": _clean_float(summ["nearest_defender_dist"]),
                "opponents_within_3m": (
                    int(summ["opponents_within_3m"]) if math.isfinite(summ["opponents_within_3m"]) else 0
                ),
                "gk_in_cone": bool(summ["gk_in_cone"] >= 0.5) if math.isfinite(summ["gk_in_cone"]) else None,
                "gk_dist_to_goal": _clean_float(summ["gk_dist_to_goal"]),
                "gk_loc": gk_loc,
                "in_cone_locs": in_cone_locs,
                "out_cone_locs": out_cone_locs,
            }

        # 4. Synthesize clear, honest French tactical summary for live presentation
        shot_dist = round(math.hypot(GOAL_X - gx, GOAL_Y_CENTER - gy), 1)
        statsbomb_xg = (ev.get("shot") or {}).get("statsbomb_xg") if is_shot_goal else None
        body_part = ((ev.get("shot") or {}).get("body_part") or {}).get("name", "") if is_shot_goal else ""
        shot_type = ((ev.get("shot") or {}).get("type") or {}).get("name", "") if is_shot_goal else ""
        play_pattern = (ev.get("play_pattern") or {}).get("name", "")

        bullets: list[str] = []
        tags: list[str] = []

        if primary_fault is not None:
            near_press = [
                pt
                for pt in pressing_triggers
                if abs(pt["dt"] - primary_fault["dt"]) <= 3
                and math.hypot(pt["x"] - primary_fault["x"], pt["y"] - primary_fault["y"]) <= 12.0
            ]
            press_note = f" (sous pressing de {near_press[0]['player']})" if near_press else ""
            if primary_fault["event_type"] == "Error":
                tags.append("Erreur directe")
                bullets.append(
                    f"❌ Erreur décisive (-{primary_fault['dt']}s) : **{primary_fault['player']}** — "
                    f"Erreur directe enregistrée en zone dangereuse{press_note}."
                )
            elif primary_fault["event_type"] == "Dribbled Past":
                tags.append("Duel 1v1 perdu")
                bullets.append(
                    f"⚠️ Défenseur éliminé (-{primary_fault['dt']}s) : **{primary_fault['player']}** "
                    f"battu en 1 contre 1 juste avant la passe/finition."
                )
            else:
                tags.append(primary_fault["label"])
                bullets.append(
                    f"❌ Perte de balle (-{primary_fault['dt']}s) : **{primary_fault['player']}** — "
                    f"{primary_fault['label']}{press_note}."
                )
            # Also list beaten defenders separately if primary fault wasn't Dribbled Past
            for bd in beaten_defenders:
                if bd["index"] != primary_fault["index"]:
                    bullets.append(f"⚠️ Duel perdu (-{bd['dt']}s) : **{bd['player']}** éliminé sur l'action.")
                    break
        elif shot_type == "Penalty":
            tags.append("Penalty")
            bullets.append(
                "🎯 Penalty transformé : la faute initiale est antérieure à la fenêtre de 15s (coup de pied arrêté au point de penalty)."
            )
        elif shot_type == "Free Kick":
            tags.append("Coup franc direct")
            bullets.append(
                "🎯 Coup franc direct : faute initiale hors fenêtre de 15s (frappe directe sur coup de pied arrêté)."
            )
        else:
            tags.append("Action collective propre")
            bullets.append(
                f"✅ Aucune erreur individuelle enregistrée dans les {lookback_seconds}s précédant le but : "
                f"séquence construite en {play_pattern or 'jeu placé'}."
            )

        # Build-up highlight
        passes_only = [s for s in buildup_steps if s["kind"] == "Pass"]
        if is_own_goal:
            tags.append("But contre son camp")
            last_pass = passes_only[-1] if passes_only else None
            cross_txt = f"centre/passe de **{last_pass['player']}** " if last_pass else "action adverse "
            og_txt = (
                f"dévié dans son propre but par **{own_goal_defender}**"
                if own_goal_defender
                else "conclu par un but contre son camp"
            )
            bullets.append(f"⚡ Finition : {cross_txt}{og_txt}.")
        elif shot_type == "Penalty":
            bullets.append(f"⚡ Finition sur penalty : tir de **{scorer_name}** à {shot_dist:.1f} u du but.")
        elif shot_type == "Free Kick":
            bullets.append(
                f"⚡ Finition sur coup franc direct : frappe de **{scorer_name}** à {shot_dist:.1f} u du but."
            )
        else:
            longest_pass = max(passes_only, key=lambda s: s["distance"]) if passes_only else None
            if longest_pass and longest_pass["distance"] >= 28.0:
                tags.append("Passe longue décisive")
                bullets.append(
                    f"⚡ Déclencheur offensif : passe longue de **{longest_pass['player']}** ({longest_pass['distance']:.0f} u) "
                    f"suivie de la finition de **{scorer_name}** à {shot_dist:.1f} u du but."
                )
            elif passes_only:
                bullets.append(
                    f"⚡ Séquence offensive : {len(passes_only)} passe(s) dans les {lookback_seconds}s, "
                    f"dernière passe de **{passes_only[-1]['player']}**, tir de **{scorer_name}** à {shot_dist:.1f} u."
                )
            else:
                bullets.append(
                    f"⚡ Transition rapide : récupération haute puis frappe directe de **{scorer_name}** à {shot_dist:.1f} u du but."
                )

        # 360 shot snapshot highlight
        if context_360["available"]:
            c360_parts = [f"{context_360['defenders_in_cone']} défenseur(s) dans le cône"]
            if context_360["nearest_defender_dist"] is not None:
                c360_parts.append(f"plus proche défenseur à {context_360['nearest_defender_dist']:.1f} u")
            if context_360["gk_dist_to_goal"] is not None:
                gk_d = context_360["gk_dist_to_goal"]
                gk_extra = " (gardien très avancé !)" if gk_d >= 10.0 else ""
                if gk_d >= 10.0:
                    tags.append("Gardien hors de sa ligne")
                c360_parts.append(f"gardien à {gk_d:.1f} u de sa ligne{gk_extra}")
            bullets.append("🎥 Contexte 360 au tir : " + " · ".join(c360_parts) + ".")

        headline = " · ".join(tags[:2]) if tags else "Analyse du but"
        label = f"{goal_minute:02d}'{goal_second:02d} — {scorer_name} ({scoring_team}) | {headline}"

        autopsies.append(
            {
                "goal_number": len(autopsies) + 1,
                "event_id": ev.get("id"),
                "label": label,
                "headline": headline,
                "period": period,
                "minute": goal_minute,
                "second": goal_second,
                "clock": f"{goal_minute:02d}:{goal_second:02d}",
                "scoring_team": scoring_team,
                "conceding_team": conceding_team_name,
                "scorer": scorer_name,
                "is_own_goal": is_own_goal,
                "shot_x": gx,
                "shot_y": gy,
                "shot_distance": shot_dist,
                "body_part": body_part,
                "play_pattern": play_pattern,
                "statsbomb_xg": round(float(statsbomb_xg), 3) if statsbomb_xg is not None else None,
                "primary_fault": primary_fault,
                "defensive_faults": defensive_faults_sorted,
                "beaten_defenders": beaten_defenders,
                "buildup_steps": buildup_steps,
                "context_360": context_360,
                "diagnosis_bullets": bullets,
            }
        )

    return autopsies


def plot_formation_pitch(snapshot: dict[str, Any], accent_color: str = "#00E59B") -> plt.Figure:
    """Draw a clean broadcast-style tactical lineup pitch for one Starting XI or Tactical Shift."""
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#0B1220", line_color="#94A3B8", goal_type="box")
    fig, ax = pitch.draw(figsize=(7.2, 4.8))
    fig.patch.set_facecolor("#0B1220")

    lineup = snapshot.get("lineup") or []
    for player in lineup:
        px, py = float(player["x"]), float(player["y"])
        is_gk = player["position"] == "Goalkeeper"
        node_color = "#f59e0b" if is_gk else accent_color
        pitch.scatter([px], [py], s=420, c=node_color, edgecolors="#ffffff", linewidth=1.6, ax=ax, zorder=4)
        jersey = str(player.get("jersey_number", ""))
        ax.text(px, py, jersey, color="#0f172a", fontsize=8.5, weight="bold", ha="center", va="center", zorder=5)
        ax.text(
            px,
            py + 5.2,
            player["short_name"],
            color="#f8fafc",
            fontsize=7.8,
            weight="bold",
            ha="center",
            va="top",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#0f172a", alpha=0.72, edgecolor="none"),
            zorder=5,
        )

    ax.set_title(
        f"{snapshot['team']} · {snapshot['formation']}  ({snapshot['clock']} — {snapshot['change_kind']})",
        color="#ffffff",
        fontsize=11,
        weight="bold",
        pad=10,
    )
    return fig


def _box_overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ox = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    oy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ox * oy


def _place_pitch_label(
    anchor_x: float,
    anchor_y: float,
    text: str,
    placed_boxes: list[tuple[float, float, float, float]],
    candidate_offsets: list[tuple[float, float]],
    char_width: float = 1.05,
    line_height: float = 3.4,
) -> tuple[float, float]:
    """Choose a clean non-overlapping, in-bounds center coordinate for a pitch callout box."""
    lines = text.splitlines() or [text]
    max_len = max(len(line) for line in lines)
    half_w = max(5.5, (max_len * char_width) / 2.0 + 1.8)
    half_h = max(2.2, (len(lines) * line_height) / 2.0 + 1.1)

    best_pos = (anchor_x, anchor_y)
    best_cost = float("inf")

    for rank, (dx, dy) in enumerate(candidate_offsets):
        cx = min(max(anchor_x + dx, half_w + 1.5), 120.0 - half_w - 1.5)
        cy = min(max(anchor_y + dy, half_h + 1.8), 80.0 - half_h - 1.8)
        cand_box = (cx - half_w, cy - half_h, cx + half_w, cy + half_h)
        overlap = sum(_box_overlap_area(cand_box, b) for b in placed_boxes)
        dist_pen = 0.02 * math.hypot(cx - anchor_x, cy - anchor_y) + 0.01 * rank
        cost = overlap * 100.0 + dist_pen
        if overlap <= 0.0:
            placed_boxes.append(cand_box)
            return cx, cy
        if cost < best_cost:
            best_cost = cost
            best_pos = (cx, cy)

    cx, cy = best_pos
    placed_boxes.append((cx - half_w, cy - half_h, cx + half_w, cy + half_h))
    return cx, cy


def plot_goal_autopsy_pitch(autopsy: dict[str, Any]) -> plt.Figure:
    """Draw one clear tactical pitch per goal: fault (X red) -> build-up arrows -> beaten defender -> shot/goal (* gold)."""
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#0B1220", line_color="#94A3B8", goal_type="box")
    fig, ax = pitch.draw(figsize=(9.5, 6.0))
    fig.patch.set_facecolor("#0B1220")

    gx, gy = float(autopsy["shot_x"]), float(autopsy["shot_y"])

    # Pick legend corner (upper left vs lower left) away from action/labels
    probe_pts: list[tuple[float, float]] = [(gx, gy)]
    for step in autopsy.get("buildup_steps") or []:
        probe_pts.append(((step["x"] + step["end_x"]) / 2.0, (step["y"] + step["end_y"]) / 2.0))
    primary = autopsy.get("primary_fault")
    if primary is not None:
        probe_pts.append((float(primary["x"]), float(primary["y"])))
    for bd in autopsy.get("beaten_defenders") or []:
        probe_pts.append((float(bd["x"]), float(bd["y"])))

    ul_hits = sum(1 for px, py in probe_pts if px < 46.0 and py < 28.0)
    ll_hits = sum(1 for px, py in probe_pts if px < 46.0 and py > 52.0)
    legend_loc = "lower left" if ul_hits > ll_hits else "upper left"
    legend_box = (0.0, 52.0, 44.0, 80.0) if legend_loc == "lower left" else (0.0, 0.0, 44.0, 28.0)
    placed_boxes: list[tuple[float, float, float, float]] = [legend_box]

    # 1. Shooting cone for regular shot goals
    if not autopsy["is_own_goal"]:
        ax.add_patch(
            Polygon(
                [(gx, gy), (GOAL_X, GOAL_POST_LEFT), (GOAL_X, GOAL_POST_RIGHT)],
                closed=True,
                facecolor="#eab308",
                edgecolor="#eab308",
                linewidth=1.1,
                alpha=0.14,
                zorder=1,
                label="Cône de tir",
            )
        )

    # 2. Optional 360 context (defenders + goalkeeper)
    c360 = autopsy.get("context_360") or {}
    if c360.get("available"):
        out_locs = c360.get("out_cone_locs") or []
        in_locs = c360.get("in_cone_locs") or []
        if out_locs:
            pitch.scatter(
                [p[0] for p in out_locs],
                [p[1] for p in out_locs],
                s=75,
                c="#64748b",
                alpha=0.65,
                edgecolors="#e2e8f0",
                linewidth=0.8,
                ax=ax,
                zorder=2,
                label="Défenseurs 360 (hors cône)",
            )
        if in_locs:
            pitch.scatter(
                [p[0] for p in in_locs],
                [p[1] for p in in_locs],
                s=115,
                c="#fb7185",
                alpha=0.85,
                edgecolors="#fef08a",
                linewidth=1.0,
                ax=ax,
                zorder=3,
                label="Défenseurs 360 (dans cône)",
            )
        gk_loc = c360.get("gk_loc")
        if gk_loc:
            pitch.scatter(
                [gk_loc[0]],
                [gk_loc[1]],
                s=170,
                c="#a855f7",
                marker="D",
                edgecolors="#ffffff",
                linewidth=1.2,
                ax=ax,
                zorder=4,
                label="Gardien (360)",
            )

    # 3. Build-up arrows & markers (Pass = solid cyan, Carry = dashed emerald)
    pass_labeled = False
    carry_labeled = False
    pending_pass_labels: list[tuple[float, float, str]] = []
    for step_idx, step in enumerate(autopsy.get("buildup_steps") or [], start=1):
        kind = step["kind"]
        if kind == "Pass":
            pitch.arrows(
                step["x"],
                step["y"],
                step["end_x"],
                step["end_y"],
                width=2.1,
                headwidth=6,
                headlength=6,
                color="#38bdf8",
                ax=ax,
                zorder=3,
                label="Passe décisive / construction" if not pass_labeled else None,
            )
            pass_labeled = True
            mid_x, mid_y = (step["x"] + step["end_x"]) / 2.0, (step["y"] + step["end_y"]) / 2.0
            pending_pass_labels.append((mid_x, mid_y, f"{step_idx}. {step['short_name']}"))
        elif kind == "Carry":
            ax.plot(
                [step["x"], step["end_x"]],
                [step["y"], step["end_y"]],
                linestyle="--",
                linewidth=2.0,
                color="#34d399",
                zorder=3,
                label="Conduite de balle" if not carry_labeled else None,
            )
            carry_labeled = True
        elif kind == "Recovery":
            pitch.scatter(
                [step["x"]],
                [step["y"]],
                s=105,
                c="#22c55e",
                marker="o",
                edgecolors="#ffffff",
                linewidth=1.1,
                ax=ax,
                zorder=4,
            )

    # 4. Goal Shot / Own Goal marker + highest-priority label
    ax.plot([gx, GOAL_X], [gy, GOAL_Y_CENTER], color="#facc15", linewidth=2.2, linestyle=":", zorder=4)
    pitch.scatter(
        [gx],
        [gy],
        s=340,
        c="#facc15",
        marker="*",
        edgecolors="#ffffff",
        linewidth=1.5,
        ax=ax,
        zorder=7,
        label="Tir / But (★)",
    )
    goal_text = f"BUT {autopsy['clock']} · {short_player_name(autopsy['scorer'])}"
    glx, gly = _place_pitch_label(
        gx,
        gy,
        goal_text,
        placed_boxes,
        candidate_offsets=[
            (-4.0, -6.5),
            (-4.0, 6.5),
            (-10.0, -6.5),
            (-10.0, 6.5),
            (-4.0, -12.0),
            (-4.0, 12.0),
            (-16.0, 0.0),
        ],
        char_width=1.15,
        line_height=3.6,
    )
    ax.text(
        glx,
        gly,
        goal_text,
        color="#fef9c3",
        fontsize=8.4,
        weight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#1e293b", alpha=0.90, edgecolor="#facc15"),
        zorder=8,
    )

    # 5. Primary mistake / fault (Red X)
    if primary is not None and primary["marker"] == "error":
        fx, fy = float(primary["x"]), float(primary["y"])
        pitch.scatter(
            [fx],
            [fy],
            s=260,
            c="#ef4444",
            marker="X",
            edgecolors="#ffffff",
            linewidth=1.4,
            ax=ax,
            zorder=6,
            label="Faute / Erreur défensive (X)",
        )
        fault_text = f"X {primary['short_name']}\n({primary['label']}, -{primary['dt']}s)"
        flx, fly = _place_pitch_label(
            fx,
            fy,
            fault_text,
            placed_boxes,
            candidate_offsets=[
                (0.0, -7.8),
                (0.0, 7.8),
                (-10.0, -7.8),
                (10.0, -7.8),
                (-10.0, 7.8),
                (10.0, 7.8),
                (0.0, -14.5),
                (0.0, 14.5),
            ],
            char_width=1.05,
            line_height=3.5,
        )
        ax.text(
            flx,
            fly,
            fault_text,
            color="#fecaca",
            fontsize=7.8,
            weight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#7f1d1d", alpha=0.88, edgecolor="#ef4444"),
            zorder=7,
        )

    # 6. Beaten defenders (Dribbled Past — Amber Triangle)
    beaten_labeled = False
    for bd in autopsy.get("beaten_defenders") or []:
        bx, by = float(bd["x"]), float(bd["y"])
        pitch.scatter(
            [bx],
            [by],
            s=210,
            c="#f59e0b",
            marker="^",
            edgecolors="#ffffff",
            linewidth=1.3,
            ax=ax,
            zorder=6,
            label="Défenseur éliminé 1v1 (▲)" if not beaten_labeled else None,
        )
        beaten_labeled = True
        bd_text = f"! {bd['short_name']} (-{bd['dt']}s)"
        blx, bly = _place_pitch_label(
            bx,
            by,
            bd_text,
            placed_boxes,
            candidate_offsets=[
                (0.0, 6.2),
                (0.0, -6.2),
                (-9.0, 6.2),
                (9.0, 6.2),
                (-9.0, -6.2),
                (9.0, -6.2),
                (0.0, 12.0),
                (0.0, -12.0),
            ],
            char_width=1.05,
            line_height=3.4,
        )
        ax.text(
            blx,
            bly,
            bd_text,
            color="#fef3c7",
            fontsize=7.6,
            weight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#78350f", alpha=0.88, edgecolor="#f59e0b"),
            zorder=7,
        )

    # 7. Pass step labels (placed last so they cleanly dodge goal/fault/beaten boxes & legend)
    for mid_x, mid_y, p_text in pending_pass_labels:
        plx, ply = _place_pitch_label(
            mid_x,
            mid_y,
            p_text,
            placed_boxes,
            candidate_offsets=[
                (0.0, -3.5),
                (0.0, 3.8),
                (0.0, -7.5),
                (0.0, 7.8),
                (-8.0, -3.5),
                (8.0, -3.5),
                (-8.0, 4.0),
                (8.0, 4.0),
                (0.0, -12.0),
                (0.0, 12.0),
            ],
            char_width=0.98,
            line_height=3.1,
        )
        ax.text(
            plx,
            ply,
            p_text,
            color="#bae6fd",
            fontsize=7.3,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#0f172a", alpha=0.72, edgecolor="none"),
            zorder=5,
        )

    ax.legend(
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#f8fafc",
        loc=legend_loc,
        fontsize=7.6,
        framealpha=0.92,
        markerscale=0.45,
        labelspacing=0.85,
        borderpad=0.6,
    )
    ax.set_title(
        f"Autopsie du But #{autopsy['goal_number']} — {autopsy['clock']} {autopsy['scorer']} ({autopsy['scoring_team']})",
        color="#ffffff",
        fontsize=11.5,
        weight="bold",
        pad=10,
    )
    return fig
