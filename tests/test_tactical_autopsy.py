"""Automated tests for Tactical Formations (Starting XI / Tactical Shifts) and Goal Autopsy."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pytest

from src.features_360 import load_three_sixty_map
from src.tactical_autopsy import (
    extract_goal_autopsies,
    extract_tactical_formations,
    load_raw_match_events,
    plot_formation_pitch,
    plot_goal_autopsy_pitch,
    short_player_name,
)

WC2022_ROOT = Path(__file__).resolve().parents[1] / "data" / "corpora" / "wc_2022"
_HAS_WC2022_RAW = (WC2022_ROOT / "events" / "3857276.json").is_file()
_SKIP_NO_WC2022 = pytest.mark.skipif(
    not _HAS_WC2022_RAW,
    reason="Raw WC 2022 StatsBomb JSON absent (run: python -m scripts.setup_project --download-data)",
)


@_SKIP_NO_WC2022
def test_canada_morocco_3857276_formations_and_shifts() -> None:
    raw = load_raw_match_events(3857276, WC2022_ROOT)
    assert len(raw) > 1000

    formations = extract_tactical_formations(raw)
    assert set(formations["teams"]) == {"Canada", "Morocco"}
    assert len(formations["snapshots"]) == 7

    # Starting XI checks
    morocco_snaps = formations["by_team"]["Morocco"]
    canada_snaps = formations["by_team"]["Canada"]
    assert morocco_snaps[0]["formation"] == "4-3-3"
    assert len(morocco_snaps[0]["lineup"]) == 11
    assert canada_snaps[0]["formation"] == "4-4-1-1"

    # Explicit shape changes detected
    assert any(s["change_kind"] == "Changement de système" and s["formation"] == "3-4-3" for s in morocco_snaps)
    assert any(s["change_kind"] == "Changement de système" and s["formation"] == "4-4-2" for s in canada_snaps)

    fig = plot_formation_pitch(morocco_snaps[-1])
    assert fig is not None
    plt.close(fig)


@_SKIP_NO_WC2022
def test_canada_morocco_3857276_goal_autopsies_borjan_error_and_360() -> None:
    raw = load_raw_match_events(3857276, WC2022_ROOT)
    ts_map = load_three_sixty_map(3857276, WC2022_ROOT)
    autopsies = extract_goal_autopsies(raw, three_sixty_map=ts_map)

    assert len(autopsies) == 3

    # Goal 1: Hakim Ziyech (3') — Milan Borjan direct Error + GK far off his line (360)
    g1 = autopsies[0]
    assert g1["scorer"] == "Hakim Ziyech"
    assert g1["scoring_team"] == "Morocco"
    assert g1["primary_fault"] is not None
    assert g1["primary_fault"]["event_type"] == "Error"
    assert g1["primary_fault"]["player"] == "Milan Borjan"
    # Verify 180-degree coordinate flip aligned Borjan's error near Canada's penalty area (x ~ 98)
    assert 90.0 <= g1["primary_fault"]["x"] <= 105.0
    assert g1["context_360"]["available"] is True
    assert g1["context_360"]["gk_dist_to_goal"] >= 20.0

    # Goal 2: Youssef En-Nesyri (22') — Clean build-up (no Error tag) + Hakimi long pass
    g2 = autopsies[1]
    assert g2["scorer"] == "Youssef En-Nesyri"
    assert g2["primary_fault"] is None
    assert any(step["kind"] == "Pass" and step["distance"] >= 50.0 for step in g2["buildup_steps"])
    assert g2["context_360"]["available"] is True
    assert g2["context_360"]["defenders_in_cone"] == 0

    # Goal 3: Canada (39') — Own Goal + Achraf Hakimi Dribbled Past
    g3 = autopsies[2]
    assert g3["is_own_goal"] is True
    assert g3["scoring_team"] == "Canada"
    assert "Aguerd" in g3["scorer"]
    assert any(bd["player"] == "Achraf Hakimi Mouh" for bd in g3["beaten_defenders"])
    assert 95.0 <= g3["beaten_defenders"][0]["x"] <= 112.0

    for g in autopsies:
        fig = plot_goal_autopsy_pitch(g)
        assert fig is not None
        plt.close(fig)


@_SKIP_NO_WC2022
def test_zero_zero_match_handles_no_goals_gracefully() -> None:
    raw = load_raw_match_events(3857277, WC2022_ROOT)  # Morocco 0 - 0 Croatia
    autopsies = extract_goal_autopsies(raw)
    assert autopsies == []


def test_short_player_name_aliases_and_own_goal_formatting() -> None:
    assert short_player_name("Achraf Hakimi Mouh") == "Hakimi"
    assert short_player_name("Kylian Mbappé Lottin") == "Mbappé"
    assert short_player_name("Lionel Andrés Messi Cuccittini") == "Messi"
    assert short_player_name("CSC (Nayef Aguerd)") == "CSC Aguerd"
    assert short_player_name("But contre son camp (CSC)") == "CSC"


@_SKIP_NO_WC2022
def test_penalty_and_free_kick_goals_use_accurate_set_piece_diagnosis() -> None:
    # Argentina 3 - 3 France (3869685) contains penalty goals
    raw_final = load_raw_match_events(3869685, WC2022_ROOT)
    final_goals = extract_goal_autopsies(raw_final)
    pen_goals = [g for g in final_goals if g["headline"] == "Penalty"]
    assert len(pen_goals) >= 2
    assert all("Transition rapide" not in " ".join(g["diagnosis_bullets"]) for g in pen_goals)

    # Wales 0 - 3 England (3857261) contains Rashford's direct free-kick goal
    raw_wal_eng = load_raw_match_events(3857261, WC2022_ROOT)
    fk_goals = [g for g in extract_goal_autopsies(raw_wal_eng) if g["headline"] == "Coup franc direct"]
    assert len(fk_goals) == 1
    assert "Rashford" in fk_goals[0]["scorer"]
    assert "Transition rapide" not in " ".join(fk_goals[0]["diagnosis_bullets"])
