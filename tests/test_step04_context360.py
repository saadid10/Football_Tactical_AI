"""Synthetic 360-degree geometry and split checks; no external corpus is needed."""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from src import context360


def player(x, y, *, actor=False, teammate=False, keeper=False):
    return {
        "location": [x, y],
        "actor": actor,
        "teammate": teammate,
        "keeper": keeper,
    }


def frame(event_id="shot-1", players=None, visible_area=None):
    return {
        "event_uuid": event_id,
        "freeze_frame": (
            players
            if players is not None
            else [
                player(108, 40, actor=True, teammate=True),
                player(112, 40),
                player(119, 40, keeper=True),
            ]
        ),
        "visible_area": visible_area or [90, 20, 120, 20, 120, 60, 90, 60],
    }


@pytest.mark.parametrize(
    "polygon",
    [None, [1, 2, 3], [0, 0, 1, 1, 0, 0], [0, 0, float("nan"), 1, 2, 2]],
)
def test_invalid_polygon_has_no_area(polygon):
    assert context360.polygon_vertices(polygon) == []
    assert context360.polygon_area([]) == 0


def test_visible_polygon_clips_to_pitch_and_geometric_boundaries():
    points = context360.polygon_vertices([-10, -10, 130, -10, 130, 90, -10, 90, -10, -10])
    clipped = context360.pitch_clipped_polygon(points)
    assert math.isclose(context360.polygon_area(clipped), 120 * 80)
    assert context360.point_in_polygon((0, 40), clipped)
    assert context360.point_in_polygon((60, 40), clipped)
    assert not context360.point_in_polygon((121, 40), clipped)
    assert context360.distance_to_segment((1, 2), (0, 0), (0, 0)) == math.hypot(1, 2)
    assert context360.point_in_shot_triangle((114, 40), (108, 40))
    assert not context360.point_in_shot_triangle((114, 50), (108, 40))
    assert not context360.point_in_shot_triangle((120, 40), (120, 40))


@pytest.mark.parametrize(
    "bad_frame,reason",
    [
        ([], "non-empty"),
        ([{"event_uuid": "s"}, {"event_uuid": "s"}], "UUID"),
        ([{"event_uuid": "s", "freeze_frame": None}], "freeze_frame"),
        ([{"event_uuid": "s", "freeze_frame": [{"actor": 1}]}], "flags"),
        ([{"event_uuid": "s", "freeze_frame": [player(float("nan"), 1)]}], "coordinates"),
    ],
)
def test_invalid_frame_inventory_is_rejected(bad_frame, reason):
    with pytest.raises(ValueError, match=reason):
        context360.validate_frames(bad_frame, {"s"})


def test_frame_inventory_reports_missing_context_and_orphans():
    rows = [frame("s"), frame("orphan", players=[], visible_area=[0, 0, 1, 1, 0, 0])]
    result = context360.validate_frames(rows, {"s"})
    assert result == {
        "frames": 2,
        "orphan_event_uuids": 1,
        "frames_without_visible_polygon": 1,
        "frames_without_single_actor": 1,
    }


def test_index_preserves_uuid_alignment_and_rejects_duplicates(tmp_path):
    assert context360.load_frame_index(1, tmp_path) == {}
    folder = tmp_path / "three-sixty"
    folder.mkdir()
    path = folder / "1.json"
    path.write_text(json.dumps([frame("a"), frame("b")]), encoding="utf-8")
    assert set(context360.load_frame_index(1, tmp_path)) == {"a", "b"}
    path.write_text(json.dumps([frame("a"), frame("a")]), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        context360.load_frame_index(1, tmp_path)


@pytest.mark.parametrize(
    "event,changed,reason",
    [
        ({"id": "shot-1", "x": None, "y": 40}, {}, "missing_event_location"),
        ({"id": "shot-1", "x": 121, "y": 40}, {}, "event_outside_pitch"),
        ({"id": "shot-1", "x": 108, "y": 40}, {"freeze_frame": []}, "actor_not_uniquely_visible"),
        (
            {"id": "shot-1", "x": 108, "y": 40},
            {"freeze_frame": [player(110, 40, actor=True, teammate=True)]},
            "actor_event_misaligned",
        ),
        (
            {"id": "shot-1", "x": 108, "y": 40},
            {"visible_area": [0, 0, 10, 0, 10, 10, 0, 10]},
            "actor_not_in_visible_area",
        ),
        (
            {"id": "shot-1", "x": 108, "y": 40},
            {
                "freeze_frame": [
                    player(108, 40, actor=True, teammate=True),
                    player(115, 40, keeper=True),
                    player(119, 40, keeper=True),
                ]
            },
            "ambiguous_opponent_keeper",
        ),
    ],
)
def test_context_ineligibility_reasons(event, changed, reason):
    candidate = frame()
    candidate.update(changed)
    assert context360.context_for_event(event, candidate)["context_reason"] == reason


def test_context_measurements_and_missing_frame():
    event = {"id": "shot-1", "x": 108, "y": 40}
    result = context360.context_for_event(event, frame())
    assert result["context_eligible"] is True
    assert result["nearest_visible_defender_distance"] == 4
    assert result["visible_defenders_within_5"] == 1
    assert result["visible_defenders_in_shot_triangle"] == 1
    assert result["keeper_visible"] == 1
    assert result["visible_keeper_distance_to_goal"] == 1
    assert result["visible_pitch_fraction"] == 1200 / 9600
    assert result["local_radius_5_fully_visible"] == 1
    assert context360.context_for_event(event, None)["context_reason"] == "no_matching_frame"
    with pytest.raises(ValueError, match="UUID"):
        context360.context_for_event(event, frame("wrong"))
    empty = pd.DataFrame(columns=["id"])
    assert context360.add_context(empty, {}).empty
    enriched = context360.add_context(pd.DataFrame([event]), {"shot-1": frame()})
    assert enriched.loc[0, "context_eligible"]


def test_whole_fixture_chronological_split_and_guardrails():
    development = [
        {
            "match_id": i,
            "match_date": f"2023-{1 + (i // 28):02d}-{1 + (i % 28):02d}",
            "competition": {"competition_id": 1},
            "season": {"season_id": 1},
        }
        for i in range(100)
    ]
    reserved = [
        {
            "match_id": 100 + i,
            "match_date": f"2024-06-{1 + (i // 3):02d}",
            "kick_off": f"{i % 3:02d}:00",
            "competition": {"competition_id": 55},
            "season": {"season_id": 282},
        }
        for i in range(51)
    ]
    fixtures = development + reserved
    split = context360.make_360_split(fixtures)
    assert len(split["test_match_ids"]) == 51
    assert len(split["calibration_match_ids"]) == 20
    assert len(split["train_match_ids"]) == 80
    assert not (set(split["train_match_ids"]) & set(split["test_match_ids"]))
    with pytest.raises(ValueError, match="Duplicate"):
        context360.make_360_split(fixtures + [fixtures[0]])
    with pytest.raises(ValueError, match="Expected all 51"):
        context360.make_360_split(fixtures[:-1])
    shifted = [dict(development[0], match_date="2025-01-01")] + development[1:] + reserved
    with pytest.raises(ValueError, match="overlaps"):
        context360.make_360_split(shifted)
