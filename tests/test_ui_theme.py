from src.ui_theme import get_brand_logo_svg, get_team_badge_svg
from src.video_tracking import build_animated_radar_html


def test_brand_logo_is_inline_svg():
    svg = get_brand_logo_svg(size=48)
    assert svg.startswith("<svg")
    assert "</svg>" in svg
    assert 'width="48"' in svg


def test_team_badges_wc2022_epl_botola_and_fallback():
    for nation in ("Morocco", "Canada", "France", "Argentina", "Croatia", "Spain"):
        svg = get_team_badge_svg(nation, size=40)
        assert "<svg" in svg and "clipPath" in svg

    for club in ("Arsenal", "Leicester City", "Liverpool", "Wydad AC", "WAC", "AS FAR", "FAR"):
        svg = get_team_badge_svg(club, size=40)
        assert "<svg" in svg and "<path" in svg and "<text" in svg
    assert "#DC2626" in get_team_badge_svg("WAC", size=40)
    assert "#111827" in get_team_badge_svg("FAR", size=40)

    custom = get_team_badge_svg("Olympique Khouribga", size=40)
    assert "<svg" in custom and "OK" in custom


def test_animated_radar_respects_custom_names():
    sample = {
        "metadata": {
            "attacking_team": "Team A",
            "defending_team": "Team B",
            "fps": 25.0,
            "shot_frame_idx": 0,
            "default_shooter_track_id": 7,
        },
        "frames": [
            {
                "frame_idx": 0,
                "time_s": 0.0,
                "players": [
                    {"x": 100.0, "y": 40.0, "team": "Team A", "is_gk": False, "track_id": 7},
                    {"x": 115.0, "y": 40.0, "team": "Team B", "is_gk": True, "track_id": 1},
                ],
            }
        ],
    }
    html = build_animated_radar_html(
        sample,
        display_att="Raja CA",
        display_def="RS Berkane",
        shooter_tid=7,
        shooter_name="S. Rahimi",
    )
    assert "Raja CA" in html
    assert "RS Berkane" in html
    assert "S. Rahimi" in html
    for ctrl in ("chkVoronoi", "chkLines", "chkShape", "chkSpeed"):
        assert ctrl in html


def test_animated_radar_blocks_script_breakout_xss():
    sample = {
        "metadata": {
            "attacking_team": "Team A",
            "defending_team": "Team B",
            "fps": 25.0,
            "shot_frame_idx": 0,
            "default_shooter_track_id": 7,
        },
        "frames": [
            {
                "frame_idx": 0,
                "time_s": 0.0,
                "players": [
                    {"x": 100.0, "y": 40.0, "team": "Team A", "is_gk": False, "track_id": 7},
                ],
            }
        ],
    }
    xss = "</script><script>alert('XSS')</script>"
    rendered = build_animated_radar_html(
        sample,
        display_att=xss,
        display_def="<b>Def</b>",
        shooter_tid=7,
        shooter_name=xss,
    )
    assert "</script><script>alert" not in rendered
    assert "\\u003c/script\\u003e" in rendered
