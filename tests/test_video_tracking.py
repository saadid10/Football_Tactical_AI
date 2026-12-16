"""Unit tests for the Botola Broadcast Video Tracking -> Voronoi + xG 360 + SHAP + xT pipeline."""
from __future__ import annotations

import json
import matplotlib.pyplot as plt

from src.video_tracking import (
    analyze_video_ball_xt,
    analyze_video_shot_frame,
    build_animated_radar_html,
    compute_frame_voronoi,
    load_video_tracking_json,
    plot_video_tracking_frame,
)


def _sample_wydad_payload() -> dict:
    return {
        "metadata": {
            "match_title": "Wydad AC 1 - 2 AS FAR (05/03/2026) — But Hakim Ziyech",
            "attacking_team": "Wydad AC",
            "defending_team": "AS FAR",
            "fps": 25.0,
            "shot_frame_idx": 1,
        },
        "frames": [
            {
                "frame_idx": 0,
                "time_s": 0.0,
                "ball": [84.0, 62.0],
                "players": [
                    {"track_id": 7, "team": "Wydad AC", "is_gk": False, "x": 84.0, "y": 62.0},
                    {"track_id": 9, "team": "Wydad AC", "is_gk": False, "x": 104.0, "y": 38.0},
                    {"track_id": 4, "team": "AS FAR", "is_gk": False, "x": 92.0, "y": 54.0},
                    {"track_id": 5, "team": "AS FAR", "is_gk": False, "x": 103.0, "y": 42.0},
                    {"track_id": 1, "team": "AS FAR", "is_gk": True, "x": 117.5, "y": 40.5},
                ],
            },
            {
                "frame_idx": 1,
                "time_s": 4.6,
                "ball": [100.5, 48.0],
                "players": [
                    {"track_id": 7, "team": "Wydad AC", "is_gk": False, "x": 100.5, "y": 48.0},
                    {"track_id": 9, "team": "Wydad AC", "is_gk": False, "x": 109.0, "y": 35.0},
                    {"track_id": 11, "team": "Wydad AC", "is_gk": False, "x": 95.0, "y": 24.0},
                    {"track_id": 4, "team": "AS FAR", "is_gk": False, "x": 108.0, "y": 44.5},
                    {"track_id": 5, "team": "AS FAR", "is_gk": False, "x": 107.0, "y": 41.0},
                    {"track_id": 6, "team": "AS FAR", "is_gk": False, "x": 102.0, "y": 50.0},
                    {"track_id": 1, "team": "AS FAR", "is_gk": True, "x": 117.8, "y": 40.8},
                ],
            },
        ],
    }


def test_video_tracking_end_to_end_voronoi_xg360_shap_and_xt() -> None:
    raw_bytes = json.dumps(_sample_wydad_payload()).encode("utf-8")
    data = load_video_tracking_json(raw_bytes)
    shot_frame = data["frames"][1]

    vor = compute_frame_voronoi(shot_frame, "Wydad AC", "AS FAR")
    assert abs((vor["attacking_pct"] + vor["defending_pct"]) - 100.0) <= 0.2
    assert len(vor["cells"]) == 7

    xg_res = analyze_video_shot_frame(shot_frame, "Wydad AC", "AS FAR", model_key="wc_2022_360")
    assert 0.0 < xg_res["xg_probability"] < 1.0
    assert xg_res["uses_360"] is True
    assert len(xg_res["shap_factors"]) == 9
    assert xg_res["extracted_360"]["defenders_in_cone"] >= 1
    assert xg_res["extracted_360"]["gk_dist_to_goal"] is not None

    xt_res = analyze_video_ball_xt(data, shot_frame_idx=1, corpus_key="wc_2022")
    assert xt_res is not None
    assert xt_res["xt_added"] > 0.0

    fig = plot_video_tracking_frame(
        shot_frame, "Wydad AC", "AS FAR", voronoi_info=vor, show_voronoi=True, show_shot_cone=True
    )
    assert fig is not None
    plt.close(fig)

    radar_html = build_animated_radar_html(data)
    assert "<canvas id=\"radarCanvas\"" in radar_html
    assert "btnPlay" in radar_html
    assert "Wydad AC" in radar_html
