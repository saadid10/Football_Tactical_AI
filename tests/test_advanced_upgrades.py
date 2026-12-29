"""Unit & integration tests for the 5 advanced scientific and engineering upgrades."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from api.main import app as fastapi_app
from src.entity_bridge import (
    SKILLCORNER_DATA_ROOT,
    load_skillcorner_120x80_frame,
    resolve_statsbomb_players_to_wyscout,
)
from src.features_360 import FEATURE_COLUMNS_360
from src.models_gbdt import explain_nonlinear_xg_shapley
from src.scouting_per90 import plot_player_comparison_radar, similar_players_per90
from src.skillcorner_loader import load_skillcorner_catalog
from src.spatial import compute_contextual_epv, dynamic_pitch_control
from src.tactical_simulation import simulate_shot_xg
from src.tracking_loader import available_metrica_games, load_metrica_frame_with_velocities
from src.video_pipeline import list_saved_clips
from src.video_tracking import (
    compute_video_frame_velocities_and_pitch_control,
    evaluate_cv_tracking_telemetry,
    load_video_tracking_json,
)

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------
# 1. Non-Linear Monotonic HistGBDT & Exact 2^M Coalition Shapley
# ------------------------------------------------------------------------------
def test_monotonic_gbdt_domain_invariants_and_exact_shapley():
    wc_gbdt_path = ROOT / "models/wc_2022_xg_360_gbdt.joblib"
    epl_gbdt_path = ROOT / "models/epl_2015_16_xg_gbdt.joblib"
    assert wc_gbdt_path.is_file() and epl_gbdt_path.is_file()

    # 1a. Monotonicity on goalkeeper & defenders in shooting cone
    with_gk = simulate_shot_xg(
        x=108.0,
        y=40.0,
        is_header=False,
        is_penalty=False,
        model_key="wc_2022_360_gbdt",
        defenders_in_cone=0,
        nearest_defender_dist=4.0,
        opponents_within_3m=0,
        gk_in_cone=True,
        gk_dist_to_goal=2.2,
    )
    open_goal = simulate_shot_xg(
        x=108.0,
        y=40.0,
        is_header=False,
        is_penalty=False,
        model_key="wc_2022_360_gbdt",
        defenders_in_cone=0,
        nearest_defender_dist=4.0,
        opponents_within_3m=0,
        gk_in_cone=False,
        gk_dist_to_goal=2.2,
    )
    crowded_cone = simulate_shot_xg(
        x=108.0,
        y=40.0,
        is_header=False,
        is_penalty=False,
        model_key="wc_2022_360_gbdt",
        defenders_in_cone=3,
        nearest_defender_dist=1.2,
        opponents_within_3m=2,
        gk_in_cone=True,
        gk_dist_to_goal=2.2,
    )
    assert open_goal["xg_probability"] >= with_gk["xg_probability"] - 1e-12
    assert with_gk["xg_probability"] >= crowded_cone["xg_probability"] - 1e-12

    # 1b. Non-linear penalty interaction recovery
    pen_wc = simulate_shot_xg(
        x=108.0,
        y=40.0,
        is_header=False,
        is_penalty=True,
        model_key="wc_2022_360_gbdt",
        defenders_in_cone=0,
        nearest_defender_dist=9.15,
        opponents_within_3m=0,
        gk_in_cone=True,
        gk_dist_to_goal=0.4,
    )
    pen_epl = simulate_shot_xg(
        x=108.0,
        y=40.0,
        is_header=False,
        is_penalty=True,
        model_key="epl_2015_16_gbdt",
    )
    assert pen_wc["xg_probability"] > 0.50
    assert pen_epl["xg_probability"] > 0.80

    # 1c. Exact 2^M Coalition Shapley efficiency on log-odds scale
    model = joblib.load(wc_gbdt_path)
    shots_df = pd.read_csv(ROOT / "reports/wc_2022/shots_features_360.csv")
    train_bg = shots_df.loc[shots_df["partition"].eq("train"), FEATURE_COLUMNS_360]
    test_row = shots_df.loc[shots_df["partition"].eq("test"), FEATURE_COLUMNS_360].iloc[[0]]
    shap_exp = explain_nonlinear_xg_shapley(model, train_bg, test_row, FEATURE_COLUMNS_360)
    assert abs(shap_exp.reconstructed_probability - shap_exp.predicted_probability) < 1e-12


def test_fastapi_supports_gbdt_models():
    client = TestClient(fastapi_app)
    token = client.post("/auth/login", json={"username": "analyst", "password": "analyst123"}).json()["access_token"]
    client.headers.update({"Authorization": f"Bearer {token}"})
    meta_resp = client.get("/models")
    assert meta_resp.status_code == 200
    model_ids = {m["model_id"] for m in meta_resp.json()}
    assert "wc_2022_360_gbdt" in model_ids
    assert "epl_2015_16_gbdt" in model_ids

    pred_resp = client.post(
        "/predict/xg",
        json={
            "x": 106.0,
            "y": 41.0,
            "is_header": False,
            "is_penalty": False,
            "model_key": "wc_2022_360_gbdt",
            "defenders_in_cone": 1,
            "nearest_defender_dist": 2.5,
            "opponents_within_3m": 1,
            "gk_in_cone": True,
            "gk_dist_to_goal": 2.0,
        },
    )
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert 0.0 < body["xg_probability"] < 1.0
    assert len(body["shap_factors"]) == 9


# ------------------------------------------------------------------------------
# 2. Per-90 Wyscout Scouting, Intra-League Z-Scores, 7 Roles & Polar Radar
# ------------------------------------------------------------------------------
def test_per90_scouting_roles_similarity_and_radar():
    csv_path = ROOT / "reports/scouting_per90_roles.csv"
    json_path = ROOT / "reports/scouting_per90_roles.json"
    assert csv_path.is_file() and json_path.is_file()

    df = pd.read_csv(csv_path)
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(df) >= 1800
    assert (df["official_minutes"] >= 450.0).all()
    assert df["tactical_role"].nunique() == 7
    assert meta["n_tactical_roles"] == 7

    target_row = df.iloc[0]
    target_pid = str(target_row["profile_id"])
    sims = similar_players_per90(df, target_pid, top_n=8, league_adjusted=True, same_tactical_role=True)
    assert 1 <= len(sims) <= 8
    assert not sims["player_id"].eq(int(target_row["player_id"])).any()
    assert sims["tactical_role"].eq(target_row["tactical_role"]).all()

    fig = plot_player_comparison_radar(target_row, candidate_row=sims.iloc[0])
    assert len(fig.axes) == 1
    plt.close(fig)


# ------------------------------------------------------------------------------
# 3. Dynamic Velocity Pitch Control & Contextual Off-Ball EPV
# ------------------------------------------------------------------------------
def test_dynamic_pitch_control_velocity_shift_and_contextual_epv():
    home_xy = np.array([[60.0, 40.0], [35.0, 25.0], [35.0, 55.0]])
    away_xy = np.array([[72.0, 40.0], [90.0, 30.0], [90.0, 50.0]])

    pc_static = dynamic_pitch_control(home_xy, np.zeros_like(home_xy), away_xy, np.zeros_like(away_xy), nx=48, ny=32)
    sprinting_vel = np.array([[9.5, 0.0], [0.0, 0.0], [0.0, 0.0]])
    pc_sprint = dynamic_pitch_control(home_xy, sprinting_vel, away_xy, np.zeros_like(away_xy), nx=48, ny=32)

    assert pc_static["home_prob_grid"].shape == (32, 48)
    assert np.all((pc_static["home_prob_grid"] > 0.0) & (pc_static["home_prob_grid"] < 1.0))
    assert abs(pc_static["home_control_pct"] + pc_static["away_control_pct"] - 100.0) <= 0.11

    # Sprinting rightwards (+x) toward x=66 (col ~26, row ~16) must increase home arrival dominance there
    assert pc_sprint["home_prob_grid"][16, 26] > pc_static["home_prob_grid"][16, 26]

    xt_dummy = np.linspace(0.01, 0.25, 12)[None, :].repeat(8, axis=0)
    epv = compute_contextual_epv(xt_dummy, pc_sprint["home_prob_grid"], attack_right=True)
    assert epv["epv_grid"].shape == (32, 48)
    assert 0.0 <= epv["optimal_pocket_xy"][0] <= 120.0
    assert 0.0 <= epv["optimal_pocket_xy"][1] <= 80.0

    games = available_metrica_games()
    if games:
        h_df, a_df, _ = load_metrica_frame_with_velocities(game_id=games[0], frame_idx=60)
        assert {"vx", "vy", "speed_kmh"}.issubset(h_df.columns)
        assert (h_df["speed_kmh"] <= 39.0).all() and (a_df["speed_kmh"] <= 39.0).all()


# ------------------------------------------------------------------------------
# 4. Quantitative CV Telemetry & 3D Aerial Ball Parallax Guard
# ------------------------------------------------------------------------------
def test_cv_tracking_telemetry_and_3d_aerial_ball_guard():
    synthetic_clip = {
        "metadata": {
            "fps": 25.0,
            "attacking_team": "Att",
            "defending_team": "Def",
            "homography_mode": "29-Keypoint Broadcast Calibration (err=0.42u)",
        },
        "frames": [
            {
                "frame_idx": 0,
                "time_s": 0.0,
                "ball": [80.0, 40.0],
                "players": [
                    {"track_id": 7, "team": "Att", "x": 80.0, "y": 40.0, "is_gk": False},
                    {"track_id": 4, "team": "Def", "x": 92.0, "y": 41.0, "is_gk": False},
                ],
            },
            {
                "frame_idx": 1,
                "time_s": 0.04,
                "ball": [82.5, 40.0],  # ~54.6 m/s apparent planar jump -> aerial parallax alert
                "players": [
                    {"track_id": 7, "team": "Att", "x": 80.25, "y": 40.0, "is_gk": False},
                    {"track_id": 4, "team": "Def", "x": 91.90, "y": 41.0, "is_gk": False},
                ],
            },
        ],
    }
    telem = evaluate_cv_tracking_telemetry(synthetic_clip, camera_elevation_deg=22.0)
    assert 0.25 <= telem["homography_rmse_m"] <= 0.60
    assert telem["kinematic_plausibility_pct"] == 100.0
    assert telem["suspected_aerial_ball_segments"] >= 1
    assert telem["parallax_offset_per_1m_height_m"] > 2.0

    vid_pc = compute_video_frame_velocities_and_pitch_control(synthetic_clip, 1, "Att", "Def", lookback_frames=1)
    assert vid_pc is not None
    assert abs(vid_pc["attacking_control_pct"] + vid_pc["defending_control_pct"] - 100.0) <= 0.11

    clips = list_saved_clips(ROOT)
    if clips:
        real_payload = load_video_tracking_json(clips[0]["json_path"])
        real_telem = evaluate_cv_tracking_telemetry(real_payload)
        assert real_telem["unique_tracks"] >= 2


# ------------------------------------------------------------------------------
# 5. Cross-Source Entity Resolution Bridge & SkillCorner 120x80 Projection
# ------------------------------------------------------------------------------
def test_entity_resolution_bridge_and_skillcorner_120x80():
    bridged = resolve_statsbomb_players_to_wyscout(
        [
            "Hakim Ziyech",
            "Kylian Mbappé Lottin",
            "Riyad Mahrez",
            "Achraf Hakimi Mouh",
            "Kevin De Bruyne",
        ]
    )
    resolved_sb_names = {item["statsbomb_name"] for item in bridged}
    assert "Kylian Mbappé Lottin" in resolved_sb_names
    assert "Riyad Mahrez" in resolved_sb_names
    assert "Kevin De Bruyne" in resolved_sb_names
    for item in bridged:
        assert item["official_minutes"] >= 450.0
        assert item["tactical_role"]

    if (SKILLCORNER_DATA_ROOT / "matches.json").is_file():
        sc_cat = load_skillcorner_catalog(SKILLCORNER_DATA_ROOT)
        if not sc_cat.empty:
            first_mid = int(sc_cat["match_id"].iloc[0])
            sc_frame = load_skillcorner_120x80_frame(first_mid, period_number=1)
            for key in ("home_df", "away_df"):
                df_team = sc_frame[key]
                assert not df_team.empty
                assert df_team["x"].between(0.0, 120.0).all()
                assert df_team["y"].between(0.0, 80.0).all()
                assert (df_team["speed_kmh"] <= 39.0).all()
