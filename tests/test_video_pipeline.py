import numpy as np
import pytest

from src.video_pipeline import (
    SOCCANA_29_PITCH_COORDS,
    assign_teams_from_track_colors,
    compute_homography_from_keypoints,
    delete_saved_clip,
    extract_clean_ball_track,
    is_valid_broadcast_homography,
    list_saved_clips,
    save_clip_to_library,
    slugify_clip_name,
    swap_tracking_teams,
)


def test_keypoint_homography_recovers_exact_pitch_coords():
    pytest.importorskip("cv2")
    # Create synthetic pixel coordinates from a known affine transform (u = 50 + 10*x, v = 50 + 10*y)
    kp_xy = np.zeros((29, 2), dtype=float)
    kp_conf = np.zeros(29, dtype=float)
    for idx in (16, 17, 18, 20, 21, 22, 24, 26):
        px, py = SOCCANA_29_PITCH_COORDS[idx]
        kp_xy[idx] = [50.0 + px * 10.0, 50.0 + py * 10.0]
        kp_conf[idx] = 0.95

    H_mat, err, n_used = compute_homography_from_keypoints(kp_xy, kp_conf)
    assert H_mat is not None
    assert err is not None and err < 0.05
    assert n_used == 8
    # Project penalty spot pixel (1130, 450) -> should land exactly on (108, 40)
    vec = H_mat @ np.array([1130.0, 450.0, 1.0])
    assert abs(vec[0] / vec[2] - 108.0) < 0.05
    assert abs(vec[1] / vec[2] - 40.0) < 0.05


def test_slugify_and_team_clustering():
    assert slugify_clip_name("Wydad AC 2 - 1 Raja CA (Derby!)") == "wydad_ac_2_1_raja_ca_derby"

    # Synthetic Lab jersey medians: Red attackers, Blue defenders, GK deep, Cyan referee outlier
    labs = {
        1: np.array([118.0, 186.0, 158.0]),
        2: np.array([112.0, 182.0, 162.0]),
        3: np.array([116.0, 188.0, 160.0]),
        10: np.array([112.0, 122.0, 76.0]),
        11: np.array([118.0, 118.0, 74.0]),
        12: np.array([115.0, 120.0, 78.0]),
        99: np.array([205.0, 118.0, 195.0]),  # Yellow GK
        77: np.array([185.0, 68.0, 108.0]),   # Cyan referee outlier
    }
    xs = {1: 92.0, 2: 96.0, 3: 101.0, 10: 103.0, 11: 105.0, 12: 100.0, 99: 117.5, 77: 85.0}
    ys = {1: 30.0, 2: 45.0, 3: 38.0, 10: 36.0, 11: 42.0, 12: 50.0, 99: 40.0, 77: 35.0}

    team_map, gk_ids, ref_ids = assign_teams_from_track_colors(
        labs, xs, ys, attacking_team="Wydad AC", defending_team="AS FAR", attacking_color_hint="Rouge / Grenat"
    )
    assert gk_ids == {99}
    assert 77 in ref_ids
    assert 77 not in team_map
    assert team_map[99] == "AS FAR"
    assert team_map[1] == "Wydad AC" and team_map[2] == "Wydad AC" and team_map[3] == "Wydad AC"
    assert team_map[10] == "AS FAR" and team_map[11] == "AS FAR" and team_map[12] == "AS FAR"


def test_clip_library_save_list_delete_and_swap(tmp_path):
    payload = {
        "metadata": {
            "match_title": "Test Match — Club A vs Club B",
            "attacking_team": "Club A",
            "defending_team": "Club B",
            "fps": 25.0,
            "shot_frame_idx": 0,
            "default_shooter_track_id": 7,
        },
        "frames": [
            {
                "frame_idx": 0,
                "time_s": 0.0,
                "players": [
                    {"track_id": 7, "team": "Club A", "is_gk": False, "x": 100.0, "y": 40.0},
                    {"track_id": 9, "team": "Club B", "is_gk": False, "x": 105.0, "y": 42.0},
                    {"track_id": 1, "team": "Club B", "is_gk": True, "x": 117.0, "y": 40.0},
                ],
                "ball": None,
            }
        ],
    }
    saved = save_clip_to_library(payload, b"fake-mp4-bytes", "Test Match", root=tmp_path)
    assert saved["json_path"].is_file()
    assert saved["video_path"].is_file()

    clips = list_saved_clips(root=tmp_path)
    assert len(clips) == 1
    assert clips[0]["match_title"] == "Test Match — Club A vs Club B"

    # Outfield players swap teams, GK stays on defending team ("Club B"), shooter updates to #9
    swapped = swap_tracking_teams(payload)
    p_by_id = {p["track_id"]: p for p in swapped["frames"][0]["players"]}
    assert p_by_id[7]["team"] == "Club B"
    assert p_by_id[9]["team"] == "Club A"
    assert p_by_id[1]["team"] == "Club B" and p_by_id[1]["is_gk"] is True
    assert swapped["metadata"]["default_shooter_track_id"] == 9

    assert delete_saved_clip("../escape", root=tmp_path) is False
    assert delete_saved_clip(saved["slug"], root=tmp_path) is True
    assert list_saved_clips(root=tmp_path) == []


def test_viterbi_ball_tracker_rejects_penalty_spot_and_interpolates_gaps():
    # 12 frames @ 30fps: real ball moves smoothly from (88, 60) -> (98, 52) with a 2-frame motion-blur gap,
    # while noisy low-conf penalty spot (108, 40) & far teleport (20, 10) appear simultaneously
    raw = [
        [(0.72, 88.0, 60.0), (0.40, 108.1, 40.2)],
        [(0.68, 89.5, 59.0)],
        [],  # motion-blur gap
        [],  # motion-blur gap
        [(0.74, 94.0, 56.0), (0.55, 20.0, 10.0)],  # (20, 10) exceeds max physical speed
        [(0.70, 95.5, 55.0), (0.45, 108.0, 39.9)],
        [(0.76, 97.0, 53.5)],
        [(0.71, 98.5, 52.0)],
    ]
    track = extract_clean_ball_track(raw, fps=30.0)
    assert len(track) == 8
    assert all(pt is not None for pt in track)
    # Verify interpolated frames 2 and 3 lie cleanly between (89.5, 59.0) and (94.0, 56.0)
    assert 89.5 <= track[2][0] <= 94.0
    assert 56.0 <= track[2][1] <= 59.0
    # Verify penalty spot (108, 40) and teleport (20, 10) were completely ignored
    assert all(pt[0] < 102.0 and pt[0] > 85.0 for pt in track if pt is not None)


def test_viterbi_ball_tracker_penalizes_stationary_center_spot_mark():
    # Static high-confidence false mark at (60.0, 40.0) on every frame vs real moving ball (80 -> 92)
    raw = [
        [(0.95, 60.0, 40.0), (0.65, 80.0 + i * 1.5, 45.0)]
        for i in range(9)
    ]
    track = extract_clean_ball_track(raw, fps=25.0)
    assert all(pt is not None for pt in track)
    assert all(pt[0] >= 79.0 for pt in track if pt is not None)


def test_broadcast_homography_rejects_collinear_and_collapsed_transforms():
    pytest.importorskip("cv2")
    # Collinear halfway-line keypoints (all at x=60) must be rejected so players never collapse to a 1D line
    kp_xy = np.zeros((29, 2), dtype=float)
    kp_conf = np.zeros(29, dtype=float)
    for idx in (11, 12, 13, 14, 15):
        _, py = SOCCANA_29_PITCH_COORDS[idx]
        kp_xy[idx] = [640.0, 50.0 + py * 8.0]
        kp_conf[idx] = 0.95
    H_col, _, _ = compute_homography_from_keypoints(kp_xy, kp_conf, frame_size=(1280, 720))
    assert H_col is None

    # Collapsed/squashed X scale (dx < 14.5 across 60% of 1280px screen) must be rejected
    H_squashed = np.array([[0.005, 0.0, 55.0], [0.0, 0.08, 10.0], [0.0, 0.0, 1.0]], dtype=float)
    assert is_valid_broadcast_homography(H_squashed, 1280, 720) is False

    # Valid broadcast scale (dx=38.4, dy=28.8) must pass
    H_good = np.array([[0.05, 0.0, 30.0], [0.0, 0.08, 10.0], [0.0, 0.0, 1.0]], dtype=float)
    assert is_valid_broadcast_homography(H_good, 1280, 720) is True


def test_gk_id_switch_not_deleted_as_referee():
    labs = {
        1: np.array([220.0, 128.0, 128.0]),
        2: np.array([224.0, 127.0, 129.0]),
        3: np.array([218.0, 129.0, 127.0]),
        10: np.array([40.0, 128.0, 128.0]),
        11: np.array([45.0, 129.0, 127.0]),
        12: np.array([38.0, 127.0, 128.0]),
        50: np.array([205.0, 120.0, 195.0]),  # Yellow GK track 1
        51: np.array([202.0, 122.0, 192.0]),  # Yellow GK track 2 (after ByteTrack ID switch)
    }
    xs = {1: 85.0, 2: 92.0, 3: 98.0, 10: 95.0, 11: 100.0, 12: 90.0, 50: 114.0, 51: 115.5}
    ys = {1: 30.0, 2: 45.0, 3: 38.0, 10: 36.0, 11: 42.0, 12: 50.0, 50: 41.0, 51: 40.0}
    team_map, gk_ids, ref_ids = assign_teams_from_track_colors(
        labs, xs, ys, attacking_team="MAROC", defending_team="CANADA", attacking_color_hint="Blanc / Clair"
    )
    assert 50 in gk_ids and 51 in gk_ids
    assert 50 not in ref_ids and 51 not in ref_ids
    assert team_map[50] == "CANADA" and team_map[51] == "CANADA"
