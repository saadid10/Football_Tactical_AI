"""Exercise both PDF export contracts with small synthetic inputs."""

import pandas as pd

from src.pdf_export import build_match_pdf_bytes, build_player_pdf_bytes


def test_match_pdf_contains_one_page_with_shots_and_xt():
    fixture = {"home_team": "Home", "away_team": "Away", "home_score": 1, "away_score": 0}
    shots = pd.DataFrame(
        [
            {
                "team.name": "Home",
                "player.name": "Alice",
                "x": 108,
                "y": 40,
                "custom_xg": 0.4,
                "is_goal": 1,
                "minute": 18,
                "distance_to_goal": 12,
            },
            {
                "team.name": "Away",
                "player.name": "Bob",
                "x": 99,
                "y": 35,
                "custom_xg": 0.1,
                "is_goal": 0,
                "minute": 30,
                "distance_to_goal": 21,
            },
        ]
    )
    xt = pd.DataFrame([{"player.name": "Alice", "team.name": "Home", "actions_reussies": 3, "xT_net": 0.13}])
    pdf = build_match_pdf_bytes("Synthetic fixture", fixture, shots, xt, uses_360=True)
    assert pdf.startswith(b"%PDF-") and pdf.count(b"/Type /Page") >= 1
    assert len(pdf) > 10_000


def test_player_pdf_contains_one_page_with_similarity_and_shap():
    target = pd.Series(
        {
            "short_name": "Alice",
            "competition": "Synthetic League",
            "observed_teams": "Home",
            "cluster": 1,
            "observed_matches": 4,
            "events": 100,
            "shots": 0.4,
            "passes": 0.7,
            "profile_id": 7,
        }
    )
    similar = pd.DataFrame(
        [
            {
                "short_name": "Bob",
                "competition": "Synthetic League",
                "observed_teams": "Away",
                "cluster": 1,
                "cosine_similarity": 0.9,
            }
        ]
    )
    metadata = {"features": ["shots", "passes"], "mean": [0.2, 0.5], "scale": [0.1, 0.2], "selected_k": 3}
    drivers = pd.DataFrame(
        [
            {
                "Variable": "shots",
                "Valeur observée": 0.4,
                "Écart standardisé (z)": 2.0,
                "Contribution SHAP (affinité cluster)": 0.03,
            }
        ]
    )
    bio = pd.Series({"role": "Forward", "foot": "Right", "passport_country": "Synthetic"})
    pdf = build_player_pdf_bytes(target, similar, metadata, {}, drivers, bio, same_cluster_only=True)
    assert pdf.startswith(b"%PDF-") and pdf.count(b"/Type /Page") >= 1
    assert len(pdf) > 10_000
