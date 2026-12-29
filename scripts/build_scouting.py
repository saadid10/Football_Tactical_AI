"""Build observed 2017/18 player-season profiles from the local Wyscout archive.

python -m scripts.build_scouting
No extraction or downloads: the five domestic leagues are streamed from events.zip.
"""

import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone

import joblib
import pandas as pd

from src.data_loader import ROOT
from src.scouting import iter_json_array, aggregate_events, fit_style_profiles
from src.wyscout_loader import load_wyscout_players, load_wyscout_teams

LEAGUES = ["England", "France", "Germany", "Italy", "Spain"]


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def run_pipeline():
    source = ROOT / "wyscout_data"
    archive_path = source / "events.zip"
    summaries, inventories = [], []
    with zipfile.ZipFile(archive_path) as archive:
        for league in LEAGUES:
            name = f"events_{league}.json"
            with archive.open(name) as binary, io.TextIOWrapper(binary, encoding="utf-8") as stream:
                summary, inventory = aggregate_events(iter_json_array(stream), league)
            inventory.update(competition=league, player_profiles=len(summary))
            summaries.append(summary)
            inventories.append(inventory)
            print(f"{league}: {inventory['events_read']:,} events, {len(summary)} profiles", flush=True)
    profiles = pd.concat(summaries, ignore_index=True)
    players = load_wyscout_players()
    profiles = profiles.merge(
        players[["player_id", "short_name", "role", "passport_country"]],
        on="player_id",
        how="left",
        validate="many_to_one",
    )
    team_names = load_wyscout_teams().set_index("team_id")["team_name"].to_dict()
    profiles["observed_teams"] = profiles.team_ids.map(
        lambda value: "; ".join(team_names.get(int(team), team) for team in value.split(";"))
    )
    profiles["short_name"] = profiles.short_name.fillna(profiles.player_id.map(lambda value: f"Player {value}"))
    profiles["role"] = profiles.role.fillna("Unknown")
    eligible, metadata, model = fit_style_profiles(profiles)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    all_path, eligible_path = reports / "player_season_profiles.csv", reports / "scouting_profiles.csv"
    profiles.to_csv(all_path, index=False)
    eligible.to_csv(eligible_path, index=False)
    model_path = ROOT / "models/scouting_style.joblib"
    joblib.dump(model, model_path)
    metadata.update(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        unique_players=int(profiles.player_id.nunique()),
        total_profiles=len(profiles),
        eligible_unique_players=int(eligible.player_id.nunique()),
        competitions=inventories,
        events_processed=sum(inventory["events_read"] for inventory in inventories),
        source_files_sha256={
            path.relative_to(ROOT).as_posix(): digest(path)
            for path in [archive_path, source / "players.json", source / "teams.json"]
        },
        output_files_sha256={
            path.relative_to(ROOT).as_posix(): digest(path) for path in [all_path, eligible_path, model_path]
        },
        feature_definitions={
            "denominators": "Event shares divide by all recorded player events; spatial shares divide by events with valid starting locations.",
            "pass_accuracy": "Completed / explicitly tagged pass outcomes (1801 accurate; 1802 inaccurate).",
            "forward_pass_share": "Positive change in attacking x among passes with endpoints.",
            "progressive_pass_share": "Change in attacking x >=10 percentage points, not a physical-distance definition.",
            "shots": "Wyscout eventName=Shot; free-kick shots/penalties are not counted as Shot events.",
            "rate_limits": "No reconstructed minutes, no per90, no league-strength adjustment, no validated tactical role labels.",
        },
        references=[
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC6817871/",
            "https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html",
        ],
    )
    (reports / "scouting_model.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: metadata[key]
                for key in [
                    "unique_players",
                    "total_profiles",
                    "eligible_profiles",
                    "eligible_unique_players",
                    "selected_k",
                    "silhouette",
                ]
            },
            indent=2,
        ),
        flush=True,
    )
    return metadata


if __name__ == "__main__":
    run_pipeline()
