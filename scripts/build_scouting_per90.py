"""Generate Per-90 Minutes Wyscout Scouting & 7 Named Tactical Roles artifacts.

Leaves reports/scouting_profiles.csv and reports/scouting_model.json untouched
so all existing SHA-256 checks remain valid, and exports:
  - reports/scouting_per90_roles.csv
  - reports/scouting_per90_roles.json
"""

from __future__ import annotations

from datetime import datetime, timezone
import json

import pandas as pd

from src.data_loader import ROOT
from src.scouting_per90 import build_per90_tactical_profiles, extract_official_minutes
from src.season_corpus import sha256, write_json


def main() -> None:
    base_csv = ROOT / "reports/scouting_profiles.csv"
    wyscout_dir = ROOT / "wyscout_data"
    base_df = pd.read_csv(base_csv)
    mins_df = extract_official_minutes(wyscout_dir)
    enriched_df, meta = build_per90_tactical_profiles(base_df, mins_df, min_minutes=450.0)

    out_csv = ROOT / "reports/scouting_per90_roles.csv"
    out_json = ROOT / "reports/scouting_per90_roles.json"
    enriched_df.to_csv(out_csv, index=False)

    meta.update(
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "base_scouting_profiles_sha256": sha256(base_csv),
            "output_csv_sha256": sha256(out_csv),
        }
    )
    write_json(out_json, meta)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
