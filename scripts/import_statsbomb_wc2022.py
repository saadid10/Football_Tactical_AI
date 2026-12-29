"""Download the complete official World Cup 2022 release (events + 360) into data/corpora/wc_2022.

    python -m scripts.import_statsbomb_wc2022

Resumable, pinned to upstream commit 4b73468fc5b0f1950f9f66fada70ad3a4f9327cb.
Preserves the 10-match demo and the EPL 2015/16 corpus.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import time
import urllib.error
import urllib.request

from src.data_loader import ROOT
from src.season_corpus import sha256, validate_events, write_json

CORPUS = ROOT / "data/corpora/wc_2022"
REPORTS = ROOT / "reports/wc_2022"
COMMIT = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
BASE = f"https://raw.githubusercontent.com/hudl/open-data/{COMMIT}"


def fetch(url):
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Football-Tactical-AI-student-project"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except urllib.error.HTTPError as err:
            if err.code in (403, 404, 429):
                raise
            if attempt == 2:
                raise
            time.sleep(1 + attempt * 2)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1 + attempt * 2)


def download_match(match):
    mid = str(match["match_id"])
    ev_path = CORPUS / "events" / f"{mid}.json"
    ts_path = CORPUS / "three-sixty" / f"{mid}.json"

    if ev_path.exists():
        ev_raw = ev_path.read_bytes()
    else:
        ev_raw = fetch(f"{BASE}/data/events/{mid}.json")
        tmp = ev_path.with_suffix(".json.part")
        tmp.write_bytes(ev_raw)
        tmp.replace(ev_path)
    events = json.loads(ev_raw)
    summary = validate_events(events, match)
    ev_sha = hashlib.sha256(ev_raw).hexdigest()

    has_360 = False
    frames_360 = 0
    ts_sha = None
    ts_bytes = 0
    if ts_path.exists():
        ts_raw = ts_path.read_bytes()
        has_360 = True
    else:
        try:
            ts_raw = fetch(f"{BASE}/data/three-sixty/{mid}.json")
            tmp = ts_path.with_suffix(".json.part")
            tmp.write_bytes(ts_raw)
            tmp.replace(ts_path)
            has_360 = True
        except urllib.error.HTTPError as err:
            if err.code != 404:
                raise
            ts_raw = None

    if has_360 and ts_raw is not None:
        ts_data = json.loads(ts_raw)
        frames_360 = len(ts_data)
        ts_sha = hashlib.sha256(ts_raw).hexdigest()
        ts_bytes = len(ts_raw)

    return mid, {
        **summary,
        "events_sha256": ev_sha,
        "events_bytes": len(ev_raw),
        "has_360": has_360,
        "frames_360": frames_360,
        "three_sixty_sha256": ts_sha,
        "three_sixty_bytes": ts_bytes,
        "match_date": match["match_date"],
        "label": f"{match['match_date']} | {match['home_team']['home_team_name']} {match['home_score']} - {match['away_score']} {match['away_team']['away_team_name']}",
    }


def main(workers=6):
    REPORTS.mkdir(parents=True, exist_ok=True)
    (CORPUS / "events").mkdir(parents=True, exist_ok=True)
    (CORPUS / "three-sixty").mkdir(parents=True, exist_ok=True)

    cat_path = CORPUS / "matches/43/106.json"
    if not cat_path.exists():
        raw_cat = fetch(f"{BASE}/data/matches/43/106.json")
        cat_path.parent.mkdir(parents=True, exist_ok=True)
        cat_path.write_bytes(raw_cat)
    matches = json.loads(cat_path.read_text(encoding="utf-8"))

    source = {
        "provider": "StatsBomb / Hudl Open Data",
        "repository": "https://github.com/hudl/open-data",
        "commit": COMMIT,
        "competition_id": 43,
        "season_id": 106,
        "competition": "FIFA World Cup",
        "season": "2022",
        "pinned_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(REPORTS / "source.json", source)

    manifest = {
        "status": "downloading",
        "source": source,
        "catalogue_sha256": sha256(cat_path),
        "match_count": len(matches),
        "files": {},
        "errors": {},
    }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(download_match, m): m["match_id"] for m in matches}
        for i, fut in enumerate(as_completed(pending), 1):
            try:
                mid, summary = fut.result()
                manifest["files"][mid] = summary
            except Exception as exc:
                manifest["errors"][str(pending[fut])] = str(exc)
            if i % 8 == 0 or i == len(matches):
                print(
                    f"Imported WC 2022: {len(manifest['files'])}/{len(matches)}; errors={len(manifest['errors'])}",
                    flush=True,
                )

    manifest["status"] = (
        "complete" if len(manifest["files"]) == len(matches) and not manifest["errors"] else "incomplete"
    )
    manifest["totals"] = {
        "matches": len(manifest["files"]),
        "matches_with_360": sum(1 for v in manifest["files"].values() if v["has_360"]),
        "events": sum(v["events"] for v in manifest["files"].values()),
        "shots": sum(v["shots"] for v in manifest["files"].values()),
        "shot_goals": sum(v["shot_goals"] for v in manifest["files"].values()),
        "frames_360": sum(v["frames_360"] for v in manifest["files"].values()),
    }
    manifest["verified_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(REPORTS / "corpus_manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "totals": manifest["totals"]}, indent=2), flush=True)
    if manifest["status"] != "complete":
        raise RuntimeError("WC 2022 import incomplete.")


if __name__ == "__main__":
    main()
