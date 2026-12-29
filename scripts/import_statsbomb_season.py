"""Download the complete official PL 2015/16 release into an isolated corpus.

    python -m scripts.import_statsbomb_season

Reads only the official provider repository. Resumable, pinned to an upstream
commit, atomic files, no token or account required. The ten-match demo is untouched.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import time
import urllib.error
import urllib.request

from src.season_corpus import CORPUS, REPORTS, chronological_partitions, sha256, validate_events, write_json


def fetch(url):
    for attempt in range(3):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "Football-Tactical-AI-student-project", "Accept": "application/vnd.github+json"},
            )
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read()
        except Exception as error:
            if isinstance(error, urllib.error.HTTPError) and error.code in [403, 404, 429]:
                raise
            if attempt == 2:
                raise
            time.sleep(1 + attempt * 2)


def main(workers=4):
    REPORTS.mkdir(parents=True, exist_ok=True)
    source_path = REPORTS / "source.json"
    if source_path.exists():
        source = json.loads(source_path.read_text(encoding="utf-8"))
    else:
        # Public git transport also works when the unauthenticated API is rate-limited.
        remote = subprocess.run(
            [
                "git",
                "-c",
                "credential.helper=",
                "ls-remote",
                "https://github.com/hudl/open-data.git",
                "refs/heads/master",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        commit = remote.stdout.split()[0]
        if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
            raise ValueError("Invalid upstream commit.")
        source = {
            "provider": "StatsBomb / Hudl Open Data",
            "repository": "https://github.com/hudl/open-data",
            "commit": commit,
            "competition_id": 2,
            "season_id": 27,
            "competition": "Premier League",
            "season": "2015/2016",
            "pinned_at_utc": datetime.now(timezone.utc).isoformat(),
            "attribution": "Data provided by StatsBomb. Use subject to the upstream README and licence.",
        }
        write_json(source_path, source)
    base = f"https://raw.githubusercontent.com/hudl/open-data/{source['commit']}"
    catalog_path = CORPUS / "matches/2/27.json"
    if not catalog_path.exists():
        raw = fetch(base + "/data/matches/2/27.json")
        matches = json.loads(raw)
        if len(matches) != 380 or len({m["match_id"] for m in matches}) != 380:
            raise ValueError("Expected 380 distinct official fixtures; nothing imported.")
        if any(m["competition"]["competition_id"] != 2 or m["season"]["season_id"] != 27 for m in matches):
            raise ValueError("Unexpected competition/season.")
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        catalog_path.write_bytes(raw)
    matches = json.loads(catalog_path.read_text(encoding="utf-8"))
    if len(matches) != 380:
        raise ValueError("Expected 380 fixtures.")
    split = chronological_partitions(matches)
    split.update(
        {
            "created_before_event_import": True,
            "source_commit": source["commit"],
            "catalogue_sha256": sha256(catalog_path),
        }
    )
    split_path = REPORTS / "split.json"
    if split_path.exists():
        if json.loads(split_path.read_text(encoding="utf-8")) != split:
            raise ValueError("Existing reserved split disagrees with catalogue; refusing to overwrite.")
    else:
        write_json(split_path, split)
    for name in ["README.md", "LICENSE.pdf"]:
        target = CORPUS / name
        if not target.exists():
            target.write_bytes(fetch(base + "/" + name))
    previous_path = REPORTS / "corpus_manifest.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else {}
    entries = previous.get("files", {})
    manifest = {
        "status": "downloading",
        "source": source,
        "catalogue_sha256": sha256(catalog_path),
        "split_sha256": sha256(split_path),
        "match_count": 380,
        "files": {},
        "errors": {},
    }
    (CORPUS / "events").mkdir(parents=True, exist_ok=True)

    def download_match(match):
        mid = str(match["match_id"])
        target = CORPUS / "events" / f"{mid}.json"
        if target.exists():
            raw = target.read_bytes()
            events = json.loads(raw)
            summary = validate_events(events, match)
            digest = hashlib.sha256(raw).hexdigest()
            if mid in entries and digest != entries[mid]["sha256"]:
                raise ValueError(f"Existing file checksum differs from pinned manifest: {mid}")
        else:
            raw = fetch(base + f"/data/events/{mid}.json")
            events = json.loads(raw)
            summary = validate_events(events, match)
            temporary = target.with_suffix(".json.part")
            temporary.write_bytes(raw)
            temporary.replace(target)
            digest = hashlib.sha256(raw).hexdigest()
        return mid, {**summary, "sha256": digest, "bytes": len(raw), "match_date": match["match_date"]}

    write_json(previous_path, manifest)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(download_match, match): match["match_id"] for match in matches}
        for number, future in enumerate(as_completed(pending), 1):
            try:
                mid, summary = future.result()
                manifest["files"][mid] = summary
            except Exception as error:
                manifest["errors"][str(pending[future])] = str(error)
            if number % 10 == 0 or number == len(matches):
                write_json(previous_path, manifest)
                print(
                    f"Imported and verified {len(manifest['files'])}/380; errors={len(manifest['errors'])}", flush=True
                )
    manifest["status"] = "complete" if len(manifest["files"]) == 380 and not manifest["errors"] else "incomplete"
    manifest["totals"] = {
        key: sum(value[key] for value in manifest["files"].values())
        for key in [
            "events",
            "shots",
            "shot_goals",
            "own_goals_against",
            "shootout_shots",
            "invalid_shot_locations",
            "bytes",
        ]
    }
    manifest["score_mismatches"] = [mid for mid, item in manifest["files"].items() if not item["score_reconciles"]]
    manifest["verified_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(previous_path, manifest)
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "totals": manifest["totals"],
                "score_mismatches": manifest["score_mismatches"],
            },
            indent=2,
        ),
        flush=True,
    )
    if manifest["status"] != "complete":
        raise RuntimeError("Import incomplete; rerun to resume. No model was replaced.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    main(parser.parse_args().workers)
