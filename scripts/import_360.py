"""Import all 300 available male 360 fixtures in the pinned official release."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json

from src.data_loader import ROOT
from src.context360 import CORPUS_360, REPORTS_360, make_360_split, validate_frames
from src.season_corpus import sha256, validate_events, write_json
from scripts.import_statsbomb_season import fetch


def main():
    source = json.loads((ROOT / "reports/epl_2015_16/source.json").read_text(encoding="utf-8"))
    pin = source["commit"]
    base = f"https://raw.githubusercontent.com/hudl/open-data/{pin}"
    REPORTS_360.mkdir(parents=True, exist_ok=True)
    CORPUS_360.mkdir(parents=True, exist_ok=True)
    protected_paths = [
        "models/epl_2015_16_xg_sigmoid.joblib",
        "reports/epl_2015_16/xg_evaluation.json",
        "reports/epl_2015_16/test_predictions.csv",
        "reports/epl_2015_16/xt_model.json",
    ]
    protected = {path: sha256(ROOT / path) for path in protected_paths}
    protection_path = REPORTS_360 / "protected_epl_artifacts.json"
    if not protection_path.exists():
        write_json(protection_path, protected)
    elif json.loads(protection_path.read_text(encoding="utf-8")) != protected:
        raise ValueError("Protected Premier League artifacts changed.")
    competitions = json.loads(fetch(base + "/data/competitions.json"))
    matches, coverage, catalogue_hashes = [], [], {}
    for competition in competitions:
        if competition.get("competition_gender") != "male" or not competition.get("match_available_360"):
            continue
        relative = f"matches/{competition['competition_id']}/{competition['season_id']}.json"
        target = CORPUS_360 / relative
        if not target.exists():
            raw = fetch(base + "/data/" + relative)
            json.loads(raw)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        catalogue = json.loads(target.read_text(encoding="utf-8"))
        available = [m for m in catalogue if m.get("match_status_360") == "available"]
        matches.extend(available)
        catalogue_hashes[relative] = sha256(target)
        coverage.append(
            {
                "competition": competition["competition_name"],
                "season": competition["season_name"],
                "competition_id": competition["competition_id"],
                "season_id": competition["season_id"],
                "catalogue_matches": len(catalogue),
                "declared_360_matches": len(available),
            }
        )
    if len(matches) != 300 or len({m["match_id"] for m in matches}) != 300:
        raise ValueError(f"Pinned release differs from the predeclared 300-match cohort: {len(matches)}.")
    split = make_360_split(matches)
    split["source_commit"] = pin
    split_path = REPORTS_360 / "split.json"
    if split_path.exists() and json.loads(split_path.read_text(encoding="utf-8")) != split:
        raise ValueError("Reserved 360 split changed; refusing overwrite.")
    write_json(split_path, split)
    print(
        "Partitions fixed before event import:",
        {name: len(split[name + "_match_ids"]) for name in ["train", "calibration", "test"]},
        flush=True,
    )
    for name in ["README.md", "LICENSE.pdf"]:
        path = CORPUS_360 / name
        if not path.exists():
            path.write_bytes(fetch(base + "/" + name))
    manifest_path = REPORTS_360 / "corpus_manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    old_files = previous.get("files", {})
    manifest = {
        "status": "downloading",
        "source_commit": pin,
        "repository": source["repository"],
        "cohort_rule": "All male competition-season fixtures marked match_status_360=available in the pinned release; no outcome-based selection.",
        "coverage": coverage,
        "catalogues_sha256": catalogue_hashes,
        "split_sha256": sha256(split_path),
        "files": {},
        "errors": {},
    }
    for folder in ["events", "three-sixty"]:
        (CORPUS_360 / folder).mkdir(exist_ok=True)

    def one(match):
        mid = str(match["match_id"])
        payloads = {}
        for folder in ["events", "three-sixty"]:
            path = CORPUS_360 / folder / f"{mid}.json"
            raw = path.read_bytes() if path.exists() else fetch(base + f"/data/{folder}/{mid}.json")
            digest = hashlib.sha256(raw).hexdigest()
            if mid in old_files and old_files[mid][folder + "_sha256"] != digest:
                raise ValueError(f"Changed pinned source file: {folder}/{mid}.json")
            payloads[folder] = (raw, digest, json.loads(raw))
        events = payloads["events"][2]
        summary = validate_events(events, match)
        summary.update(validate_frames(payloads["three-sixty"][2], {event["id"] for event in events}))
        for folder, (raw, digest, _) in payloads.items():
            path = CORPUS_360 / folder / f"{mid}.json"
            if not path.exists():
                temporary = path.with_suffix(".json.part")
                temporary.write_bytes(raw)
                temporary.replace(path)
            summary[folder + "_sha256"] = digest
            summary[folder + "_bytes"] = len(raw)
        return mid, summary

    write_json(manifest_path, manifest)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(one, match): match["match_id"] for match in matches}
        for count, future in enumerate(as_completed(futures), 1):
            try:
                mid, summary = future.result()
                manifest["files"][mid] = summary
            except Exception as error:
                manifest["errors"][str(futures[future])] = str(error)
            if count % 10 == 0 or count == len(matches):
                write_json(manifest_path, manifest)
                print(
                    f"Events + 360 verified: {len(manifest['files'])}/300; errors={len(manifest['errors'])}", flush=True
                )
    manifest["status"] = "complete" if len(manifest["files"]) == 300 and not manifest["errors"] else "incomplete"
    keys = ["events", "shots", "shot_goals", "frames", "orphan_event_uuids", "events_bytes", "three-sixty_bytes"]
    manifest["totals"] = {key: sum(item[key] for item in manifest["files"].values()) for key in keys}
    manifest["verified_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(manifest_path, manifest)
    print(
        json.dumps(
            {"status": manifest["status"], "totals": manifest["totals"], "errors": manifest["errors"]}, indent=2
        ),
        flush=True,
    )
    if manifest["status"] != "complete":
        raise RuntimeError("360 import incomplete; rerun to resume. Existing model results were not replaced.")


if __name__ == "__main__":
    main()
