"""Check private dashboard corpora without copying them into Git or Docker images."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def relative_name(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_sha256(path: Path, normalization: str | None) -> str:
    if normalization != "utf8-universal-newlines":
        return sha256(path)
    digest = hashlib.sha256()
    with path.open("r", encoding="utf-8", newline=None) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), ""):
            digest.update(chunk.encode("utf-8"))
    return digest.hexdigest()


def inspect_data(root: Path, reports: Path = ROOT / "reports", deep: bool = False) -> dict[str, object]:
    missing: list[str] = []
    corrupt: list[str] = []
    counts: dict[str, int] = {}
    for key, catalogue in (("wc_2022", "matches/43/106.json"), ("epl_2015_16", "matches/2/27.json")):
        manifest = json.loads((reports / key / "corpus_manifest.json").read_text(encoding="utf-8"))
        corpus = root / "data" / "corpora" / key
        catalog_path = corpus / catalogue
        if not catalog_path.is_file():
            missing.append(relative_name(catalog_path, root))
        elif sha256(catalog_path) != manifest["catalogue_sha256"]:
            corrupt.append(relative_name(catalog_path, root))
        for match_id, record in manifest["files"].items():
            event = corpus / "events" / f"{match_id}.json"
            if not event.is_file():
                missing.append(relative_name(event, root))
            elif deep:
                expected = record.get("events_sha256") if key == "wc_2022" else record.get("sha256")
                if sha256(event) != expected:
                    corrupt.append(relative_name(event, root))
            if key == "wc_2022" and record.get("has_360"):
                frame = corpus / "three-sixty" / f"{match_id}.json"
                if not frame.is_file():
                    missing.append(relative_name(frame, root))
                elif deep and sha256(frame) != record.get("three_sixty_sha256"):
                    corrupt.append(relative_name(frame, root))
        counts[key] = len(manifest["files"])
    for relative in (
        "open-data/data/matches/43/106.json",
        "wyscout_data/players.json",
        "wyscout_data/teams.json",
        "wyscout_data/events.zip",
        "sample-data/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Home_Team.csv",
        "sample-data/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Away_Team.csv",
        "sample-data/data/Sample_Game_2/Sample_Game_2_RawTrackingData_Home_Team.csv",
        "sample-data/data/Sample_Game_2/Sample_Game_2_RawTrackingData_Away_Team.csv",
        "data/corpora/skillcorner_open_data/data/matches.json",
    ):
        if not (root / relative).is_file():
            missing.append(relative)
    starter = json.loads((ROOT / "docs" / "data_sources.json").read_text(encoding="utf-8"))
    for source in starter["sources"]:
        path = root / source["path"]
        if not path.is_file() and source["path"] not in missing:
            missing.append(source["path"])
        elif deep and path.is_file() and source_sha256(path, source.get("hash_normalization")) != source["sha256"]:
            corrupt.append(source["path"])
    skillcorner = root / "data/corpora/skillcorner_open_data/data"
    catalogue = skillcorner / "matches.json"
    if catalogue.is_file():
        try:
            matches = json.loads(catalogue.read_text(encoding="utf-8"))
            if not isinstance(matches, list) or not matches:
                raise ValueError("SkillCorner match catalogue is empty or invalid")
            counts["skillcorner_open_data"] = len(matches)
            for item in matches:
                match_id = int(item["id"])
                if match_id < 0:
                    raise ValueError("Invalid SkillCorner match ID")
                folder = skillcorner / "matches" / str(match_id)
                for suffix in ("match.json", "tracking_extrapolated.jsonl", "dynamic_events.csv", "phases_of_play.csv"):
                    path = folder / f"{match_id}_{suffix}"
                    if not path.is_file():
                        missing.append(relative_name(path, root))
                    elif suffix == "tracking_extrapolated.jsonl":
                        with path.open("rb") as stream:
                            pointer = stream.read(64).startswith(b"version https://git-lfs.github.com/spec/v1")
                        if path.stat().st_size < 1_000_000 or pointer:
                            corrupt.append(relative_name(path, root))
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            corrupt.append(relative_name(catalogue, root))
    return {"missing": sorted(missing), "corrupt": sorted(corrupt), "expected_matches": counts}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--deep", action="store_true", help="Compare hashes from the existing manifests")
    parser.add_argument("--summary", action="store_true", help="Show counts and only the first missing paths")
    args = parser.parse_args()
    result = inspect_data(args.root.resolve(), deep=args.deep)
    if args.summary:
        result = {
            "expected_matches": result["expected_matches"],
            "missing_count": len(result["missing"]),
            "corrupt_count": len(result["corrupt"]),
            "missing_examples": result["missing"][:12],
            "corrupt_examples": result["corrupt"][:12],
        }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    missing = result["missing_count"] if args.summary else len(result["missing"])
    corrupt = result["corrupt_count"] if args.summary else len(result["corrupt"])
    return int(args.strict and bool(missing or corrupt))


if __name__ == "__main__":
    raise SystemExit(main())
