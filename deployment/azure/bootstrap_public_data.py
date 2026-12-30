"""Fetch the project's pinned, public dashboard inputs into private VM storage.

The default mode only inspects files. Use --fetch explicitly on the Azure VM.
No training or Git operation is performed. Existing files are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.request import Request, urlopen
import zipfile

from deployment.azure.data_inventory import ROOT, source_sha256

DEFAULT_DESTINATION = Path("/home/azureuser/football-deployment/corpora")
GROUPS = ("wc_2022", "epl_2015_16", "prototype", "metrica", "wyscout")
SHA256 = re.compile(r"[0-9a-f]{64}")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _record(group: str, path: str, url: str, digest: str, normalization: str | None = None) -> dict:
    if not SHA256.fullmatch(digest):
        raise ValueError(f"Invalid manifest hash for {path}")
    if not url.startswith("https://"):
        raise ValueError(f"Non-HTTPS data source for {path}")
    return {"group": group, "path": path, "url": url, "sha256": digest, "normalization": normalization}


def expected_files(manifest_root: Path = ROOT) -> list[dict]:
    """Use existing project manifests; preserve their hashes and pinned commits."""
    files: list[dict] = []
    for group, competition, season in (("wc_2022", 43, 106), ("epl_2015_16", 2, 27)):
        manifest = _json(manifest_root / "reports" / group / "corpus_manifest.json")
        commit = manifest["source"]["commit"]
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("Invalid StatsBomb source commit")
        base = f"https://raw.githubusercontent.com/hudl/open-data/{commit}/data"
        prefix = f"data/corpora/{group}"
        catalogue = f"matches/{competition}/{season}.json"
        files.append(_record(group, f"{prefix}/{catalogue}", f"{base}/{catalogue}", manifest["catalogue_sha256"]))
        for match_id, item in manifest["files"].items():
            if not match_id.isdecimal():
                raise ValueError("Invalid match ID in manifest")
            event = f"events/{match_id}.json"
            digest = item["events_sha256"] if group == "wc_2022" else item["sha256"]
            files.append(_record(group, f"{prefix}/{event}", f"{base}/{event}", digest))
            if group == "wc_2022" and item.get("has_360"):
                frame = f"three-sixty/{match_id}.json"
                files.append(_record(group, f"{prefix}/{frame}", f"{base}/{frame}", item["three_sixty_sha256"]))
    for item in _json(manifest_root / "docs" / "data_sources.json")["sources"]:
        group = (
            "metrica"
            if item["path"].startswith("sample-data/")
            else "wyscout" if item["path"].startswith("wyscout_data/") else "prototype"
        )
        files.append(_record(group, item["path"], item["url"], item["sha256"], item.get("hash_normalization")))
    paths = [item["path"] for item in files]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate destination in source manifests")
    return files


def destination_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if path == root.resolve() or not path.is_relative_to(root.resolve()):
        raise ValueError("Data path escapes the private corpus directory")
    return path


def verify(path: Path, item: dict) -> bool:
    return path.is_file() and source_sha256(path, item["normalization"]) == item["sha256"]


def download(item: dict, target: Path) -> None:
    """Stream to a private temporary file; atomically publish only verified bytes."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        request = Request(item["url"], headers={"User-Agent": "Football-Tactical-AI-data-bootstrap"})
        with urlopen(request, timeout=90) as response:
            if response.status != 200:
                raise ValueError(f"Source returned HTTP {response.status}: {item['path']}")
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".football-data-", delete=False) as stream:
                temporary = Path(stream.name)
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    stream.write(chunk)
        if not verify(temporary, item):
            raise ValueError(f"Downloaded hash differs from the historical manifest: {item['path']}")
        if target.exists():
            raise ValueError(f"Destination appeared during download: {item['path']}")
        temporary.chmod(0o644)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def restore_wyscout_catalogues(root: Path) -> int:
    """Extract only known flat match JSON names from the verified public ZIP."""
    archive_path = destination_path(root, "wyscout_data/matches.zip")
    if not archive_path.is_file():
        return 0
    count = 0
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            name = member.filename
            if Path(name).name != name or not re.fullmatch(r"matches_[A-Za-z0-9_]+\.json", name):
                continue
            target = destination_path(root, f"wyscout_data/matches/{name}")
            if target.exists():
                with archive.open(member) as source:
                    expected = hashlib.sha256()
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        expected.update(chunk)
                if hashlib.sha256(target.read_bytes()).digest() != expected.digest():
                    raise ValueError(f"Existing extracted Wyscout catalogue is corrupt: {name}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with (
                archive.open(member) as source,
                tempfile.NamedTemporaryFile(dir=target.parent, prefix=".football-data-", delete=False) as output,
            ):
                temporary = Path(output.name)
                try:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        output.write(chunk)
                    output.close()
                    if target.exists():
                        raise ValueError(f"Destination appeared during extraction: {name}")
                    temporary.chmod(0o644)
                    os.replace(temporary, target)
                    count += 1
                finally:
                    temporary.unlink(missing_ok=True)
    return count


def bootstrap(root: Path, groups: set[str], fetch: bool, manifest_root: Path = ROOT) -> dict[str, int]:
    counts = {"verified": 0, "missing": 0, "downloaded": 0, "extracted": 0}
    for item in expected_files(manifest_root):
        if item["group"] not in groups:
            continue
        target = destination_path(root, item["path"])
        if target.exists():
            if not verify(target, item):
                raise ValueError(f"Existing file has a different SHA-256; not replacing: {item['path']}")
            counts["verified"] += 1
            continue
        if fetch:
            print(f"Fetching {item['path']}", flush=True)
            download(item, target)
            counts["downloaded"] += 1
        else:
            counts["missing"] += 1
    if fetch and "wyscout" in groups:
        counts["extracted"] = restore_wyscout_catalogues(root)
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--fetch", action="store_true", help="Explicitly download missing public inputs")
    args = parser.parse_args()
    result = bootstrap(args.root.resolve(), set(args.groups), args.fetch)
    print(json.dumps(result, sort_keys=True))
    return int(result["missing"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
