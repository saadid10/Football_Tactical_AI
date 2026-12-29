"""Download the documented prototype inputs and rebuild missing model artifacts.

python -m scripts.setup_project --download-data
python -m scripts.setup_project --check-only

The data directories and model binaries stay out of Git. This bootstraps the
current ten-match prototype, not the proposed extension to a full league season.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/data_sources.json"


def digest(path, normalization=None):
    value = hashlib.sha256()
    if normalization == "utf8-universal-newlines":
        with path.open("r", encoding="utf-8", newline=None) as stream:
            for block in iter(lambda: stream.read(1024 * 1024), ""):
                value.update(block.encode("utf-8"))
        return value.hexdigest()
    if normalization is not None:
        raise ValueError(f"Normalisation inconnue : {normalization}")
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def checked_path(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT) or path == ROOT:
        raise ValueError(f"Chemin hors projet : {relative}")
    return path


def fetch(source):
    target = checked_path(source["path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(source["url"], headers={"User-Agent": "Football-Tactical-AI-setup"})
    print(f"Telechargement : {source['path']}", flush=True)
    temporary = None
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            with tempfile.NamedTemporaryFile(
                dir=target.parent, prefix=target.name + ".", suffix=".part", delete=False
            ) as stream:
                temporary = Path(stream.name)
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    stream.write(block)
        if digest(temporary, source.get("hash_normalization")) != source["sha256"]:
            raise ValueError(
                f"Empreinte differente pour {source['path']}. Le fournisseur a peut-etre modifie le fichier ; verifier la source avant de changer le manifeste."
            )
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def restore_match_catalogues():
    """Extract only the expected flat JSON files; never trust archive paths."""
    archive_path = ROOT / "wyscout_data/matches.zip"
    if not archive_path.is_file():
        return
    with zipfile.ZipFile(archive_path) as archive:
        for entry in archive.infolist():
            name = entry.filename
            if Path(name).name != name or not name.startswith("matches_") or not name.endswith(".json"):
                continue
            target = checked_path("wyscout_data/matches/" + name)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(entry))


def run_module(module):
    print(f"\nExecution : {module}", flush=True)
    subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download-data", action="store_true", help="Telecharger les sources manquantes du prototype.")
    parser.add_argument(
        "--check-only", action="store_true", help="Verifier les fichiers sans telecharger ni entrainer."
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="Recalculer les trois pipelines meme si leurs sorties existent."
    )
    args = parser.parse_args()
    if args.check_only and (args.download_data or args.rebuild):
        parser.error("--check-only ne se combine pas avec --download-data ou --rebuild.")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    missing = []
    for source in manifest["sources"]:
        path = checked_path(source["path"])
        if not path.is_file():
            if args.download_data:
                fetch(source)
            else:
                missing.append(source["path"])
                continue
        if digest(path, source.get("hash_normalization")) != source["sha256"]:
            raise ValueError(f"Source modifiee : {source['path']}. Aucun fichier existant n'a ete remplace.")
    if missing:
        print("Sources absentes :\n" + "\n".join("- " + name for name in missing))
        print("Pour les recuperer : python -m scripts.setup_project --download-data")
        return 1
    print(f"OK : {len(manifest['sources'])} sources presentes, empreintes conformes.", flush=True)
    if args.check_only:
        return 0
    restore_match_catalogues()
    stages = [
        (
            "scripts.evaluate_xg",
            [
                "models/xg_baseline.joblib",
                "reports/xg_evaluation.json",
                "reports/metrics_xg.json",
                "reports/xg_oof_predictions.csv",
                "reports/xg_calibration.png",
            ],
        ),
        (
            "scripts.train_xt",
            [
                "reports/xt_model.json",
                "reports/xt_scored_moves.csv",
                "reports/xt_player_totals.csv",
                "reports/xt_heatmap.png",
            ],
        ),
        (
            "scripts.build_scouting",
            [
                "models/scouting_style.joblib",
                "reports/scouting_model.json",
                "reports/player_season_profiles.csv",
                "reports/scouting_profiles.csv",
            ],
        ),
    ]
    for module, artifacts in stages:
        if args.rebuild or any(not (ROOT / name).is_file() for name in artifacts):
            run_module(module)
    print("\nProjet prepare. Lancer : python -m streamlit run app.py")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        raise SystemExit(1)
