"""Only expose model reports that match the complete current event corpus."""

import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath


def resolve_report_path(project_root: str | Path, stored_path: str) -> Path:
    """Resolve a historical Windows or POSIX relative path inside the project.

    Historical JSON reports contain Windows backslashes. Interpret those as
    separators on every OS without rewriting or weakening the stored SHA-256.
    """
    if not isinstance(stored_path, str) or not stored_path:
        raise ValueError("Report path must be a nonempty relative string")
    relative = PurePosixPath(stored_path.replace("\\", "/"))
    if relative.is_absolute() or PureWindowsPath(stored_path).drive or ".." in relative.parts:
        raise ValueError("Report path must stay inside the project")
    root = Path(project_root).resolve()
    target = root.joinpath(*relative.parts).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Report path must stay inside the project")
    return target


def load_verified_report(report_path, events_directory, match_ids, model_path=None, three_sixty_directory=None):
    try:
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        expected = {str(mid) for mid in match_ids}
        reported = report.get("match_ids")
        if reported is None:
            reported = [match["match_id"] for match in report["matches"]]
        if {str(mid) for mid in reported} != expected:
            return None
        hashes = report["event_files_sha256"]
        if set(hashes) != expected:
            return None
        events_root = Path(events_directory).resolve()
        for mid, digest in hashes.items():
            event_file = (events_root / f"{mid}.json").resolve()
            if not event_file.is_relative_to(events_root):
                return None
            if hashlib.sha256(event_file.read_bytes()).hexdigest() != digest:
                return None
        if three_sixty_directory is not None and "three_sixty_files_sha256" in report:
            ts_hashes = report["three_sixty_files_sha256"]
            if set(ts_hashes) != expected:
                return None
            three_sixty_root = Path(three_sixty_directory).resolve()
            for mid, digest in ts_hashes.items():
                if digest is not None:
                    three_sixty_file = (three_sixty_root / f"{mid}.json").resolve()
                    if not three_sixty_file.is_relative_to(three_sixty_root):
                        return None
                    if hashlib.sha256(three_sixty_file.read_bytes()).hexdigest() != digest:
                        return None
        if model_path is not None:
            digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
            if digest != report["deployment_model"]["sha256"]:
                return None
        return report
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_verified_cross_competition_report(report_path, project_root):
    """Load the cross-competition transfer report only if all input hashes and checks match."""
    report_file = Path(report_path)
    if not report_file.is_file():
        return None, "Le rapport de transfert inter-compétitions n'est pas encore disponible."
    try:
        report = json.loads(report_file.read_text(encoding="utf-8"))
        if report.get("status") != "exploratory_cross_competition_transfer":
            return None, "Le statut du rapport de transfert n'est pas reconnu."
        input_hashes = report.get("input_sha256") or {}
        if not input_hashes:
            return None, "Le rapport de transfert ne contient pas les empreintes de ses sources."
        root_resolved = Path(project_root).resolve()
        for relative_path, expected_hash in input_hashes.items():
            source_path = resolve_report_path(root_resolved, relative_path)
            if not source_path.is_file():
                return None, f"Une source du rapport est absente : {relative_path}"
            if _file_sha256(source_path) != expected_hash:
                return None, f"Une source du rapport a changé : {relative_path}"
        transfers = report.get("transfers") or []
        if not transfers:
            return None, "Le rapport de transfert ne contient aucun résultat."
        for transfer in transfers:
            integrity = transfer.get("data_integrity", {})
            parity_checks = (
                transfer.get("source_model_native_inference_parity", {}),
                transfer.get("target_model_native_inference_parity", {}),
            )
            if (
                not integrity
                or not all(integrity.values())
                or not all(check.get("verified") for check in parity_checks)
            ):
                return None, "Les contrôles d'intégrité ou de prédiction native du rapport ont échoué."
        return report, None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, f"Le rapport de transfert n'a pas pu être vérifié : {exc}"
