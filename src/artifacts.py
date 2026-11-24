"""Only expose model reports that match the complete current event corpus."""
import hashlib
import json
from pathlib import Path


def load_verified_report(report_path, events_directory, match_ids, model_path=None):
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
        for mid, digest in hashes.items():
            if hashlib.sha256((Path(events_directory) / f"{mid}.json").read_bytes()).hexdigest() != digest:
                return None
        if model_path is not None:
            digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
            if digest != report["deployment_model"]["sha256"]:
                return None
        return report
    except (OSError, ValueError, KeyError, TypeError):
        return None
