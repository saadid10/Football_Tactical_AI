"""Manual rollback through Azure RunShellScript; never rewrites the persistent SQLite volume."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path("/home/azureuser/football-deployment")
CURRENT = "football-tactical-ai"
PREVIOUS = f"{CURRENT}-previous"
FAILED = f"{CURRENT}-failed"
FRONTEND = "football-tactical-ai-ui"
FRONTEND_PREVIOUS = f"{FRONTEND}-previous"
FRONTEND_FAILED = f"{FRONTEND}-failed"


def docker(*args: str) -> str:
    return subprocess.run(("docker", *args), check=True, capture_output=True, text=True, timeout=240).stdout


def inspect(name: str) -> dict:
    return json.loads(docker("inspect", name, "--format", "{{json .}}"))


def backup_sqlite() -> Path:
    mount = json.loads(docker("volume", "inspect", "football-ai-data", "--format", "{{json .}}"))
    source_path = Path(mount["Mountpoint"]) / "football_ai.db"
    if not source_path.is_file():
        raise ValueError("Production SQLite database is missing")
    backup_dir = ROOT / "backups"
    backup_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix" and os.geteuid() == 0:
        os.chown(backup_dir, 0, 0)
    backup_dir.chmod(0o700)
    target = backup_dir / f"before-rollback-{int(time.time())}.db"
    if target.exists():
        raise ValueError("Backup name collision")
    source = sqlite3.connect(f"file:{source_path}?mode=ro", uri=True, timeout=30)
    dest = sqlite3.connect(target)
    try:
        source.backup(dest)
        if dest.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Rollback backup failed SQLite integrity check")
    finally:
        source.close()
        dest.close()
    target.chmod(0o600)
    return target


def healthy() -> None:
    for _ in range(90):
        if inspect(CURRENT)["State"].get("Health", {}).get("Status") == "healthy":
            with urlopen("http://127.0.0.1:8000/health", timeout=8) as response:
                if response.status == 200 and json.load(response).get("status") == "ok":
                    return
        time.sleep(2)
    raise TimeoutError("Restored container is not healthy")


def healthy_frontend() -> None:
    for _ in range(90):
        if inspect(FRONTEND)["State"].get("Health", {}).get("Status") == "healthy":
            with urlopen("http://127.0.0.1:8501/_stcore/health", timeout=8) as response:
                if response.status == 200:
                    return
        time.sleep(2)
    raise TimeoutError("Restored Streamlit container is not healthy")


def rollback(expected_digest: str) -> None:
    import fcntl  # Azure Ubuntu VM only.

    if not re.fullmatch(r"ghcr\.io/saadid10/football_tactical_ai@sha256:[0-9a-f]{64}", expected_digest):
        raise ValueError("Expected deployed digest is invalid")
    with (ROOT / ".deploy.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads((ROOT / "last-deployment.json").read_text(encoding="utf-8"))
        if state.get("image_ref") != expected_digest:
            raise ValueError("Deployment state does not match the expected digest")
        previous_policy = state.get("previous_restart_policy")
        if previous_policy not in {"no", "always", "unless-stopped", "on-failure"}:
            raise ValueError("Previous restart policy is invalid")
        current = inspect(CURRENT)
        previous = inspect(PREVIOUS)
        if current["Config"]["Image"] != expected_digest:
            raise ValueError("Current container image reference differs from expected digest")
        if previous["State"]["Status"] not in {"exited", "created"}:
            raise ValueError("Rollback candidate is not stopped")
        if not any(m.get("Name") == "football-ai-data" for m in previous.get("Mounts", [])):
            raise ValueError("Rollback candidate has no persistent volume")
        frontend_digest = state.get("frontend_ref")
        frontend_policy = state.get("frontend_previous_restart_policy")
        if frontend_digest is not None:
            if not re.fullmatch(r"ghcr\.io/saadid10/football_tactical_ai@sha256:[0-9a-f]{64}", frontend_digest):
                raise ValueError("Recorded Streamlit digest is invalid")
            if frontend_digest == expected_digest:
                raise ValueError("Recorded Streamlit digest matches the API digest")
            if frontend_policy is not None and frontend_policy not in {"no", "always", "unless-stopped", "on-failure"}:
                raise ValueError("Recorded Streamlit restart policy is invalid")
            frontend_current = inspect(FRONTEND)
            if frontend_current["Config"]["Image"] != frontend_digest:
                raise ValueError("Current Streamlit container differs from recorded digest")
            if frontend_policy is not None and inspect(FRONTEND_PREVIOUS)["State"]["Status"] not in {
                "exited",
                "created",
            }:
                raise ValueError("Previous Streamlit container is not stopped")
        try:
            inspect(FAILED)
        except subprocess.CalledProcessError:
            pass
        else:
            raise ValueError("A previous failed container is still present; inspect it before rollback")
        if frontend_digest is not None and frontend_policy is not None:
            try:
                inspect(FRONTEND_FAILED)
            except subprocess.CalledProcessError:
                pass
            else:
                raise ValueError("A previous failed Streamlit container is still present")
        backup = backup_sqlite()
        failed_renamed = False
        previous_renamed = False
        frontend_failed_renamed = False
        frontend_previous_renamed = False
        try:
            docker("stop", CURRENT)
            docker("update", "--restart=no", CURRENT)
            docker("rename", CURRENT, FAILED)
            failed_renamed = True
            docker("rename", PREVIOUS, CURRENT)
            previous_renamed = True
            docker("update", f"--restart={previous_policy}", CURRENT)
            docker("start", CURRENT)
            healthy()
            if frontend_digest is not None:
                if frontend_policy is None:
                    # The earlier deployment had no UI. Remove the new UI from service,
                    # while keeping its stopped container for inspection.
                    docker("stop", FRONTEND)
                    docker("update", "--restart=no", FRONTEND)
                    docker("rename", FRONTEND, FRONTEND_FAILED)
                    frontend_failed_renamed = True
                else:
                    docker("stop", FRONTEND)
                    docker("update", "--restart=no", FRONTEND)
                    docker("rename", FRONTEND, FRONTEND_FAILED)
                    frontend_failed_renamed = True
                    docker("rename", FRONTEND_PREVIOUS, FRONTEND)
                    frontend_previous_renamed = True
                    docker("update", f"--restart={frontend_policy}", FRONTEND)
                    docker("start", FRONTEND)
                    healthy_frontend()
        except Exception:
            if frontend_previous_renamed:
                docker("stop", FRONTEND)
                docker("rename", FRONTEND, FRONTEND_PREVIOUS)
            if frontend_failed_renamed:
                docker("rename", FRONTEND_FAILED, FRONTEND)
                docker("update", "--restart=unless-stopped", FRONTEND)
                docker("start", FRONTEND)
            if previous_renamed:
                docker("stop", CURRENT)
                docker("rename", CURRENT, PREVIOUS)
            if failed_renamed:
                docker("rename", FAILED, CURRENT)
            docker("update", "--restart=unless-stopped", CURRENT)
            docker("start", CURRENT)
            raise
        print(f"FOOTBALL_MANUAL_ROLLBACK_OK backup={backup}", flush=True)


if __name__ == "__main__":
    try:
        rollback(sys.argv[1])
    except Exception as error:
        print(f"FOOTBALL_MANUAL_ROLLBACK_FAILED {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1) from None
