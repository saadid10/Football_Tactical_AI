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
        try:
            inspect(FAILED)
        except subprocess.CalledProcessError:
            pass
        else:
            raise ValueError("A previous failed container is still present; inspect it before rollback")
        backup = backup_sqlite()
        failed_renamed = False
        previous_renamed = False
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
        except Exception:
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
