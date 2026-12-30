"""Run on the Azure VM via RunShellScript. Only commit, image digest and model SHA are arguments."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from urllib.request import Request, urlopen

DEPLOY_DIR = Path("/home/azureuser/football-deployment")
ENV_FILE = DEPLOY_DIR / ".env"
VOLUME = "football-ai-data"
CONTAINER = "football-tactical-ai"
PREVIOUS = f"{CONTAINER}-previous"
DB_NAME = "football_ai.db"
PUBLIC_URL = "https://football-tactical-ai-mahdi.austriaeast.cloudapp.azure.com"
REPOSITORY = "saadid10/Football_Tactical_AI"
HEX_SHA = re.compile(r"[0-9a-f]{40}")
MODEL_SHA = re.compile(r"[0-9a-f]{64}")
IMAGE_REF = re.compile(r"ghcr\.io/saadid10/football_tactical_ai@sha256:[0-9a-f]{64}")


def run(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, text=True, capture_output=True, check=check, timeout=240)


def docker_json(*args: str) -> dict:
    return json.loads(run("docker", *args, "--format", "{{json .}}").stdout)


def current_main() -> str:
    request = Request(
        f"https://api.github.com/repos/{REPOSITORY}/commits/main",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "football-ai-deploy"},
    )
    with urlopen(request, timeout=15) as response:
        return json.load(response)["sha"]


def validate_args(commit: str, image_ref: str, model_sha: str) -> None:
    if not HEX_SHA.fullmatch(commit) or not IMAGE_REF.fullmatch(image_ref) or not MODEL_SHA.fullmatch(model_sha):
        raise ValueError("Invalid deployment commit, image digest or champion SHA-256")


def validate_container(info: dict) -> None:
    """Refuse to replace an unexpectedly configured manual deployment."""
    if not info["State"]["Running"]:
        raise ValueError("Existing production container is not running")
    mounts = info.get("Mounts", [])
    if not any(
        mount.get("Type") == "volume"
        and mount.get("Name") == VOLUME
        and mount.get("Destination") == "/var/lib/football-ai"
        for mount in mounts
    ):
        raise ValueError("Existing container does not use the required persistent volume")
    bindings = info.get("HostConfig", {}).get("PortBindings", {}).get("8000/tcp", [])
    if not any(binding.get("HostIp") == "127.0.0.1" and binding.get("HostPort") == "8000" for binding in bindings):
        raise ValueError("Existing API is not bound exclusively to 127.0.0.1:8000")


def database_path() -> Path:
    mountpoint = Path(docker_json("volume", "inspect", VOLUME)["Mountpoint"])
    database = mountpoint / DB_NAME
    if not database.is_file():
        raise ValueError("Existing SQLite database is missing")
    return database


def check_database(database: Path) -> int:
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=15)
    try:
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity check failed")
        return int(connection.execute("SELECT COUNT(*) FROM users").fetchone()[0])
    finally:
        connection.close()


def backup_database(database: Path, backup_dir: Path) -> Path:
    """SQLite backup API captures a consistent snapshot while WAL writers may be active."""
    backup_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix" and os.geteuid() == 0:
        os.chown(backup_dir, 0, 0)
    backup_dir.chmod(0o700)
    backup = backup_dir / f"football-ai-{int(time.time())}.db"
    if backup.exists():
        raise ValueError("Backup name collision")
    source = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=30)
    destination = sqlite3.connect(backup, timeout=30)
    try:
        source.backup(destination, pages=128, sleep=0.1)
        if destination.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite backup integrity check failed")
        destination.commit()
    finally:
        destination.close()
        source.close()
    backup.chmod(0o600)
    return backup


def json_http(url: str) -> object:
    with urlopen(url, timeout=8) as response:
        if response.status != 200:
            raise ValueError("HTTP check returned a non-200 response")
        return json.load(response)


def verify_http() -> None:
    for base in ("http://127.0.0.1:8000", PUBLIC_URL):
        health = json_http(f"{base}/health")
        models = json_http(f"{base}/models")
        if health.get("status") != "ok" or not any(item.get("model_id") == "mlflow_champion" for item in models):
            raise ValueError("Health or champion availability check failed")


def wait_healthy() -> None:
    for _ in range(90):
        info = docker_json("container", "inspect", CONTAINER)
        if info["State"].get("Health", {}).get("Status") == "healthy":
            verify_http()
            return
        if not info["State"].get("Running"):
            raise ValueError("New container exited")
        time.sleep(2)
    raise TimeoutError("Docker healthcheck did not become healthy")


def restore_previous(restart_policy: str) -> None:
    run("docker", "rm", "-f", CONTAINER, check=False)
    run("docker", "rename", PREVIOUS, CONTAINER)
    run("docker", "update", f"--restart={restart_policy}", CONTAINER)
    run("docker", "start", CONTAINER)
    wait_healthy()


def validate_credential_dir(docker_config: Path) -> None:
    credential_file = docker_config / "config.json"
    if not credential_file.is_file():
        raise ValueError("Private GHCR pull credentials are not provisioned on the VM")
    if os.name == "posix" and (
        docker_config.stat().st_uid != 0
        or credential_file.stat().st_uid != 0
        or docker_config.stat().st_mode & 0o077
        or credential_file.stat().st_mode & 0o077
    ):
        raise ValueError("Private GHCR credentials must be owned by root and inaccessible to other users")


def deploy(commit: str, image_ref: str, model_sha: str) -> None:
    import fcntl  # Linux VM only; pure contract and SQLite helpers run on Windows too.

    validate_args(commit, image_ref, model_sha)
    if current_main() != commit:
        raise ValueError("Deployment commit is no longer the head of main")
    if not ENV_FILE.is_file():
        raise ValueError("Existing production .env is missing")
    if not shutil.which("docker"):
        raise ValueError("Docker is unavailable")
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    with (DEPLOY_DIR / ".deploy.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = docker_json("container", "inspect", CONTAINER)
        validate_container(old)
        restart_policy = old["HostConfig"]["RestartPolicy"]["Name"] or "no"
        database = database_path()
        users_before = check_database(database)
        free = min(shutil.disk_usage(DEPLOY_DIR).free, shutil.disk_usage(database.parent).free)
        if free < max(2 * database.stat().st_size + 512 * 1024**2, 1024**3):
            raise ValueError("Insufficient free disk space for image and SQLite backup")
        docker_config = DEPLOY_DIR / "ghcr-auth"
        validate_credential_dir(docker_config)
        os.environ["DOCKER_CONFIG"] = str(docker_config)
        run("docker", "pull", image_ref)
        image_info = docker_json("image", "inspect", image_ref)
        if image_ref not in image_info.get("RepoDigests", []):
            raise ValueError("Pulled image digest does not match the validated digest")
        if f"FOOTBALL_AI_CHAMPION_SHA256={model_sha}" not in image_info["Config"]["Env"]:
            raise ValueError("Image champion SHA-256 differs from the ML gate output")
        free_after_pull = min(shutil.disk_usage(DEPLOY_DIR).free, shutil.disk_usage(database.parent).free)
        if free_after_pull < max(2 * database.stat().st_size + 512 * 1024**2, 1024**3):
            raise ValueError("Insufficient disk space after pulling the image")
        backup = backup_database(database, DEPLOY_DIR / "backups")
        if check_database(backup) != users_before:
            raise ValueError("SQLite backup does not preserve the user count")
        if current_main() != commit:
            raise ValueError("Deployment commit became stale before the switch")
        # The retained container is the rollback candidate; the named volume is never removed.
        run("docker", "rm", "-f", PREVIOUS, check=False)
        renamed = False
        try:
            run("docker", "stop", CONTAINER)
            run("docker", "update", "--restart=no", CONTAINER)
            run("docker", "rename", CONTAINER, PREVIOUS)
            renamed = True
            run(
                "docker",
                "run",
                "-d",
                "--name",
                CONTAINER,
                "--restart",
                "unless-stopped",
                "--env-file",
                str(ENV_FILE),
                "-e",
                "FOOTBALL_AI_ENV=production",
                "-e",
                "FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS=0",
                "-e",
                "FOOTBALL_AI_ALLOW_PUBLIC_REGISTRATION=0",
                "-e",
                "FOOTBALL_AI_SQLITE_WAL=1",
                "-e",
                "FOOTBALL_AI_DB_PATH=/var/lib/football-ai/football_ai.db",
                "-e",
                "FOOTBALL_AI_CHAMPION_PACKAGE=/opt/app/champion",
                "-e",
                f"FOOTBALL_AI_CHAMPION_SHA256={model_sha}",
                "--mount",
                f"type=volume,source={VOLUME},target=/var/lib/football-ai",
                "-p",
                "127.0.0.1:8000:8000",
                image_ref,
            )
            wait_healthy()
            run(
                "docker",
                "exec",
                CONTAINER,
                "python",
                "-m",
                "scripts.ci_verify_package",
                "--package",
                "/opt/app/champion",
                "--expected-sha",
                model_sha,
            )
            if check_database(database) < users_before:
                raise ValueError("Existing user records disappeared after deployment")
            if current_main() != commit:
                raise ValueError("Deployment commit became stale after the switch")
            state = {
                "commit": commit,
                "image_ref": image_ref,
                "model_sha": model_sha,
                "backup": str(backup),
                "previous_restart_policy": restart_policy,
            }
            state_file = DEPLOY_DIR / "last-deployment.json"
            temporary = DEPLOY_DIR / ".last-deployment.json.tmp"
            temporary.write_text(json.dumps(state, sort_keys=True) + "\n", encoding="utf-8")
            temporary.chmod(0o600)
            temporary.replace(state_file)
        except Exception:
            if renamed:
                restore_previous(restart_policy)
            else:
                run("docker", "update", f"--restart={restart_policy}", CONTAINER)
                run("docker", "start", CONTAINER)
                wait_healthy()
            print("FOOTBALL_ROLLBACK_OK", flush=True)
            raise
        print(f"FOOTBALL_DEPLOY_OK {commit} {image_ref} {model_sha}", flush=True)


if __name__ == "__main__":
    try:
        deploy(*sys.argv[1:])
    except Exception as error:
        # Never print Docker inspect, environment content or credential files.
        print(f"FOOTBALL_DEPLOY_FAILED {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1) from None
