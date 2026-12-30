"""Synthetic tests for the VM deployment contract; no Azure or Docker access."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import types

import pytest

from deployment.azure.check_run_command import validate_result
from deployment.azure import remote_deploy, remote_rollback
from deployment.azure.remote_deploy import backup_database, check_database, validate_args, validate_container

COMMIT = "a" * 40
IMAGE = "ghcr.io/saadid10/football_tactical_ai@sha256:" + "b" * 64
MODEL = "c" * 64


def test_deployment_arguments_accept_only_pinned_image() -> None:
    validate_args(COMMIT, IMAGE, MODEL)
    for invalid in (IMAGE.replace("@sha256:", ":latest-"), "ghcr.io/other/image@sha256:" + "b" * 64):
        with pytest.raises(ValueError):
            validate_args(COMMIT, invalid, MODEL)
    with pytest.raises(ValueError):
        validate_args("short", IMAGE, MODEL)


def test_existing_container_must_keep_volume_and_loopback_port() -> None:
    info = {
        "State": {"Running": True},
        "Mounts": [{"Type": "volume", "Name": "football-ai-data", "Destination": "/var/lib/football-ai"}],
        "HostConfig": {"PortBindings": {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8000"}]}},
    }
    validate_container(info)
    info["HostConfig"]["PortBindings"]["8000/tcp"][0]["HostIp"] = "0.0.0.0"
    with pytest.raises(ValueError, match="127.0.0.1"):
        validate_container(info)
    info["HostConfig"]["PortBindings"]["8000/tcp"][0]["HostIp"] = "127.0.0.1"
    info["Mounts"] = []
    with pytest.raises(ValueError, match="persistent volume"):
        validate_container(info)


def test_online_sqlite_backup_preserves_wal_commits(tmp_path) -> None:
    database = tmp_path / "football_ai.db"
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT)")
        connection.execute("INSERT INTO users (username) VALUES ('existing-admin')")
    writer = sqlite3.connect(database)
    try:
        writer.execute("INSERT INTO users (username) VALUES ('existing-analyst')")
        writer.commit()
        backup = backup_database(database, tmp_path / "backups")
        assert check_database(backup) == 2
        if os.name != "nt":
            assert backup.stat().st_mode & 0o777 == 0o600
        with sqlite3.connect(backup) as connection:
            assert connection.execute("SELECT username FROM users ORDER BY id").fetchall() == [
                ("existing-admin",),
                ("existing-analyst",),
            ]
    finally:
        writer.close()


def test_run_command_needs_exact_success_marker() -> None:
    marker = f"FOOTBALL_DEPLOY_OK {COMMIT} {IMAGE} {MODEL}"
    payload = {"value": [{"code": "ComponentStatus/StdOut/succeeded", "message": marker}]}
    validate_result(payload, COMMIT, IMAGE, MODEL)
    for invalid in (
        {"value": []},
        {"value": [{"message": marker.replace(MODEL, "d" * 64)}]},
        {"value": [{"message": marker + "\nFOOTBALL_ROLLBACK_OK"}]},
        json.loads('{"value": null}'),
    ):
        with pytest.raises(ValueError):
            validate_result(invalid, COMMIT, IMAGE, MODEL)


@pytest.fixture
def fake_fcntl(monkeypatch):
    monkeypatch.setitem(sys.modules, "fcntl", types.SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *_: None))


@pytest.fixture
def fake_deployment(tmp_path, monkeypatch, fake_fcntl):
    root = tmp_path / "deployment"
    root.mkdir()
    env_file = root / ".env"
    env_file.write_text("FOOTBALL_AI_WORKERS=1\n", encoding="utf-8")
    auth_dir = root / "ghcr-auth"
    auth_dir.mkdir()
    (auth_dir / "config.json").write_text("{}", encoding="utf-8")
    database = tmp_path / "football_ai.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE users (id INTEGER PRIMARY KEY)")
        connection.execute("INSERT INTO users DEFAULT VALUES")
    monkeypatch.setattr(remote_deploy, "DEPLOY_DIR", root)
    monkeypatch.setattr(remote_deploy, "ENV_FILE", env_file)

    def fake_credentials(path):
        if not (path / "config.json").is_file():
            raise ValueError("Private GHCR pull credentials are not provisioned on the VM")

    monkeypatch.setattr(remote_deploy, "validate_credential_dir", fake_credentials)
    monkeypatch.setattr(remote_deploy, "database_path", lambda: database)
    monkeypatch.setattr(remote_deploy, "current_main", lambda: COMMIT)
    monkeypatch.setattr(remote_deploy.shutil, "disk_usage", lambda _: types.SimpleNamespace(free=2 * 1024**3))
    old = {
        "State": {"Running": True},
        "Mounts": [{"Type": "volume", "Name": "football-ai-data", "Destination": "/var/lib/football-ai"}],
        "HostConfig": {
            "PortBindings": {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8000"}]},
            "RestartPolicy": {"Name": "unless-stopped"},
        },
    }
    image_info = {"RepoDigests": [IMAGE], "Config": {"Env": [f"FOOTBALL_AI_CHAMPION_SHA256={MODEL}"]}}
    monkeypatch.setattr(remote_deploy, "docker_json", lambda kind, *_: old if kind == "container" else image_info)
    monkeypatch.setattr(remote_deploy, "wait_healthy", lambda: None)
    calls = []

    def fake_run(*args, **_kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout="")

    monkeypatch.setattr(remote_deploy, "run", fake_run)
    return root, calls


def test_deployment_switches_only_after_backup_and_checks_model(fake_deployment) -> None:
    root, calls = fake_deployment
    remote_deploy.deploy(COMMIT, IMAGE, MODEL)
    state = json.loads((root / "last-deployment.json").read_text(encoding="utf-8"))
    assert state["image_ref"] == IMAGE
    assert state["commit"] == COMMIT
    assert check_database(root / "backups" / next((root / "backups").iterdir()).name) == 1
    assert ("docker", "rename", "football-tactical-ai", "football-tactical-ai-previous") in calls
    assert any(args[:3] == ("docker", "exec", "football-tactical-ai") for args in calls)
    assert any(args[:3] == ("docker", "run", "-d") and IMAGE in args for args in calls)


def test_deployment_rolls_back_on_failed_health(fake_deployment, monkeypatch, capsys) -> None:
    _root, calls = fake_deployment
    attempts = iter((ValueError("unhealthy"), None))

    def health():
        failure = next(attempts)
        if failure:
            raise failure

    monkeypatch.setattr(remote_deploy, "wait_healthy", health)
    with pytest.raises(ValueError, match="unhealthy"):
        remote_deploy.deploy(COMMIT, IMAGE, MODEL)
    assert "FOOTBALL_ROLLBACK_OK" in capsys.readouterr().out
    assert ("docker", "rename", "football-tactical-ai-previous", "football-tactical-ai") in calls


def test_stale_commit_aborts_before_docker(fake_deployment, monkeypatch) -> None:
    _root, calls = fake_deployment
    monkeypatch.setattr(remote_deploy, "current_main", lambda: "d" * 40)
    with pytest.raises(ValueError, match="no longer"):
        remote_deploy.deploy(COMMIT, IMAGE, MODEL)
    assert not calls


def test_manual_rollback_restores_previous_container(tmp_path, monkeypatch, fake_fcntl) -> None:
    monkeypatch.setattr(remote_rollback, "ROOT", tmp_path)
    (tmp_path / "last-deployment.json").write_text(
        json.dumps({"image_ref": IMAGE, "previous_restart_policy": "always"}), encoding="utf-8"
    )

    def fake_inspect(name):
        if name == remote_rollback.FAILED:
            raise subprocess.CalledProcessError(1, "docker inspect")
        if name == remote_rollback.CURRENT:
            return {"Config": {"Image": IMAGE}}
        return {"State": {"Status": "exited"}, "Mounts": [{"Name": "football-ai-data"}]}

    monkeypatch.setattr(remote_rollback, "inspect", fake_inspect)
    monkeypatch.setattr(remote_rollback, "backup_sqlite", lambda: tmp_path / "backup.db")
    monkeypatch.setattr(remote_rollback, "healthy", lambda: None)
    calls = []
    monkeypatch.setattr(remote_rollback, "docker", lambda *args: calls.append(args))
    remote_rollback.rollback(IMAGE)
    assert ("rename", remote_rollback.PREVIOUS, remote_rollback.CURRENT) in calls
    assert ("start", remote_rollback.CURRENT) in calls
    assert ("update", "--restart=always", remote_rollback.CURRENT) in calls
    with pytest.raises(ValueError, match="does not match"):
        remote_rollback.rollback(IMAGE.replace("b" * 64, "c" * 64))


def test_manual_rollback_failed_health_restores_current(tmp_path, monkeypatch, fake_fcntl) -> None:
    monkeypatch.setattr(remote_rollback, "ROOT", tmp_path)
    (tmp_path / "last-deployment.json").write_text(
        json.dumps({"image_ref": IMAGE, "previous_restart_policy": "always"}), encoding="utf-8"
    )

    def fake_inspect(name):
        if name == remote_rollback.FAILED:
            raise subprocess.CalledProcessError(1, "docker inspect")
        if name == remote_rollback.CURRENT:
            return {"Config": {"Image": IMAGE}}
        return {"State": {"Status": "exited"}, "Mounts": [{"Name": "football-ai-data"}]}

    monkeypatch.setattr(remote_rollback, "inspect", fake_inspect)
    monkeypatch.setattr(remote_rollback, "backup_sqlite", lambda: tmp_path / "backup.db")
    monkeypatch.setattr(remote_rollback, "healthy", lambda: (_ for _ in ()).throw(ValueError("unhealthy")))
    calls = []
    monkeypatch.setattr(remote_rollback, "docker", lambda *args: calls.append(args))
    with pytest.raises(ValueError, match="unhealthy"):
        remote_rollback.rollback(IMAGE)
    assert ("rename", remote_rollback.FAILED, remote_rollback.CURRENT) in calls
    assert ("rename", remote_rollback.CURRENT, remote_rollback.PREVIOUS) in calls


def test_remote_sqlite_backup_and_missing_database(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(remote_rollback, "ROOT", tmp_path)
    monkeypatch.setattr(
        remote_rollback,
        "docker",
        lambda *_: json.dumps({"Mountpoint": str(tmp_path)}),
    )
    with pytest.raises(ValueError, match="missing"):
        remote_rollback.backup_sqlite()
    database = tmp_path / "football_ai.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE users (id INTEGER PRIMARY KEY)")
        connection.execute("INSERT INTO users DEFAULT VALUES")
    backup = remote_rollback.backup_sqlite()
    assert check_database(backup) == 1


def test_remote_health_checks_and_http_contract(monkeypatch) -> None:
    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return b'{"status":"ok"}'

    monkeypatch.setattr(remote_rollback, "inspect", lambda _: {"State": {"Health": {"Status": "healthy"}}})
    monkeypatch.setattr(remote_rollback, "urlopen", lambda *_args, **_kwargs: FakeResponse())
    remote_rollback.healthy()
    monkeypatch.setattr(remote_deploy, "urlopen", lambda *_args, **_kwargs: FakeResponse())
    assert remote_deploy.json_http("http://localhost/health") == {"status": "ok"}
    monkeypatch.setattr(
        remote_deploy,
        "json_http",
        lambda url: [{"model_id": "mlflow_champion"}] if url.endswith("/models") else {"status": "ok"},
    )
    remote_deploy.verify_http()
    monkeypatch.setattr(remote_deploy, "json_http", lambda _: {})
    with pytest.raises(ValueError, match="champion"):
        remote_deploy.verify_http()


def test_deployment_helpers_handle_missing_resources_and_exited_container(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(remote_deploy, "docker_json", lambda *_: {"Mountpoint": str(tmp_path)})
    with pytest.raises(ValueError, match="missing"):
        remote_deploy.database_path()
    monkeypatch.setattr(remote_deploy, "docker_json", lambda *_: {"State": {"Running": False}})
    with pytest.raises(ValueError, match="exited"):
        remote_deploy.wait_healthy()
    with pytest.raises(ValueError, match="not running"):
        remote_deploy.validate_container({"State": {"Running": False}})


@pytest.mark.parametrize("invalid", ["no_env", "no_docker", "no_space", "no_auth", "bad_digest", "bad_model"])
def test_deployment_preflight_fails_closed(fake_deployment, monkeypatch, invalid) -> None:
    root, calls = fake_deployment
    if invalid == "no_env":
        (root / ".env").unlink()
    elif invalid == "no_docker":
        monkeypatch.setattr(remote_deploy.shutil, "which", lambda _: None)
    elif invalid == "no_space":
        monkeypatch.setattr(remote_deploy.shutil, "disk_usage", lambda _: types.SimpleNamespace(free=1))
    elif invalid == "no_auth":
        (root / "ghcr-auth" / "config.json").unlink()
    elif invalid == "bad_digest":
        monkeypatch.setattr(
            remote_deploy,
            "docker_json",
            lambda kind, *_: (
                {"RepoDigests": []}
                if kind == "image"
                else {
                    "State": {"Running": True},
                    "Mounts": [{"Type": "volume", "Name": "football-ai-data", "Destination": "/var/lib/football-ai"}],
                    "HostConfig": {
                        "PortBindings": {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8000"}]},
                        "RestartPolicy": {"Name": "unless-stopped"},
                    },
                }
            ),
        )
    elif invalid == "bad_model":
        monkeypatch.setattr(
            remote_deploy,
            "docker_json",
            lambda kind, *_: (
                {"RepoDigests": [IMAGE], "Config": {"Env": []}}
                if kind == "image"
                else {
                    "State": {"Running": True},
                    "Mounts": [{"Type": "volume", "Name": "football-ai-data", "Destination": "/var/lib/football-ai"}],
                    "HostConfig": {
                        "PortBindings": {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8000"}]},
                        "RestartPolicy": {"Name": "unless-stopped"},
                    },
                }
            ),
        )
    with pytest.raises(ValueError):
        remote_deploy.deploy(COMMIT, IMAGE, MODEL)
    assert not any(args[:2] == ("docker", "stop") for args in calls)


def test_run_command_cli_checks_actual_result_file(tmp_path, monkeypatch) -> None:
    from deployment.azure import check_run_command

    result = tmp_path / "azure.json"
    result.write_text(
        json.dumps({"value": [{"message": f"FOOTBALL_DEPLOY_OK {COMMIT} {IMAGE} {MODEL}"}]}), encoding="utf-8"
    )
    monkeypatch.setattr(sys, "argv", ["check_run_command.py", str(result), COMMIT, IMAGE, MODEL])
    assert check_run_command.main() == 0
    monkeypatch.setattr(sys, "argv", ["check_run_command.py"])
    with pytest.raises(SystemExit, match="usage"):
        check_run_command.main()


def test_docker_and_github_helper_parse_expected_json(monkeypatch) -> None:
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps({"sha": COMMIT}).encode()

    monkeypatch.setattr(remote_deploy, "urlopen", lambda *_args, **_kwargs: FakeResponse())
    assert remote_deploy.current_main() == COMMIT
    monkeypatch.setattr(
        remote_deploy,
        "run",
        lambda *_args: subprocess.CompletedProcess([], 0, stdout='{"State":{"Running":true}}'),
    )
    assert remote_deploy.docker_json("container", "inspect", "test")["State"]["Running"]


def test_docker_subprocess_wrappers_and_missing_credentials(tmp_path, monkeypatch) -> None:
    calls = []

    def fake_subprocess(args, **kwargs):
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args, 0, stdout='{"State":{"Running":true}}')

    monkeypatch.setattr(remote_deploy.subprocess, "run", fake_subprocess)
    assert remote_deploy.run("docker", "version").returncode == 0
    assert remote_rollback.inspect("example")["State"]["Running"]
    assert calls[0][1]["timeout"] == 240
    with pytest.raises(ValueError, match="not provisioned"):
        remote_deploy.validate_credential_dir(tmp_path / "missing")
