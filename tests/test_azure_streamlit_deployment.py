"""Synthetic contract tests for the two-service Azure switch and rollback."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from urllib.error import HTTPError

import pytest

from deployment.azure import remote_deploy, remote_rollback
from deployment.azure.check_run_command import validate_result

COMMIT = "a" * 40
API_IMAGE = "ghcr.io/saadid10/football_tactical_ai@sha256:" + "b" * 64
UI_IMAGE = "ghcr.io/saadid10/football_tactical_ai@sha256:" + "d" * 64
MODEL_SHA = "c" * 64


def test_frontend_digest_is_required_and_success_marker_is_exact() -> None:
    remote_deploy.validate_args(COMMIT, API_IMAGE, MODEL_SHA, UI_IMAGE)
    with pytest.raises(ValueError, match="Streamlit image"):
        remote_deploy.validate_args(COMMIT, API_IMAGE, MODEL_SHA, API_IMAGE)
    with pytest.raises(ValueError, match="Streamlit image"):
        remote_deploy.validate_args(COMMIT, API_IMAGE, MODEL_SHA, UI_IMAGE.replace("@sha256:", ":latest-"))
    marker = f"FOOTBALL_DEPLOY_OK {COMMIT} {API_IMAGE} {MODEL_SHA} {UI_IMAGE}"
    validate_result({"value": [{"message": marker}]}, COMMIT, API_IMAGE, MODEL_SHA, UI_IMAGE)
    with pytest.raises(ValueError, match="marker"):
        validate_result(
            {"value": [{"message": marker.replace(UI_IMAGE, "other")}]}, COMMIT, API_IMAGE, MODEL_SHA, UI_IMAGE
        )


@pytest.fixture
def synthetic_vm(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "fcntl", types.SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *_: None))
    root = tmp_path / "deployment"
    root.mkdir()
    (root / ".env").write_text("FOOTBALL_AI_WORKERS=1\n", encoding="utf-8")
    auth = root / "ghcr-auth"
    auth.mkdir()
    (auth / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(remote_deploy, "DEPLOY_DIR", root)
    monkeypatch.setattr(remote_deploy, "ENV_FILE", root / ".env")
    monkeypatch.setattr(remote_deploy, "validate_credential_dir", lambda _: None)
    monkeypatch.setattr(remote_deploy, "current_main", lambda: COMMIT)
    monkeypatch.setattr(remote_deploy.shutil, "disk_usage", lambda _: types.SimpleNamespace(free=2 * 1024**3))
    monkeypatch.setattr(remote_deploy, "database_path", lambda: tmp_path / "football_ai.db")
    (tmp_path / "football_ai.db").write_bytes(b"synthetic")
    monkeypatch.setattr(remote_deploy, "check_database", lambda _: 1)
    monkeypatch.setattr(remote_deploy, "backup_database", lambda *_: tmp_path / "synthetic-backup.db")
    monkeypatch.setattr(remote_deploy, "verify_frontend_public_route", lambda: None)
    monkeypatch.setattr(remote_deploy, "frontend_mounts", lambda: ["--mount", "synthetic"])
    monkeypatch.setattr(remote_deploy, "ensure_network", lambda: None)
    monkeypatch.setattr(remote_deploy, "stage_frontend", lambda *_: None)
    monkeypatch.setattr(remote_deploy, "wait_healthy", lambda: None)
    monkeypatch.setattr(remote_deploy, "wait_frontend", lambda *_: None)
    monkeypatch.setattr(remote_deploy, "check_frontend_data_and_api", lambda _: None)
    monkeypatch.setattr(remote_deploy, "existing_frontend", lambda: None)
    old = {
        "State": {"Running": True},
        "Mounts": [{"Type": "volume", "Name": "football-ai-data", "Destination": "/var/lib/football-ai"}],
        "HostConfig": {
            "PortBindings": {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8000"}]},
            "RestartPolicy": {"Name": "unless-stopped"},
        },
    }

    def inspect(kind, *_args):
        if kind == "container":
            return old
        if kind == "image":
            return {
                "RepoDigests": [API_IMAGE, UI_IMAGE],
                "Config": {"Env": [f"FOOTBALL_AI_CHAMPION_SHA256={MODEL_SHA}"]},
            }
        raise AssertionError(kind)

    monkeypatch.setattr(remote_deploy, "docker_json", inspect)
    calls = []

    def run(*args, **_kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout="")

    monkeypatch.setattr(remote_deploy, "run", run)
    return root, calls


def test_two_service_deployment_records_digests(synthetic_vm) -> None:
    root, calls = synthetic_vm
    remote_deploy.deploy(COMMIT, API_IMAGE, MODEL_SHA, UI_IMAGE)
    state = json.loads((root / "last-deployment.json").read_text(encoding="utf-8"))
    assert state["image_ref"] == API_IMAGE
    assert state["frontend_ref"] == UI_IMAGE
    assert any(call[:3] == ("docker", "run", "-d") and UI_IMAGE in call for call in calls)
    assert any(call[:3] == ("docker", "run", "-d") and "--network" in call for call in calls)


def test_failed_frontend_restores_previous_api(synthetic_vm, monkeypatch) -> None:
    _root, calls = synthetic_vm
    attempts = iter((ValueError("UI failed"), None))

    def frontend_health(*_args):
        failure = next(attempts)
        if failure:
            raise failure

    monkeypatch.setattr(remote_deploy, "wait_frontend", frontend_health)
    with pytest.raises(ValueError, match="UI failed"):
        remote_deploy.deploy(COMMIT, API_IMAGE, MODEL_SHA, UI_IMAGE)
    assert ("docker", "rename", "football-tactical-ai-previous", "football-tactical-ai") in calls
    assert ("docker", "rm", "-f", "football-tactical-ai-ui") in calls


def test_frontend_mounts_keep_corpora_read_only_and_clips_writable(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(remote_deploy, "DEPLOY_DIR", tmp_path)
    root = tmp_path / "corpora"
    for directory in ("data", "open-data", "wyscout_data", "sample-data"):
        (root / directory).mkdir(parents=True)
    with pytest.raises(ValueError, match="clip library"):
        remote_deploy.frontend_mounts()
    (root / "sample-data/clips").mkdir()
    mounts = remote_deploy.frontend_mounts()
    assert len(mounts) == 10
    assert all("readonly" in item for item in mounts[1:8:2])
    assert mounts[-1].endswith("target=/opt/app/sample-data/clips")
    assert "readonly" not in mounts[-1]


def test_frontend_public_route_requires_401(monkeypatch) -> None:
    def challenge(*_args, **_kwargs):
        raise HTTPError("https://example.test", 401, "Unauthorized", {}, None)

    monkeypatch.setattr(remote_deploy, "urlopen", challenge)
    remote_deploy.verify_frontend_public_route()
    monkeypatch.setattr(remote_deploy, "urlopen", lambda *_args, **_kwargs: object())
    with pytest.raises(ValueError, match="not protected"):
        remote_deploy.verify_frontend_public_route()


def test_existing_frontend_requires_running_and_loopback(monkeypatch) -> None:
    info = {
        "State": {"Running": True},
        "HostConfig": {"PortBindings": {"8501/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8501"}]}},
    }
    monkeypatch.setattr(remote_deploy, "run", lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(remote_deploy, "docker_json", lambda *_args: info)
    assert remote_deploy.existing_frontend() == info
    info["HostConfig"]["PortBindings"]["8501/tcp"][0]["HostIp"] = "0.0.0.0"
    with pytest.raises(ValueError, match="loopback"):
        remote_deploy.existing_frontend()
    info["HostConfig"]["PortBindings"]["8501/tcp"][0]["HostIp"] = "127.0.0.1"
    info["State"]["Running"] = False
    with pytest.raises(ValueError, match="not running"):
        remote_deploy.existing_frontend()
    monkeypatch.setattr(remote_deploy, "run", lambda *_args, **_kwargs: subprocess.CompletedProcess([], 1))
    assert remote_deploy.existing_frontend() is None


def test_frontend_candidate_is_removed_even_on_failure(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(remote_deploy, "run", lambda *args, **_kwargs: calls.append(args))
    monkeypatch.setattr(remote_deploy, "start_frontend", lambda *_args: None)
    monkeypatch.setattr(remote_deploy, "wait_frontend", lambda *_args: None)
    monkeypatch.setattr(
        remote_deploy, "check_frontend_data_and_api", lambda *_args: (_ for _ in ()).throw(ValueError("invalid data"))
    )
    with pytest.raises(ValueError, match="invalid data"):
        remote_deploy.stage_frontend(UI_IMAGE, [])
    assert calls.count(("docker", "rm", "-f", remote_deploy.FRONTEND_CANDIDATE)) == 2


def test_frontend_health_checks_require_running_container_and_http(monkeypatch) -> None:
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return b"ready"

    paths = []
    monkeypatch.setattr(remote_deploy, "urlopen", lambda url, timeout: paths.append((url, timeout)) or Response())
    monkeypatch.setattr(
        remote_deploy, "docker_json", lambda *_args: {"State": {"Running": True, "Health": {"Status": "healthy"}}}
    )
    remote_deploy.wait_frontend("synthetic-ui", 8502)
    assert paths == [
        ("http://127.0.0.1:8502/_stcore/health", 10),
        ("http://127.0.0.1:8502/", 10),
    ]
    monkeypatch.setattr(remote_deploy, "docker_json", lambda *_args: {"State": {"Running": False}})
    with pytest.raises(ValueError, match="exited"):
        remote_deploy.wait_frontend("synthetic-ui", 8502)


def test_frontend_internal_api_and_inventory_are_checked(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(remote_deploy, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    remote_deploy.check_frontend_data_and_api("synthetic-ui")
    assert calls[0][0][2:5] == ("synthetic-ui", "python", "-m")
    assert "--strict" in calls[0][0] and "--deep" in calls[0][0]
    assert "football-tactical-ai:8000/health" in calls[1][0][-1]


def test_two_service_failure_restores_prior_frontend(synthetic_vm, monkeypatch) -> None:
    _root, calls = synthetic_vm
    monkeypatch.setattr(
        remote_deploy,
        "existing_frontend",
        lambda: {"HostConfig": {"RestartPolicy": {"Name": "always"}}},
    )
    attempts = iter((ValueError("UI failed"), None))

    def frontend_health(*_args):
        failure = next(attempts)
        if failure:
            raise failure

    monkeypatch.setattr(remote_deploy, "wait_frontend", frontend_health)
    with pytest.raises(ValueError, match="UI failed"):
        remote_deploy.deploy(COMMIT, API_IMAGE, MODEL_SHA, UI_IMAGE)
    assert ("docker", "rename", remote_deploy.FRONTEND, remote_deploy.FRONTEND_PREVIOUS) in calls
    assert ("docker", "rename", remote_deploy.FRONTEND_PREVIOUS, remote_deploy.FRONTEND) in calls
    assert ("docker", "update", "--restart=always", remote_deploy.FRONTEND) in calls


@pytest.fixture
def synthetic_rollback(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "fcntl", types.SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *_: None))
    monkeypatch.setattr(remote_rollback, "ROOT", tmp_path)
    (tmp_path / "last-deployment.json").write_text(
        json.dumps(
            {
                "image_ref": API_IMAGE,
                "frontend_ref": UI_IMAGE,
                "previous_restart_policy": "unless-stopped",
                "frontend_previous_restart_policy": "unless-stopped",
            }
        ),
        encoding="utf-8",
    )

    def inspect(name):
        if name.endswith("-failed"):
            raise subprocess.CalledProcessError(1, "docker inspect")
        if name == remote_rollback.CURRENT:
            return {"Config": {"Image": API_IMAGE}}
        if name == remote_rollback.FRONTEND:
            return {"Config": {"Image": UI_IMAGE}}
        if name == remote_rollback.PREVIOUS:
            return {"State": {"Status": "exited"}, "Mounts": [{"Name": "football-ai-data"}]}
        return {"State": {"Status": "exited"}}

    monkeypatch.setattr(remote_rollback, "inspect", inspect)
    monkeypatch.setattr(remote_rollback, "backup_sqlite", lambda: tmp_path / "backup.db")
    monkeypatch.setattr(remote_rollback, "healthy", lambda: None)
    monkeypatch.setattr(remote_rollback, "healthy_frontend", lambda: None)
    calls = []
    monkeypatch.setattr(remote_rollback, "docker", lambda *args: calls.append(args))
    return calls


def test_manual_rollback_restores_both_services(synthetic_rollback) -> None:
    calls = synthetic_rollback
    remote_rollback.rollback(API_IMAGE)
    assert ("rename", remote_rollback.PREVIOUS, remote_rollback.CURRENT) in calls
    assert ("rename", remote_rollback.FRONTEND_PREVIOUS, remote_rollback.FRONTEND) in calls
    assert ("start", remote_rollback.FRONTEND) in calls


def test_failed_manual_frontend_rollback_restores_deployed_pair(synthetic_rollback, monkeypatch) -> None:
    calls = synthetic_rollback
    monkeypatch.setattr(remote_rollback, "healthy_frontend", lambda: (_ for _ in ()).throw(ValueError("UI unhealthy")))
    with pytest.raises(ValueError, match="UI unhealthy"):
        remote_rollback.rollback(API_IMAGE)
    assert ("rename", remote_rollback.FRONTEND_FAILED, remote_rollback.FRONTEND) in calls
    assert ("rename", remote_rollback.FAILED, remote_rollback.CURRENT) in calls


def test_manual_rollback_checks_streamlit_health(monkeypatch) -> None:
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setattr(remote_rollback, "inspect", lambda *_args: {"State": {"Health": {"Status": "healthy"}}})
    monkeypatch.setattr(remote_rollback, "urlopen", lambda *_args, **_kwargs: Response())
    remote_rollback.healthy_frontend()
