"""Check one-time admin bootstrap failure paths with only temporary databases."""

import getpass

import pytest

from api.database import get_connection
from scripts.bootstrap_admin import main as bootstrap_admin


def test_bootstrap_requires_explicit_database_path(monkeypatch):
    monkeypatch.setenv("FOOTBALL_AI_ENV", "test")
    monkeypatch.setenv("FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS", "0")
    monkeypatch.delenv("FOOTBALL_AI_DB_PATH", raising=False)
    with pytest.raises(SystemExit, match="FOOTBALL_AI_DB_PATH"):
        bootstrap_admin()


@pytest.mark.parametrize(
    "answers,passwords",
    [
        (("ab", "Administrator"), ("long-password-123", "long-password-123")),
        (("newadmin", "Administrator"), ("long-password-123", "different-password-123")),
    ],
)
def test_bootstrap_rejects_invalid_credentials(tmp_path, monkeypatch, answers, passwords):
    db_path = tmp_path / "bootstrap-rejected.db"
    monkeypatch.setenv("FOOTBALL_AI_ENV", "test")
    monkeypatch.setenv("FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS", "0")
    monkeypatch.setenv("FOOTBALL_AI_DB_PATH", str(db_path))
    answer_iter = iter(answers)
    password_iter = iter(passwords)
    monkeypatch.setattr("builtins.input", lambda prompt: next(answer_iter))
    monkeypatch.setattr(getpass, "getpass", lambda prompt: next(password_iter))
    with pytest.raises(SystemExit, match="Invalid input"):
        bootstrap_admin()
    with get_connection() as connection:
        assert connection.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0] == 0
