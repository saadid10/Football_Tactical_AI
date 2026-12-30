"""Verify SQLite initialization avoids per-request DDL without losing isolation."""

from api import database


def test_hot_auth_and_history_queries_initialize_each_temp_database_once(tmp_path, monkeypatch):
    monkeypatch.setenv("FOOTBALL_AI_ENV", "test")
    monkeypatch.setenv("FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS", "1")
    original = database.init_db
    calls = []

    def counted_init():
        calls.append(str(database.get_db_path()))
        return original()

    monkeypatch.setattr(database, "init_db", counted_init)
    for name in ("first", "second"):
        path = tmp_path / f"{name}.db"
        monkeypatch.setenv("FOOTBALL_AI_DB_PATH", str(path))
        assert database.get_user_by_username("analyst")["role"] == "analyst"
        assert database.get_user_by_username("analyst")["is_active"] == 1
        database.db_log_prediction("/predict/xt", "xt_wc_2022", {"fixture": name}, 0.1, "synthetic", "analyst")
        database.db_log_prediction("/predict/xt", "xt_wc_2022", {"fixture": name}, 0.2, "synthetic", "analyst")
        with database.get_connection() as connection:
            assert connection.execute("SELECT COUNT(*) FROM prediction_logs").fetchone()[0] == 2
    assert calls == [str(tmp_path / "first.db"), str(tmp_path / "second.db")]


def test_recreated_database_is_initialized_again(tmp_path, monkeypatch):
    path = tmp_path / "recreated.db"
    monkeypatch.setenv("FOOTBALL_AI_ENV", "test")
    monkeypatch.setenv("FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS", "0")
    monkeypatch.setenv("FOOTBALL_AI_DB_PATH", str(path))
    assert database.get_user_by_username("missing") is None
    path.unlink()
    assert database.get_user_by_username("missing") is None
    with database.get_connection() as connection:
        assert connection.execute("SELECT name FROM sqlite_master WHERE name='users'").fetchone() is not None


def test_explicit_wal_mode_keeps_prediction_history(tmp_path, monkeypatch):
    monkeypatch.setenv("FOOTBALL_AI_ENV", "test")
    monkeypatch.setenv("FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS", "0")
    monkeypatch.setenv("FOOTBALL_AI_DB_PATH", str(tmp_path / "wal.db"))
    monkeypatch.setenv("FOOTBALL_AI_SQLITE_WAL", "1")
    database.init_db()
    database.db_log_prediction("/predict/xg", "mlflow_champion", {"x": 108}, 0.2, "synthetic", "analyst")
    with database.get_connection() as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert connection.execute("SELECT COUNT(*) FROM prediction_logs").fetchone()[0] == 1
