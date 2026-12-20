"""SQLite persistence layer for the Football Tactical AI REST API.

Tables:
- users: comptes utilisateurs (admin / analyst) avec mot de passe haché PBKDF2-SHA256.
- watchlist: observations tactiques CRUD (GET / POST / DELETE /watchlist).
- prediction_logs: historique automatique des inférences IA (POST /predict/xg & /predict/xt).
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]


def get_db_path() -> Path:
    """Resolve the active SQLite database path (overridable via env var for pytest isolation)."""
    custom = os.environ.get("FOOTBALL_AI_DB_PATH")
    if custom:
        return Path(custom)
    # Backward-compatible test override: if FOOTBALL_AI_WATCHLIST_PATH is set in a test,
    # colocate an isolated sqlite db in the same temporary directory.
    wl_override = os.environ.get("FOOTBALL_AI_WATCHLIST_PATH")
    if wl_override:
        return Path(wl_override).with_suffix(".db")
    return ROOT / "data" / "football_ai.db"


def hash_password(password: str, salt: str | None = None) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random salt."""
    salt_hex = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_hex.encode("utf-8"), 100_000)
    return f"pbkdf2_sha256${salt_hex}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
    try:
        scheme, salt_hex, expected_hex = stored_hash.split("$", 2)
    except ValueError:
        return False
    if scheme != "pbkdf2_sha256":
        return False
    candidate = hash_password(password, salt=salt_hex)
    return hmac.compare_digest(candidate, stored_hash)


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Yield an initialized SQLite connection with row_factory=sqlite3.Row."""
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create SQLite tables if missing and seed default demo users (admin & analyst)."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('admin', 'analyst')),
                password_hash TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS watchlist (
                id TEXT PRIMARY KEY,
                item_type TEXT NOT NULL,
                title TEXT NOT NULL,
                reference TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                metric_value REAL,
                created_by TEXT,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                endpoint TEXT NOT NULL,
                model_key TEXT NOT NULL,
                username TEXT,
                input_json TEXT NOT NULL,
                primary_metric REAL NOT NULL,
                summary TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );
            """
        )

        # Seed default accounts if not present (idempotent)
        now_iso = datetime.now(timezone.utc).isoformat()
        default_users = [
            ("admin", "Saad-Eddine ID HAISSOUN (Admin)", "admin", "admin123"),
            ("analyst", "Mahdi ELMESKINI (Analyste)", "analyst", "analyst123"),
        ]
        for username, full_name, role, raw_pwd in default_users:
            exists = conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone()
            if not exists:
                conn.execute(
                    """
                    INSERT INTO users (username, full_name, role, password_hash, created_at_utc)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (username, full_name, role, hash_password(raw_pwd), now_iso),
                )


# ==============================================================================
# USERS QUERIES
# ==============================================================================
def get_user_by_username(username: str) -> dict[str, Any] | None:
    init_db()
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
        return dict(row) if row else None


def list_users() -> list[dict[str, Any]]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, username, full_name, role, created_at_utc FROM users ORDER BY id ASC"
        ).fetchall()
        return [dict(r) for r in rows]


def create_user(username: str, full_name: str, password: str, role: str = "analyst") -> dict[str, Any]:
    init_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO users (username, full_name, role, password_hash, created_at_utc)
            VALUES (?, ?, ?, ?, ?)
            """,
            (username.strip(), full_name.strip(), role, hash_password(password), now_iso),
        )
        row = conn.execute(
            "SELECT id, username, full_name, role, created_at_utc FROM users WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()
        return dict(row)


# ==============================================================================
# WATCHLIST CRUD QUERIES
# ==============================================================================
def db_list_watchlist() -> list[dict[str, Any]]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, item_type, title, reference, note, metric_value, created_by, created_at_utc
            FROM watchlist
            ORDER BY created_at_utc DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def db_add_watchlist_item(item: dict[str, Any]) -> dict[str, Any]:
    init_db()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO watchlist (id, item_type, title, reference, note, metric_value, created_by, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item["id"],
                item["item_type"],
                item["title"],
                item["reference"],
                item["note"],
                item.get("metric_value"),
                item.get("created_by"),
                item["created_at_utc"],
            ),
        )
    return item


def db_delete_watchlist_item(item_id: str) -> bool:
    init_db()
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM watchlist WHERE id = ?", (item_id,))
        return cur.rowcount > 0


# ==============================================================================
# PREDICTION HISTORY QUERIES
# ==============================================================================
def db_log_prediction(
    endpoint: str,
    model_key: str,
    payload: dict[str, Any],
    primary_metric: float,
    summary: str,
    username: str | None = None,
) -> int:
    init_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO prediction_logs (endpoint, model_key, username, input_json, primary_metric, summary, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                endpoint,
                model_key,
                username or "anonymous",
                json.dumps(payload, ensure_ascii=False),
                float(primary_metric),
                summary,
                now_iso,
            ),
        )
        return int(cur.lastrowid)


def db_list_prediction_logs(limit: int = 50, endpoint: str | None = None) -> list[dict[str, Any]]:
    init_db()
    with get_connection() as conn:
        if endpoint:
            rows = conn.execute(
                """
                SELECT id, endpoint, model_key, username, input_json, primary_metric, summary, created_at_utc
                FROM prediction_logs
                WHERE endpoint = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (endpoint, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, endpoint, model_key, username, input_json, primary_metric, summary, created_at_utc
                FROM prediction_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            rec = dict(r)
            try:
                rec["input_payload"] = json.loads(rec.pop("input_json"))
            except ValueError:
                rec["input_payload"] = {}
            results.append(rec)
        return results


def db_clear_prediction_logs() -> int:
    init_db()
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM prediction_logs")
        return int(cur.rowcount)
