"""One-time, interactive bootstrap of the first administrator.

Set FOOTBALL_AI_DB_PATH to the intended isolated database and run this module
locally. No password is accepted on the command line or written to logs.
"""

from __future__ import annotations

import getpass
import os

from api.config import validate_security_config
from api.database import create_user, get_connection, init_db


def main() -> None:
    validate_security_config()
    if not os.getenv("FOOTBALL_AI_DB_PATH"):
        raise SystemExit("Set FOOTBALL_AI_DB_PATH explicitly before bootstrap.")
    init_db()
    with get_connection() as conn:
        count = conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0]
    if count:
        raise SystemExit("An administrator already exists; bootstrap refused.")
    username = input("Administrator username: ").strip()
    full_name = input("Administrator full name: ").strip()
    password = getpass.getpass("Password (at least 12 characters): ")
    confirm = getpass.getpass("Confirm password: ")
    if len(username) < 3 or len(full_name) < 2 or len(password) < 12 or password != confirm:
        raise SystemExit("Invalid input or passwords do not match.")
    create_user(username=username, full_name=full_name, password=password, role="admin")
    print("Administrator created.")


if __name__ == "__main__":
    main()
