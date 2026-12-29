"""Keep every test database outside the historical SQLite files."""

import atexit
import os
import tempfile
from pathlib import Path

_db_dir = tempfile.TemporaryDirectory(prefix="football_ai_tests_")
atexit.register(_db_dir.cleanup)
os.environ["FOOTBALL_AI_ENV"] = "test"
os.environ["FOOTBALL_AI_WATCHLIST_PATH"] = str(Path(_db_dir.name) / "collection.db")
os.environ["FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS"] = "1"
os.environ["FOOTBALL_AI_ALLOW_PUBLIC_REGISTRATION"] = "1"
