"""Security settings validated before opening the application database."""

from __future__ import annotations

import os
import secrets

DEVELOPMENT_SECRET = secrets.token_urlsafe(48)
INSECURE_SECRETS = {"football-tactical-ai-iadata-secret-key-2026", "change-me", "secret"}


def environment() -> str:
    value = os.getenv("FOOTBALL_AI_ENV", "development").lower()
    if value not in {"development", "test", "production"}:
        raise ValueError("FOOTBALL_AI_ENV must be development, test or production")
    return value


def jwt_secret() -> str:
    supplied = os.getenv("FOOTBALL_AI_JWT_SECRET", "")
    if environment() == "production" and (
        len(supplied.encode("utf-8")) < 32
        or supplied.lower() in INSECURE_SECRETS
        or "change-me" in supplied.lower()
        or len(set(supplied)) < 16
    ):
        raise ValueError("Production requires a strong FOOTBALL_AI_JWT_SECRET (at least 32 bytes)")
    return supplied or DEVELOPMENT_SECRET


def jwt_expire_minutes() -> int:
    value = int(os.getenv("FOOTBALL_AI_JWT_EXPIRE_MINUTES", "120"))
    if not 1 <= value <= 1440:
        raise ValueError("FOOTBALL_AI_JWT_EXPIRE_MINUTES must be between 1 and 1440")
    return value


def demo_accounts_enabled() -> bool:
    enabled = os.getenv("FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS", "0") == "1"
    if enabled and environment() == "production":
        raise ValueError("Demo accounts are forbidden in production")
    if enabled and not (os.getenv("FOOTBALL_AI_DB_PATH") or os.getenv("FOOTBALL_AI_WATCHLIST_PATH")):
        raise ValueError("Demo accounts require an explicit isolated database path")
    return enabled


def public_registration_enabled() -> bool:
    return os.getenv("FOOTBALL_AI_ALLOW_PUBLIC_REGISTRATION", "0") == "1"


def cors_origins() -> list[str]:
    origins = [x.strip() for x in os.getenv("FOOTBALL_AI_CORS_ORIGINS", "").split(",") if x.strip()]
    if environment() == "production" and ("*" in origins or not origins):
        raise ValueError("Production requires explicit FOOTBALL_AI_CORS_ORIGINS")
    if environment() == "production" and any(not origin.startswith("https://") for origin in origins):
        raise ValueError("Production CORS origins must use HTTPS")
    return origins or ["http://127.0.0.1:8501", "http://localhost:8501"]


def validate_security_config() -> None:
    environment()
    jwt_secret()
    jwt_expire_minutes()
    demo_accounts_enabled()
    cors_origins()
    if environment() == "production" and not os.getenv("FOOTBALL_AI_DB_PATH"):
        raise ValueError("Production requires an explicit FOOTBALL_AI_DB_PATH")
