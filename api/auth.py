"""JWT (HS256) authentication and Role-Based Access Control (RBAC) for FastAPI.

Tokens are passed exclusively in the HTTP Header:
    Authorization: Bearer <access_token>

Roles:
- admin: accès complet (gestion des utilisateurs, purge historique, endpoints analytiques).
- analyst: accès aux inférences IA, consultation profil/historique et watchlist (403 sur routes admin).
"""

from __future__ import annotations

import base64
import binascii
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
from typing import Any

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api.database import get_user_by_username
from api.config import jwt_expire_minutes, jwt_secret

JWT_ALGORITHM = "HS256"

bearer_scheme = HTTPBearer(auto_error=False)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def create_access_token(username: str, role: str, full_name: str, expires_minutes: int | None = None) -> str:
    """Create a standard RFC 7519 HS256 JWT token."""
    now = datetime.now(timezone.utc)
    exp = now + timedelta(minutes=jwt_expire_minutes() if expires_minutes is None else expires_minutes)
    header = {"alg": JWT_ALGORITHM, "typ": "JWT"}
    payload = {
        "sub": username,
        "role": role,
        "full_name": full_name,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    signature = hmac.new(jwt_secret().encode("utf-8"), signing_input, hashlib.sha256).digest()
    sig_b64 = _b64url_encode(signature)
    return f"{header_b64}.{payload_b64}.{sig_b64}"


def decode_access_token(token: str) -> dict[str, Any]:
    """Validate HS256 signature and expiration of a JWT token."""
    parts = token.split(".")
    if len(parts) != 3:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token JWT mal formé.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = _b64url_encode(hmac.new(jwt_secret().encode("utf-8"), signing_input, hashlib.sha256).digest())
    if not hmac.compare_digest(sig_b64, expected_sig):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Signature JWT invalide.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, TypeError, binascii.Error) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Payload JWT illisible.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if not isinstance(header, dict) or not isinstance(payload, dict):
        raise HTTPException(status_code=401, detail="Token JWT invalide.", headers={"WWW-Authenticate": "Bearer"})
    now = int(datetime.now(timezone.utc).timestamp())
    exp = payload.get("exp")
    iat = payload.get("iat")
    if (
        header.get("alg") != JWT_ALGORITHM
        or header.get("typ") != "JWT"
        or not isinstance(payload.get("sub"), str)
        or not isinstance(exp, int)
        or not isinstance(iat, int)
        or exp <= now
        or iat > now + 60
        or exp <= iat
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token JWT expiré. Veuillez vous reconnecter via POST /auth/login.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict[str, Any]:
    """Require a valid Bearer JWT in the Authorization HTTP header (401 otherwise)."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentification requise : envoyez le header 'Authorization: Bearer <token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = decode_access_token(credentials.credentials)
    user = get_user_by_username(str(payload.get("sub", "")))
    if user is None or not user["is_active"] or payload.get("role") != user["role"]:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Utilisateur associé au token introuvable.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {
        "id": user["id"],
        "username": user["username"],
        "full_name": user["full_name"],
        "role": user["role"],
        "created_at_utc": user["created_at_utc"],
    }


def require_admin(current_user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    """Restrict an endpoint strictly to users with role='admin' (403 Forbidden otherwise)."""
    if current_user.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Accès refusé (403 Forbidden) : le rôle '{current_user.get('role')}' "
                "ne dispose pas des privilèges 'admin' requis pour cette opération."
            ),
        )
    return current_user
