"""Role-based authentication for StockScope using stdlib scrypt hashing.

Security guarantees:
- Passwords are salted with 16 random bytes and hashed with hashlib.scrypt.
- Verification uses constant-time hmac.compare_digest.
- NO hardcoded admin password exists anywhere in the codebase.
- Initial admin bootstrap reads strictly server-side from environment variables
  (STOCKSCOPE_ADMIN_USERNAME / STOCKSCOPE_ADMIN_PASSWORD) or Streamlit secrets
  ([admin] section). Self-registration always assigns role='user'.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import hmac
import os
from pathlib import Path
import sqlite3
from typing import Any

from services.database import (
    DEFAULT_DB_PATH,
    count_admins,
    create_user,
    get_user_by_identifier,
    get_user_by_username,
    log_system_event,
    record_user_login,
)


def hash_password(password: str) -> str:
    """Hash a plaintext password using scrypt with a fresh 16-byte random salt."""
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt = os.urandom(16)
    derived = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify password against stored scrypt hash in constant time."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 3 or parts[0] != "scrypt":
        return False
    try:
        salt = bytes.fromhex(parts[1])
        expected = bytes.fromhex(parts[2])
    except ValueError:
        return False
    derived = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return hmac.compare_digest(derived, expected)


def _read_bootstrap_admin_credentials() -> tuple[str | None, str | None]:
    """Read optional initial admin credentials from env vars or st.secrets."""
    username = os.environ.get("STOCKSCOPE_ADMIN_USERNAME", "").strip()
    password = os.environ.get("STOCKSCOPE_ADMIN_PASSWORD", "").strip()
    if username and password:
        return username, password
    try:
        import streamlit as st

        admin_sec = st.secrets.get("admin")
        if isinstance(admin_sec, Mapping):
            sec_user = str(admin_sec.get("username", "")).strip()
            sec_pass = str(admin_sec.get("password", "")).strip()
            if sec_user and sec_pass:
                return sec_user, sec_pass
    except Exception:
        pass
    return None, None


def bootstrap_admin_from_env(db_path: Path = DEFAULT_DB_PATH) -> bool:
    """Create the first admin account if none exists and env/secrets provide credentials."""
    if count_admins(db_path) > 0:
        return False
    username, password = _read_bootstrap_admin_credentials()
    if not username or not password:
        return False
    if get_user_by_username(username, db_path) is not None:
        return False
    create_user(username, hash_password(password), role="admin", db_path=db_path)
    log_system_event("INFO", "auth", f"Initial admin account '{username.lower()}' bootstrapped from server config.", db_path=db_path)
    return True


def register_user(
    username: str,
    password: str,
    email: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Public self-registration — ALWAYS assigns role='user'."""
    uname = username.strip().lower()
    if len(uname) < 3:
        raise ValueError("Username must be at least 3 characters long.")
    if " " in uname:
        raise ValueError("Username cannot contain spaces.")
    pw_hash = hash_password(password)
    try:
        user_id = create_user(uname, pw_hash, email=email, role="user", db_path=db_path)
    except sqlite3.IntegrityError as exc:
        raise ValueError("That username or email is already registered.") from exc
    log_system_event("INFO", "auth", f"New user account registered: {uname}", db_path=db_path)
    return {
        "id": user_id,
        "username": uname,
        "email": email.strip().lower() if email and email.strip() else None,
        "role": "user",
        "is_active": True,
    }


def authenticate_user(
    identifier: str,
    password: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Verify credentials (username OR email) and return safe session user dict."""
    user = get_user_by_identifier(identifier, db_path)
    if not user:
        return None
    if not int(user.get("is_active", 0)):
        return None
    if not verify_password(password, str(user.get("password_hash", ""))):
        log_system_event("WARNING", "auth", f"Failed login attempt for '{identifier.strip().lower()}'.", db_path=db_path)
        return None
    record_user_login(int(user["id"]), db_path)
    log_system_event("INFO", "auth", f"User '{user['username']}' signed in ({user['role']}).", db_path=db_path)
    return {
        "id": int(user["id"]),
        "username": str(user["username"]),
        "email": user.get("email"),
        "role": str(user["role"]),
        "is_active": True,
    }


def is_admin_user(user: dict[str, Any] | None) -> bool:
    """Return True strictly when user is authenticated, active, and has role='admin'."""
    return bool(user and user.get("is_active") and user.get("role") == "admin")


def require_admin(user: dict[str, Any] | None) -> None:
    """Raise PermissionError unless caller is an authenticated active admin."""
    if not is_admin_user(user):
        raise PermissionError("Administrator privileges are required for this action.")
