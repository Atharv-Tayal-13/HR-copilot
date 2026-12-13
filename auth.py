import hashlib
import hmac
import json
import os
import secrets

USERS_FILE = "users.json"


def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random per-user salt."""
    salt_hex = salt_hex or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        100_000,
    )
    return salt_hex, dk.hex()


def _verify_password(password: str, salt_hex: str, expected_hash: str) -> bool:
    """Constant-time password verification."""
    _, computed_hash = _hash_password(password, salt_hex)
    return hmac.compare_digest(computed_hash, expected_hash)


def _load_users() -> dict:
    if not os.path.exists(USERS_FILE):
        return {}
    try:
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_users(users: dict) -> None:
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def init_users_db() -> None:
    """Seed default demo accounts on first run (never stores plaintext passwords)."""
    if os.path.exists(USERS_FILE):
        return

    admin_salt, admin_hash = _hash_password("admin123")
    emp_salt, emp_hash = _hash_password("emp123")

    default_users = {
        "admin": {
            "full_name": "HR Administrator",
            "role": "HR_ADMIN",
            "salt": admin_salt,
            "password_hash": admin_hash,
        },
        "employee": {
            "full_name": "Acme Employee",
            "role": "EMPLOYEE",
            "salt": emp_salt,
            "password_hash": emp_hash,
        },
    }
    _save_users(default_users)


def authenticate_user(username: str, password: str) -> dict | None:
    """Validate credentials and return user profile dict, or None if invalid."""
    init_users_db()
    uname = username.strip().lower()
    users = _load_users()
    record = users.get(uname)
    if not record:
        return None
    if _verify_password(password, record["salt"], record["password_hash"]):
        return {
            "username": uname,
            "full_name": record["full_name"],
            "role": record["role"],
        }
    return None


def register_employee(username: str, full_name: str, password: str) -> tuple[bool, str]:
    """Self-registration creates standard EMPLOYEE accounts only (never HR_ADMIN)."""
    init_users_db()
    uname = username.strip().lower()
    if len(uname) < 3 or " " in uname:
        return False, "Username must be at least 3 characters with no spaces."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."

    users = _load_users()
    if uname in users:
        return False, "Username already exists."

    salt, pw_hash = _hash_password(password)
    users[uname] = {
        "full_name": full_name.strip() or uname,
        "role": "EMPLOYEE",
        "salt": salt,
        "password_hash": pw_hash,
    }
    _save_users(users)
    return True, "Account created. You can now sign in."