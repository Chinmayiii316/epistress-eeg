"""
Secure authentication, memory-hard scrypt password hashing, server-side session
management, account lockout, and backend-enforced Role-Based Access Control (RBAC).

NO default production credentials or hardcoded passwords exist anywhere in this module.
"""

from __future__ import annotations
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set

from src.security.audit_log import log_security_event
from src.security.config import SecurityConfig, get_security_config

ROLE_ADMIN = "administrator"
ROLE_RESEARCHER = "researcher"
VALID_ROLES = {ROLE_ADMIN, ROLE_RESEARCHER}

# Scrypt parameters (RFC 7914 memory-hard KDF, standard library hashlib.scrypt)
SCRYPT_N = 16384  # 2^14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32
SALT_BYTES = 16

ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    ROLE_ADMIN: {
        "manage_users",
        "view_audit_logs",
        "manage_retention",
        "view_admin_settings",
        "manage_consent",
        "delete_participant_data",
        "view_cohort_identifiers",
        "run_eeg_analysis",
        "upload_eeg",
        "view_results",
        "export_reports",
    },
    ROLE_RESEARCHER: {
        "run_eeg_analysis",
        "upload_eeg",
        "view_results",
        "export_reports",
        "manage_consent",
    },
}

_USERNAME_RE = re.compile(r"^[a-zA-Z0-9._-]{3,40}$")


@dataclass(frozen=True)
class SessionContext:
    token: str
    user_id: str
    username: str
    role: str
    created_at_utc: str
    last_active_utc: str


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat()


def _parse_iso(val: str) -> datetime:
    return datetime.fromisoformat(val)


def validate_password_strength(password: str) -> None:
    """Enforce baseline password complexity policy."""
    if not isinstance(password, str) or len(password) < 12:
        raise ValueError("Password must be at least 12 characters long.")
    if not re.search(r"[A-Z]", password):
        raise ValueError("Password must include at least one uppercase letter.")
    if not re.search(r"[a-z]", password):
        raise ValueError("Password must include at least one lowercase letter.")
    if not re.search(r"[0-9]", password):
        raise ValueError("Password must include at least one digit.")
    if not re.search(r"[^A-Za-z0-9]", password):
        raise ValueError("Password must include at least one symbol.")


def hash_password(password: str) -> str:
    """Hash a password with memory-hard scrypt and a random 128-bit salt."""
    salt = os.urandom(SALT_BYTES)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    dk_b64 = base64.b64encode(dk).decode("ascii")
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt_b64}${dk_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against a stored scrypt password hash."""
    try:
        parts = stored_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt = base64.b64decode(parts[4].encode("ascii"))
        expected = base64.b64decode(parts[5].encode("ascii"))
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
        )
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _load_json_dict(path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_json_dict(path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def has_permission(role: str, permission: str) -> bool:
    """Check whether a role holds a specific backend permission."""
    return permission in ROLE_PERMISSIONS.get(role, set())


def require_permission(
    session: Optional[SessionContext],
    permission: str,
    config: Optional[SecurityConfig] = None,
) -> SessionContext:
    """
    Backend authorization guard. Re-validates the server-side session token
    and enforces RBAC permission. Raises PermissionError and emits ACCESS_DENIED audit event on failure.
    """
    cfg = config or get_security_config()
    if session is None:
        log_security_event(
            "ACCESS_DENIED", actor="anonymous", role="none", status="denied",
            details={"permission": permission, "reason": "no_session"}, config=cfg,
        )
        raise PermissionError("Authentication required.")

    live = validate_session(session.token, config=cfg)
    if live is None:
        log_security_event(
            "ACCESS_DENIED", actor=session.username, role=session.role, status="denied",
            details={"permission": permission, "reason": "invalid_or_expired_session"}, config=cfg,
        )
        raise PermissionError("Session expired or invalid. Please log in again.")

    if not has_permission(live.role, permission):
        log_security_event(
            "ACCESS_DENIED", actor=live.username, role=live.role, status="denied",
            details={"permission": permission, "reason": "insufficient_role"}, config=cfg,
        )
        raise PermissionError(f"Role '{live.role}' does not have permission '{permission}'.")

    return live


def users_exist(config: Optional[SecurityConfig] = None) -> bool:
    """Return True if at least one user account has been initialized."""
    cfg = config or get_security_config()
    users = _load_json_dict(cfg.users_file)
    return len(users) > 0


def create_user(
    username: str,
    password: str,
    role: str = ROLE_RESEARCHER,
    actor_session: Optional[SessionContext] = None,
    bootstrap: bool = False,
    config: Optional[SecurityConfig] = None,
) -> Dict[str, Any]:
    """
    Create a new user account with a scrypt-hashed password.
    Requires either Administrator session OR bootstrap=True when initializing the very first admin.
    """
    cfg = config or get_security_config()
    cfg.ensure_directories()

    uname = str(username).strip().lower()
    if not _USERNAME_RE.match(uname):
        raise ValueError("Username must be 3–40 characters (letters, digits, '.', '_', '-').")
    if role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{role}'. Expected one of {sorted(VALID_ROLES)}.")

    users = _load_json_dict(cfg.users_file)
    if bootstrap:
        if len(users) > 0:
            raise PermissionError("Bootstrap is permitted only when no user accounts exist.")
        actor_name, actor_role = "cli_bootstrap", "system"
    else:
        admin = require_permission(actor_session, "manage_users", config=cfg)
        actor_name, actor_role = admin.username, admin.role

    if uname in users:
        raise ValueError("An account with that username already exists.")

    validate_password_strength(password)
    uid = f"usr_{secrets.token_hex(8)}"
    record = {
        "user_id": uid,
        "username": uname,
        "role": role,
        "password_hash": hash_password(password),
        "active": True,
        "failed_attempts": 0,
        "locked_until_utc": None,
        "created_at_utc": _iso(_utc_now()),
    }
    users[uname] = record
    _save_json_dict(cfg.users_file, users)

    log_security_event(
        "USER_CREATED", actor=actor_name, role=actor_role, resource_id=uid,
        details={"target_username": uname, "assigned_role": role}, config=cfg,
    )
    return {"user_id": uid, "username": uname, "role": role, "active": True, "created_at_utc": record["created_at_utc"]}


def list_users(
    actor_session: SessionContext,
    config: Optional[SecurityConfig] = None,
) -> List[Dict[str, Any]]:
    """Admin-only user listing (never exposes password hashes)."""
    cfg = config or get_security_config()
    require_permission(actor_session, "manage_users", config=cfg)
    users = _load_json_dict(cfg.users_file)
    out = []
    for u in users.values():
        out.append({
            "user_id": u["user_id"],
            "username": u["username"],
            "role": u["role"],
            "active": u.get("active", True),
            "failed_attempts": u.get("failed_attempts", 0),
            "locked_until_utc": u.get("locked_until_utc"),
            "created_at_utc": u.get("created_at_utc"),
        })
    return sorted(out, key=lambda r: r["username"])


def set_user_active(
    actor_session: SessionContext,
    target_username: str,
    active: bool,
    config: Optional[SecurityConfig] = None,
) -> Dict[str, Any]:
    """Admin-only account activation / deactivation."""
    cfg = config or get_security_config()
    admin = require_permission(actor_session, "manage_users", config=cfg)
    uname = target_username.strip().lower()
    users = _load_json_dict(cfg.users_file)
    if uname not in users:
        raise KeyError("User account not found.")
    if uname == admin.username and not active:
        raise ValueError("Administrators cannot deactivate their own active account.")
    users[uname]["active"] = bool(active)
    if active:
        users[uname]["failed_attempts"] = 0
        users[uname]["locked_until_utc"] = None
    _save_json_dict(cfg.users_file, users)
    # Revoke active sessions if deactivated
    if not active:
        _revoke_user_sessions(users[uname]["user_id"], cfg)
    log_security_event(
        "USER_STATUS_CHANGED", actor=admin.username, role=admin.role,
        resource_id=users[uname]["user_id"],
        details={"target_username": uname, "active": bool(active)}, config=cfg,
    )
    return {"username": uname, "active": bool(active)}


def set_user_role(
    actor_session: SessionContext,
    target_username: str,
    new_role: str,
    config: Optional[SecurityConfig] = None,
) -> Dict[str, Any]:
    """Admin-only role update."""
    cfg = config or get_security_config()
    admin = require_permission(actor_session, "manage_users", config=cfg)
    if new_role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{new_role}'.")
    uname = target_username.strip().lower()
    users = _load_json_dict(cfg.users_file)
    if uname not in users:
        raise KeyError("User account not found.")
    if uname == admin.username and new_role != ROLE_ADMIN:
        raise ValueError("Administrators cannot demote their own active account.")
    users[uname]["role"] = new_role
    _save_json_dict(cfg.users_file, users)
    _revoke_user_sessions(users[uname]["user_id"], cfg)
    log_security_event(
        "USER_ROLE_CHANGED", actor=admin.username, role=admin.role,
        resource_id=users[uname]["user_id"],
        details={"target_username": uname, "new_role": new_role}, config=cfg,
    )
    return {"username": uname, "role": new_role}


def _revoke_user_sessions(user_id: str, cfg: SecurityConfig) -> None:
    sessions = _load_json_dict(cfg.sessions_file)
    filtered = {tok_h: rec for tok_h, rec in sessions.items() if rec.get("user_id") != user_id}
    _save_json_dict(cfg.sessions_file, filtered)


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def authenticate_user(
    username: str,
    password: str,
    config: Optional[SecurityConfig] = None,
) -> SessionContext:
    """
    Authenticate a user with constant-time scrypt verification and rate-limiting lockout.
    Issues a server-side session token (stored ONLY as SHA-256 digest on disk).
    """
    cfg = config or get_security_config()
    cfg.ensure_directories()
    uname = str(username).strip().lower()
    users = _load_json_dict(cfg.users_file)
    now = _utc_now()

    user = users.get(uname)
    if user is None:
        # Constant-work mitigation against timing enumeration
        hash_password("dummy_timing_pad_123!")
        log_security_event("LOGIN_FAILED", actor=uname or "empty", role="none", status="denied",
                           details={"reason": "invalid_credentials"}, config=cfg)
        raise PermissionError("Invalid username or password.")

    if not user.get("active", True):
        log_security_event("LOGIN_FAILED", actor=uname, role=user.get("role", "none"), status="denied",
                           details={"reason": "account_disabled"}, config=cfg)
        raise PermissionError("Account is disabled. Contact an administrator.")

    locked_until = user.get("locked_until_utc")
    if locked_until and _parse_iso(locked_until) > now:
        log_security_event("LOGIN_LOCKED", actor=uname, role=user.get("role", "none"), status="denied",
                           details={"reason": "temporary_lockout"}, config=cfg)
        raise PermissionError("Account temporarily locked due to repeated failed attempts. Try again later.")

    if not verify_password(password, user["password_hash"]):
        fails = int(user.get("failed_attempts", 0)) + 1
        user["failed_attempts"] = fails
        if fails >= cfg.max_failed_logins:
            user["locked_until_utc"] = _iso(now + timedelta(minutes=cfg.lockout_minutes))
            log_security_event("LOGIN_LOCKED", actor=uname, role=user.get("role", "none"), status="denied",
                               details={"failed_attempts": fails}, config=cfg)
        else:
            log_security_event("LOGIN_FAILED", actor=uname, role=user.get("role", "none"), status="denied",
                               details={"failed_attempts": fails}, config=cfg)
        users[uname] = user
        _save_json_dict(cfg.users_file, users)
        raise PermissionError("Invalid username or password.")

    # Reset failed attempts on success
    user["failed_attempts"] = 0
    user["locked_until_utc"] = None
    users[uname] = user
    _save_json_dict(cfg.users_file, users)

    # Create cryptographically random session token; persist only its SHA-256 hash
    token = secrets.token_urlsafe(32)
    tok_hash = _hash_token(token)
    sessions = _load_json_dict(cfg.sessions_file)
    # Prune stale sessions on login
    sessions = {
        k: v for k, v in sessions.items()
        if (_utc_now() - _parse_iso(v["created_at_utc"])) < timedelta(hours=cfg.session_absolute_timeout_hours)
    }
    now_iso = _iso(now)
    sessions[tok_hash] = {
        "user_id": user["user_id"],
        "username": uname,
        "role": user["role"],
        "created_at_utc": now_iso,
        "last_active_utc": now_iso,
    }
    _save_json_dict(cfg.sessions_file, sessions)

    log_security_event("LOGIN_SUCCESS", actor=uname, role=user["role"], resource_id=user["user_id"], config=cfg)
    return SessionContext(
        token=token,
        user_id=user["user_id"],
        username=uname,
        role=user["role"],
        created_at_utc=now_iso,
        last_active_utc=now_iso,
    )


def validate_session(
    token: str,
    config: Optional[SecurityConfig] = None,
) -> Optional[SessionContext]:
    """Validate a session token against server-side expiry limits and refresh idle timestamp."""
    if not token:
        return None
    cfg = config or get_security_config()
    tok_hash = _hash_token(token)
    sessions = _load_json_dict(cfg.sessions_file)
    rec = sessions.get(tok_hash)
    if rec is None:
        return None

    now = _utc_now()
    created = _parse_iso(rec["created_at_utc"])
    last_active = _parse_iso(rec["last_active_utc"])

    if (now - created) > timedelta(hours=cfg.session_absolute_timeout_hours) or (
        now - last_active
    ) > timedelta(minutes=cfg.session_idle_timeout_min):
        sessions.pop(tok_hash, None)
        _save_json_dict(cfg.sessions_file, sessions)
        return None

    # Verify user still exists & is active
    users = _load_json_dict(cfg.users_file)
    u = users.get(rec["username"])
    if u is None or not u.get("active", True):
        sessions.pop(tok_hash, None)
        _save_json_dict(cfg.sessions_file, sessions)
        return None

    now_iso = _iso(now)
    rec["last_active_utc"] = now_iso
    rec["role"] = u["role"]
    sessions[tok_hash] = rec
    _save_json_dict(cfg.sessions_file, sessions)

    return SessionContext(
        token=token,
        user_id=rec["user_id"],
        username=rec["username"],
        role=rec["role"],
        created_at_utc=rec["created_at_utc"],
        last_active_utc=now_iso,
    )


def logout_session(
    session: Optional[SessionContext],
    config: Optional[SecurityConfig] = None,
) -> None:
    """Revoke and remove a server-side session token."""
    if session is None:
        return
    cfg = config or get_security_config()
    tok_hash = _hash_token(session.token)
    sessions = _load_json_dict(cfg.sessions_file)
    if tok_hash in sessions:
        sessions.pop(tok_hash, None)
        _save_json_dict(cfg.sessions_file, sessions)
    log_security_event("LOGOUT", actor=session.username, role=session.role, resource_id=session.user_id, config=cfg)
