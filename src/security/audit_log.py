"""
Append-only security audit logging with automatic redaction and log rotation.
Never records passwords, encryption keys, session tokens, raw EEG values, or direct PII.
"""

from __future__ import annotations
import json
import logging
import re
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.security.config import SecurityConfig, get_security_config

_SENSITIVE_KEY_SUBSTRINGS = (
    "password", "passwd", "secret", "key", "token", "hash", "salt",
    "phone", "email", "mrn", "ssn", "dob", "address", "full_name", "patient_name",
)
_WINDOWS_ABS_PATH_RE = re.compile(r"[A-Za-z]:\\(?:[^\\/:*?\"<>|\r\n]+\\)*[^\\/:*?\"<>|\r\n]*")
_POSIX_HOME_PATH_RE = re.compile(r"/(?:Users|home)/[^/\s]+/[^\s]*")

_LOGGER_CACHE: Dict[str, logging.Logger] = {}


def _sanitize_value(val: Any) -> Any:
    """Redact filesystem paths and truncate oversized strings."""
    if isinstance(val, str):
        s = _WINDOWS_ABS_PATH_RE.sub("[REDACTED_PATH]", val)
        s = _POSIX_HOME_PATH_RE.sub("[REDACTED_PATH]", s)
        return s[:300]
    if isinstance(val, dict):
        return _sanitize_details(val)
    if isinstance(val, (list, tuple)):
        return [_sanitize_value(v) for v in list(val)[:25]]
    if isinstance(val, (int, float, bool)) or val is None:
        return val
    return _sanitize_value(str(val))


def _sanitize_details(details: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not details:
        return {}
    clean: Dict[str, Any] = {}
    for k, v in details.items():
        kl = str(k).lower()
        if any(s in kl for s in _SENSITIVE_KEY_SUBSTRINGS):
            clean[str(k)] = "[REDACTED]"
        else:
            clean[str(k)] = _sanitize_value(v)
    return clean


def _get_audit_logger(log_file: Path) -> logging.Logger:
    key = str(log_file.resolve())
    if key in _LOGGER_CACHE:
        return _LOGGER_CACHE[key]

    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"epistress_security_audit::{key}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = RotatingFileHandler(
            filename=str(log_file),
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)

    _LOGGER_CACHE[key] = logger
    return logger


def log_security_event(
    event_type: str,
    actor: str = "system",
    role: str = "system",
    status: str = "ok",
    resource_id: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    config: Optional[SecurityConfig] = None,
) -> Dict[str, Any]:
    """Emit a structured, redacted JSONL security audit record."""
    cfg = config or get_security_config()
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event_type": str(event_type).upper(),
        "actor": _sanitize_value(actor),
        "role": _sanitize_value(role),
        "status": _sanitize_value(status),
        "resource_id": _sanitize_value(resource_id) if resource_id else None,
        "details": _sanitize_details(details),
    }
    try:
        logger = _get_audit_logger(cfg.audit_log_file)
        logger.info(json.dumps(record, separators=(",", ":")))
    except OSError:
        # Avoid crashing inference on non-writable audit path in isolated environments
        pass
    return record


def read_audit_events(
    limit: int = 200,
    config: Optional[SecurityConfig] = None,
) -> List[Dict[str, Any]]:
    """
    Read the most recent security audit records (newest first).
    Callers MUST enforce Administrator permission via require_permission() before exposing to users.
    """
    cfg = config or get_security_config()
    path = cfg.audit_log_file
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    events: List[Dict[str, Any]] = []
    for line in reversed(lines[-max(1, limit):]):
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events
