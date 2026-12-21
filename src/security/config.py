"""
Centralized security configuration.
Reads secrets paths and operational limits strictly from environment variables.
Never stores encryption keys, passwords, or TLS private keys inside source code.
"""

from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_EXTERNAL_KEY_FILE = Path.home() / ".epistress_eeg" / "master.key"


@dataclass(frozen=True)
class SecurityConfig:
    project_root: Path
    security_dir: Path
    users_file: Path
    sessions_file: Path
    consent_registry_file: Path
    uploads_dir: Path
    uploads_index_file: Path
    audit_log_file: Path
    artifact_manifest_file: Path
    models_dir: Path
    external_key_file: Path
    encryption_key_env: str
    max_upload_bytes: int
    upload_retention_hours: int
    session_idle_timeout_min: int
    session_absolute_timeout_hours: int
    max_failed_logins: int
    lockout_minutes: int
    environment: str
    tls_enabled: bool

    def ensure_directories(self) -> None:
        """Create protected security directories with restrictive permissions where supported."""
        for d in (self.security_dir, self.uploads_dir, self.audit_log_file.parent):
            d.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(d, 0o700)
            except OSError:
                pass


def get_security_config(
    security_dir: Path | None = None,
    uploads_dir: Path | None = None,
    audit_log_file: Path | None = None,
) -> SecurityConfig:
    """Resolve current security configuration from environment variables."""
    sec_dir = Path(security_dir) if security_dir else (PROJECT_ROOT / "data" / "security")
    up_dir = Path(uploads_dir) if uploads_dir else (PROJECT_ROOT / "data" / "secure_uploads")
    aud_file = Path(audit_log_file) if audit_log_file else (PROJECT_ROOT / "logs" / "security_audit.jsonl")

    key_file_env = os.environ.get("EPISTRESS_KEY_FILE", "").strip()
    key_file = Path(key_file_env) if key_file_env else DEFAULT_EXTERNAL_KEY_FILE

    max_mb = int(os.environ.get("EPISTRESS_UPLOAD_MAX_MB", "50"))
    retention_hrs = int(os.environ.get("EPISTRESS_UPLOAD_RETENTION_HOURS", "24"))
    idle_min = int(os.environ.get("EPISTRESS_SESSION_TIMEOUT_MIN", "30"))
    abs_hrs = int(os.environ.get("EPISTRESS_SESSION_ABS_HOURS", "8"))
    env_mode = os.environ.get("EPISTRESS_ENV", "local_dev").strip().lower()

    # Only report TLS enabled when explicitly configured with real cert/key paths (not assumed!)
    tls_cert = os.environ.get("EPISTRESS_TLS_CERT", "").strip()
    tls_key = os.environ.get("EPISTRESS_TLS_KEY", "").strip()
    tls_enabled = bool(tls_cert and tls_key and Path(tls_cert).exists() and Path(tls_key).exists())

    return SecurityConfig(
        project_root=PROJECT_ROOT,
        security_dir=sec_dir,
        users_file=sec_dir / "users.json",
        sessions_file=sec_dir / "sessions.json",
        consent_registry_file=sec_dir / "participants.enc",
        uploads_dir=up_dir,
        uploads_index_file=sec_dir / "uploads_index.enc",
        audit_log_file=aud_file,
        artifact_manifest_file=PROJECT_ROOT / "models" / "artifact_manifest.json",
        models_dir=PROJECT_ROOT / "models",
        external_key_file=key_file,
        encryption_key_env="EPISTRESS_ENCRYPTION_KEY",
        max_upload_bytes=max(1, max_mb) * 1024 * 1024,
        upload_retention_hours=max(1, retention_hrs),
        session_idle_timeout_min=max(5, idle_min),
        session_absolute_timeout_hours=max(1, abs_hrs),
        max_failed_logins=5,
        lockout_minutes=5,
        environment=env_mode,
        tls_enabled=tls_enabled,
    )
