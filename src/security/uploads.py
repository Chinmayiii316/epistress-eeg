"""
Hardened, encrypted, per-user isolated EEG file upload vault.
Eliminates all high-severity file-upload findings from the security audit:
- NEVER uses uploaded_file.name directly as a filesystem path.
- Server-side UUID filenames inside per-user isolated directories.
- Extension allowlist + actual file content validation (magic bytes, CSV text check, PII check).
- Strict upload size cap.
- Immediate AES-256-GCM encryption at rest with AAD bound to user_id & file_uuid (fails closed).
- In-memory decryption only — never leaves plaintext uploads on disk.
- Automatic TTL retention cleanup + sanitized error messages (no raw server paths leaked).
"""

from __future__ import annotations
import io
import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.security.audit_log import log_security_event
from src.security.auth import SessionContext, require_permission
from src.security.config import SecurityConfig, get_security_config
from src.security.crypto import decrypt_bytes, decrypt_json, encrypt_bytes, encrypt_json
from src.security.pseudonymizer import reject_direct_identifiers_in_df

INDEX_AAD = b"epistress:uploads_index:v1"
_DISALLOWED_EXT_RE = re.compile(r"\.(exe|dll|bat|cmd|ps1|sh|py|js|vbs|zip|tar|gz|pkl|pickle|joblib|h5)$", re.I)


class UploadValidationError(ValueError):
    """Sanitized error raised when an uploaded file fails security or format validation."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _file_aad(user_id: str, file_id: str) -> bytes:
    return f"epistress:upload:{user_id}:{file_id}".encode("utf-8")


def _load_index(cfg: SecurityConfig) -> Dict[str, Dict[str, Any]]:
    if not cfg.uploads_index_file.exists():
        return {}
    return decrypt_json(cfg.uploads_index_file.read_bytes(), aad=INDEX_AAD, config=cfg)


def _save_index(cfg: SecurityConfig, index: Dict[str, Dict[str, Any]]) -> None:
    cfg.ensure_directories()
    envelope = encrypt_json(index, aad=INDEX_AAD, config=cfg)
    tmp = cfg.uploads_index_file.with_suffix(".tmp")
    tmp.write_bytes(envelope)
    tmp.replace(cfg.uploads_index_file)


def _validate_filename_and_extension(original_name: str, allowed_extensions: Tuple[str, ...]) -> str:
    """Reject path separators, double dangerous extensions, and disallowed extensions."""
    if not original_name or "\x00" in original_name:
        raise UploadValidationError("Invalid upload filename.")
    # Always inspect basename only (defensive; never used as storage path anyway!)
    base = Path(original_name.replace("\\", "/")).name
    if base in ("", ".", ".."):
        raise UploadValidationError("Invalid upload filename.")
    ext = Path(base).suffix.lower()
    if ext not in [e.lower() for e in allowed_extensions]:
        raise UploadValidationError(f"Unsupported file format. Permitted: {', '.join(allowed_extensions)}.")
    # Reject dangerous double-extensions like foo.exe.csv
    stem = Path(base).stem
    if _DISALLOWED_EXT_RE.search(stem):
        raise UploadValidationError("Suspicious double file extension rejected.")
    return ext


def _validate_content_bytes(raw_bytes: bytes, ext: str, max_bytes: int) -> None:
    """Validate file size and actual file content signature (not just extension)."""
    if not raw_bytes or len(raw_bytes) == 0:
        raise UploadValidationError("Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        limit_mb = max_bytes // (1024 * 1024)
        raise UploadValidationError(f"Uploaded file exceeds the {limit_mb} MB safety limit.")

    if ext == ".csv":
        # Reject binary executables/archives disguised as CSV
        if b"\x00" in raw_bytes[:4096]:
            raise UploadValidationError("CSV validation failed: unexpected binary content detected.")
        if raw_bytes[:2] in (b"MZ", b"PK") or raw_bytes[:4] == b"\x7fELF":
            raise UploadValidationError("CSV validation failed: invalid file signature.")
        # Quick structural parse & direct PII column check (bounded preview)
        try:
            text_head = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise UploadValidationError("CSV validation failed: file must be valid UTF-8 text.") from exc
        try:
            preview_df = pd.read_csv(io.StringIO(text_head), nrows=50)
        except Exception as exc:
            raise UploadValidationError("CSV validation failed: malformed CSV structure.") from exc
        if preview_df.shape[1] < 4:
            raise UploadValidationError("CSV validation failed: expected at least 4 EEG channel columns.")
        # Block direct patient identifiers from entering pipeline
        reject_direct_identifiers_in_df(preview_df)

    elif ext == ".mat":
        # MATLAB v5/v7 files start with ASCII 'MATLAB '; HDF5/v7.3 starts with '\x89HDF\r\n\x1a\n'
        header = raw_bytes[:16]
        if not (header.startswith(b"MATLAB ") or header.startswith(b"\x89HDF\r\n\x1a\n")):
            raise UploadValidationError("MAT validation failed: unrecognized MATLAB file header.")
        if header.startswith(b"MZ") or header.startswith(b"PK"):
            raise UploadValidationError("MAT validation failed: invalid file signature.")
    else:
        raise UploadValidationError("Unsupported upload format.")


def store_encrypted_upload(
    session: SessionContext,
    raw_bytes: bytes,
    original_filename: str,
    allowed_extensions: Tuple[str, ...] = (".csv", ".mat"),
    purpose: str = "eeg_analysis",
    participant_uuid: Optional[str] = None,
    config: Optional[SecurityConfig] = None,
) -> Dict[str, Any]:
    """
    Validate, assign a server-side UUID filename, encrypt with AES-256-GCM, and store
    in the authenticated user's isolated vault directory. Fails closed on encryption failure.
    """
    cfg = config or get_security_config()
    live = require_permission(session, "upload_eeg", config=cfg)

    try:
        ext = _validate_filename_and_extension(original_filename, allowed_extensions)
        _validate_content_bytes(raw_bytes, ext, cfg.max_upload_bytes)
    except (UploadValidationError, ValueError) as exc:
        log_security_event(
            "UPLOAD_REJECTED", actor=live.username, role=live.role, status="rejected",
            details={"reason": str(exc)[:180], "purpose": purpose}, config=cfg,
        )
        raise UploadValidationError(str(exc)) from exc

    # Encrypt BEFORE touching disk (fail closed — never write plaintext!)
    file_id = str(uuid.uuid4())
    aad = _file_aad(live.user_id, file_id)
    envelope = encrypt_bytes(raw_bytes, aad=aad, config=cfg)

    user_vault = cfg.uploads_dir / live.user_id
    user_vault.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(user_vault, 0o700)
    except OSError:
        pass

    dest = user_vault / f"{file_id}.enc"
    dest.write_bytes(envelope)
    try:
        os.chmod(dest, 0o600)
    except OSError:
        pass

    now = _utc_now()
    expires = now + timedelta(hours=cfg.upload_retention_hours)
    # Never store full client filesystem paths; keep extension + sanitized display tag only
    safe_tag = f"upload_{file_id[:8]}{ext}"
    meta = {
        "file_id": file_id,
        "owner_user_id": live.user_id,
        "extension": ext,
        "size_bytes": len(raw_bytes),
        "display_tag": safe_tag,
        "purpose": str(purpose)[:60],
        "participant_uuid": participant_uuid,
        "uploaded_at_utc": now.isoformat(),
        "expires_at_utc": expires.isoformat(),
        "relative_blob": f"{live.user_id}/{file_id}.enc",
    }

    index = _load_index(cfg)
    index[file_id] = meta
    _save_index(cfg, index)

    log_security_event(
        "UPLOAD_ACCEPTED", actor=live.username, role=live.role, resource_id=file_id,
        details={"ext": ext, "size_bytes": len(raw_bytes), "purpose": meta["purpose"]}, config=cfg,
    )
    return meta


def load_encrypted_upload_bytes(
    session: SessionContext,
    file_id: str,
    config: Optional[SecurityConfig] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """
    Decrypt an authorized uploaded EEG file into memory ONLY (no plaintext file written to disk).
    Enforces owner-or-Administrator access and retention expiry on the backend.
    """
    cfg = config or get_security_config()
    live = require_permission(session, "run_eeg_analysis", config=cfg)

    index = _load_index(cfg)
    meta = index.get(file_id)
    if meta is None:
        raise FileNotFoundError("Encrypted upload record not found.")

    if live.role != "administrator" and meta["owner_user_id"] != live.user_id:
        log_security_event(
            "ACCESS_DENIED", actor=live.username, role=live.role, status="denied",
            resource_id=file_id, details={"reason": "cross_user_upload_access"}, config=cfg,
        )
        raise PermissionError("Not authorized to access this uploaded recording.")

    if datetime.fromisoformat(meta["expires_at_utc"]) <= _utc_now():
        delete_upload_record(session, file_id, config=cfg)
        raise FileNotFoundError("Uploaded recording has expired under retention policy and was removed.")

    blob_path = (cfg.uploads_dir / meta["relative_blob"]).resolve()
    try:
        blob_path.relative_to(cfg.uploads_dir.resolve())
    except ValueError as exc:
        raise PermissionError("Invalid storage reference.") from exc
    if not blob_path.exists():
        raise FileNotFoundError("Encrypted upload payload is missing.")

    aad = _file_aad(meta["owner_user_id"], file_id)
    plaintext = decrypt_bytes(blob_path.read_bytes(), aad=aad, config=cfg)

    log_security_event(
        "UPLOAD_DECRYPTED", actor=live.username, role=live.role, resource_id=file_id,
        details={"purpose": meta.get("purpose")}, config=cfg,
    )
    return plaintext, meta


def list_user_uploads(
    session: SessionContext,
    config: Optional[SecurityConfig] = None,
) -> List[Dict[str, Any]]:
    """List encrypted upload metadata (Admin sees all; Researcher sees only own)."""
    cfg = config or get_security_config()
    live = require_permission(session, "upload_eeg", config=cfg)
    index = _load_index(cfg)
    out = []
    for meta in index.values():
        if live.role == "administrator" or meta["owner_user_id"] == live.user_id:
            out.append({
                "file_id": meta["file_id"],
                "display_tag": meta["display_tag"],
                "extension": meta["extension"],
                "size_bytes": meta["size_bytes"],
                "purpose": meta["purpose"],
                "uploaded_at_utc": meta["uploaded_at_utc"],
                "expires_at_utc": meta["expires_at_utc"],
            })
    return sorted(out, key=lambda r: r["uploaded_at_utc"], reverse=True)


def delete_upload_record(
    session: SessionContext,
    file_id: str,
    config: Optional[SecurityConfig] = None,
) -> bool:
    """Delete an encrypted upload (owner or Administrator)."""
    cfg = config or get_security_config()
    live = require_permission(session, "upload_eeg", config=cfg)
    index = _load_index(cfg)
    meta = index.get(file_id)
    if meta is None:
        return False
    if live.role != "administrator" and meta["owner_user_id"] != live.user_id:
        raise PermissionError("Not authorized to delete this upload.")

    blob_path = (cfg.uploads_dir / meta["relative_blob"]).resolve()
    try:
        blob_path.relative_to(cfg.uploads_dir.resolve())
        if blob_path.exists():
            blob_path.unlink()
    except (ValueError, OSError):
        pass

    index.pop(file_id, None)
    _save_index(cfg, index)
    log_security_event("UPLOAD_DELETED", actor=live.username, role=live.role, resource_id=file_id, config=cfg)
    return True


def purge_uploads_for_participant(
    participant_uuid: str,
    config: Optional[SecurityConfig] = None,
) -> int:
    """Internal helper invoked by Admin-authorized participant deletion."""
    cfg = config or get_security_config()
    if not cfg.uploads_index_file.exists():
        return 0
    index = _load_index(cfg)
    to_remove = [fid for fid, m in index.items() if m.get("participant_uuid") == participant_uuid]
    removed = 0
    for fid in to_remove:
        blob_path = (cfg.uploads_dir / index[fid]["relative_blob"]).resolve()
        try:
            blob_path.relative_to(cfg.uploads_dir.resolve())
            if blob_path.exists():
                blob_path.unlink()
        except (ValueError, OSError):
            pass
        index.pop(fid, None)
        removed += 1
    if removed:
        _save_index(cfg, index)
    return removed


def cleanup_expired_uploads(
    session: Optional[SessionContext] = None,
    config: Optional[SecurityConfig] = None,
) -> int:
    """Delete all encrypted upload blobs past their retention deadline."""
    cfg = config or get_security_config()
    if session is not None:
        live = require_permission(session, "manage_retention", config=cfg)
        actor, role = live.username, live.role
    else:
        actor, role = "system", "system"

    if not cfg.uploads_index_file.exists():
        return 0
    index = _load_index(cfg)
    now = _utc_now()
    expired_ids = [
        fid for fid, m in index.items()
        if datetime.fromisoformat(m["expires_at_utc"]) <= now
    ]
    removed = 0
    for fid in expired_ids:
        blob_path = (cfg.uploads_dir / index[fid]["relative_blob"]).resolve()
        try:
            blob_path.relative_to(cfg.uploads_dir.resolve())
            if blob_path.exists():
                blob_path.unlink()
        except (ValueError, OSError):
            pass
        index.pop(fid, None)
        removed += 1
    if removed > 0:
        _save_index(cfg, index)
        log_security_event(
            "RETENTION_CLEANUP", actor=actor, role=role,
            details={"expired_uploads_removed": removed}, config=cfg,
        )
    return removed
