"""
Encrypted Consent & Participant Identity Governance Registry.
Separates identity/consent metadata from EEG signals and ML feature matrices.
All records are encrypted at rest with AES-256-GCM (AAD-bound to registry domain).

IMPORTANT:
- Demonstration records use SYNTHETIC participants only.
- Existing public datasets (EPIStress, Mendeley GAD-7) do NOT imply consent to collect
  or process new clinical patient data.
- Supports consent grant, status/timestamp tracking, withdrawal (immediately blocking
  further processing), and authorized deletion (purging identity metadata & encrypted uploads).
"""

from __future__ import annotations
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.security.audit_log import log_security_event
from src.security.auth import SessionContext, require_permission
from src.security.config import SecurityConfig, get_security_config
from src.security.crypto import decrypt_json, encrypt_json
from src.security.pseudonymizer import generate_participant_uuid, generate_pseudonym_code

REGISTRY_AAD = b"epistress:consent_registry:v1"

CONSENT_DISCLOSURE_TEXT: Dict[str, str] = {
    "purpose_of_collection": (
        "Academic research evaluation of wearable/wireless EEG signal processing for "
        "cognitive workload (stress-task) analysis and exploratory trait-anxiety research."
    ),
    "data_types_collected": (
        "Multi-channel EEG time-series (4-ch Muse S or 14-ch Emotiv EPOC+), derived spectral "
        "features, recording metadata, and synthetic cohort label. Direct identifiers "
        "(full names, phone numbers, MRNs, emails, SSNs) are PROHIBITED from entering the ML pipeline."
    ),
    "processing_purpose": (
        "Filtering, epoch segmentation, feature extraction, and inference using preserved "
        "research models. Outputs are strictly non-diagnostic research indicators."
    ),
    "storage_and_retention": (
        "Uploaded EEG files and consent metadata are encrypted at rest using AES-256-GCM. "
        "Temporary uploads expire automatically per retention policy (default: 24 hours)."
    ),
    "access_and_deletion_policy": (
        "Access is restricted via role-based authentication (Administrator / Researcher). "
        "Participants may withdraw consent at any time; Administrators may permanently purge "
        "associated encrypted uploads and identity records upon authorized deletion request."
    ),
    "public_dataset_boundary": (
        "Existing public research datasets (EPIStress, Mendeley GAD-7) are governed by their "
        "original dataset licenses and do NOT provide consent for collecting new patient data."
    ),
    "anonymization_disclaimer": (
        "Pseudonymization replaces direct identifiers with random UUIDs, but raw EEG data is "
        "biometric in nature and cannot be guaranteed to be fully anonymous."
    ),
}


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_registry(cfg: SecurityConfig) -> Dict[str, Dict[str, Any]]:
    if not cfg.consent_registry_file.exists():
        return {}
    envelope = cfg.consent_registry_file.read_bytes()
    return decrypt_json(envelope, aad=REGISTRY_AAD, config=cfg)


def _save_registry(cfg: SecurityConfig, data: Dict[str, Dict[str, Any]]) -> None:
    cfg.ensure_directories()
    envelope = encrypt_json(data, aad=REGISTRY_AAD, config=cfg)
    tmp = cfg.consent_registry_file.with_suffix(".tmp")
    tmp.write_bytes(envelope)
    tmp.replace(cfg.consent_registry_file)


def register_participant_consent(
    session: SessionContext,
    display_label: str,
    consent_granted: bool,
    synthetic_only_confirmed: bool,
    cohort_purpose: str = "cognitive_stress_research_demo",
    retention_days: int = 1,
    notes: str = "",
    config: Optional[SecurityConfig] = None,
) -> Dict[str, Any]:
    """Register a synthetic demonstration participant with explicit consent metadata."""
    cfg = config or get_security_config()
    live = require_permission(session, "manage_consent", config=cfg)

    if not synthetic_only_confirmed:
        raise ValueError("Confirmation required: demonstration registry accepts synthetic participants only.")
    clean_label = str(display_label).strip()
    if not clean_label or len(clean_label) > 80:
        raise ValueError("Participant display label must be 1–80 characters.")

    p_uuid = generate_participant_uuid()
    pseudo_code = generate_pseudonym_code(p_uuid)
    now = _utc_iso()
    status = "GRANTED" if consent_granted else "PENDING"

    record: Dict[str, Any] = {
        "participant_uuid": p_uuid,
        "pseudonym_code": pseudo_code,
        "display_label": clean_label,
        "is_synthetic_demo": True,
        "cohort_purpose": str(cohort_purpose).strip()[:80],
        "consent_status": status,
        "granted_at_utc": now if consent_granted else None,
        "withdrawn_at_utc": None,
        "deleted_at_utc": None,
        "deletion_requested_at_utc": None,
        "retention_days": max(1, min(365, int(retention_days))),
        "registered_by_user_id": live.user_id,
        "disclosure_version": "1.0",
        "notes": str(notes).strip()[:300],
        "history": [
            {"timestamp_utc": now, "action": f"CONSENT_{status}", "actor": live.username}
        ],
    }

    reg = _load_registry(cfg)
    reg[p_uuid] = record
    _save_registry(cfg, reg)

    log_security_event(
        f"CONSENT_{status}", actor=live.username, role=live.role, resource_id=pseudo_code,
        details={"is_synthetic_demo": True, "cohort_purpose": record["cohort_purpose"]}, config=cfg,
    )
    return record


def list_consent_records(
    session: SessionContext,
    include_deleted: bool = False,
    config: Optional[SecurityConfig] = None,
) -> List[Dict[str, Any]]:
    """List encrypted consent records (Researchers see pseudonymized fields only; no raw UUID if unpermitted)."""
    cfg = config or get_security_config()
    live = require_permission(session, "manage_consent", config=cfg)
    reg = _load_registry(cfg)
    out = []
    for rec in reg.values():
        if not include_deleted and rec.get("consent_status") == "DELETED":
            continue
        item = dict(rec)
        # Researchers see only their own registered entries unless Admin
        if live.role != "administrator" and rec.get("registered_by_user_id") != live.user_id:
            continue
        out.append(item)
    return sorted(out, key=lambda r: r["history"][0]["timestamp_utc"] if r.get("history") else "", reverse=True)


def get_consent_record(
    session: SessionContext,
    participant_uuid: str,
    config: Optional[SecurityConfig] = None,
) -> Dict[str, Any]:
    """Retrieve a single consent record with owner-or-admin backend enforcement."""
    cfg = config or get_security_config()
    live = require_permission(session, "manage_consent", config=cfg)
    reg = _load_registry(cfg)
    rec = reg.get(participant_uuid)
    if rec is None:
        raise KeyError("Participant record not found.")
    if live.role != "administrator" and rec.get("registered_by_user_id") != live.user_id:
        log_security_event(
            "ACCESS_DENIED", actor=live.username, role=live.role, status="denied",
            resource_id=rec.get("pseudonym_code"),
            details={"reason": "cross_user_record_access"}, config=cfg,
        )
        raise PermissionError("You are not authorized to access another user's participant record.")
    return rec


def withdraw_consent(
    session: SessionContext,
    participant_uuid: str,
    reason: str = "Participant withdrawal",
    config: Optional[SecurityConfig] = None,
) -> Dict[str, Any]:
    """Withdraw consent and immediately block further data processing for this participant UUID."""
    cfg = config or get_security_config()
    live = require_permission(session, "manage_consent", config=cfg)
    reg = _load_registry(cfg)
    rec = reg.get(participant_uuid)
    if rec is None:
        raise KeyError("Participant record not found.")
    if live.role != "administrator" and rec.get("registered_by_user_id") != live.user_id:
        raise PermissionError("Not authorized to modify this participant record.")
    if rec["consent_status"] == "DELETED":
        raise ValueError("Record has already been deleted.")

    now = _utc_iso()
    rec["consent_status"] = "WITHDRAWN"
    rec["withdrawn_at_utc"] = now
    rec["deletion_requested_at_utc"] = now
    rec.setdefault("history", []).append(
        {"timestamp_utc": now, "action": "CONSENT_WITHDRAWN", "actor": live.username, "reason": str(reason)[:200]}
    )
    reg[participant_uuid] = rec
    _save_registry(cfg, reg)

    log_security_event(
        "CONSENT_WITHDRAWN", actor=live.username, role=live.role, resource_id=rec.get("pseudonym_code"),
        details={"reason": str(reason)[:150]}, config=cfg,
    )
    return rec


def delete_participant_data(
    session: SessionContext,
    participant_uuid: str,
    reason: str = "Authorized data deletion request",
    config: Optional[SecurityConfig] = None,
) -> Dict[str, Any]:
    """
    ADMIN-ONLY permanent purge:
    1. Deletes all encrypted uploads tagged with this participant_uuid.
    2. Purges identity display label & notes from registry, retaining only a minimal non-PII tombstone.
    3. Emits a redacted DATA_DELETED audit event.
    """
    cfg = config or get_security_config()
    admin = require_permission(session, "delete_participant_data", config=cfg)
    reg = _load_registry(cfg)
    rec = reg.get(participant_uuid)
    if rec is None:
        raise KeyError("Participant record not found.")

    # Cascade purge associated encrypted uploads (lazy import avoids circular dep)
    from src.security.uploads import purge_uploads_for_participant
    purged_uploads = purge_uploads_for_participant(participant_uuid, config=cfg)

    now = _utc_iso()
    pseudo_code = rec.get("pseudonym_code")
    rec["display_label"] = "[DELETED]"
    rec["notes"] = ""
    rec["consent_status"] = "DELETED"
    rec["deleted_at_utc"] = now
    rec.setdefault("history", []).append(
        {
            "timestamp_utc": now,
            "action": "DATA_DELETED",
            "actor": admin.username,
            "purged_uploads": purged_uploads,
            "reason": str(reason)[:200],
        }
    )
    reg[participant_uuid] = rec
    _save_registry(cfg, reg)

    log_security_event(
        "DATA_DELETED", actor=admin.username, role=admin.role, resource_id=pseudo_code,
        details={"purged_uploads": purged_uploads, "reason": str(reason)[:150]}, config=cfg,
    )
    return {"pseudonym_code": pseudo_code, "status": "DELETED", "purged_uploads": purged_uploads}


def is_processing_permitted(
    participant_uuid: str,
    config: Optional[SecurityConfig] = None,
) -> bool:
    """Backend check confirming a participant UUID has active GRANTED consent."""
    cfg = config or get_security_config()
    if not cfg.consent_registry_file.exists():
        return False
    reg = _load_registry(cfg)
    rec = reg.get(participant_uuid)
    return bool(rec is not None and rec.get("consent_status") == "GRANTED")
