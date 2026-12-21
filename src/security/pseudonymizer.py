"""
Patient pseudonymization and direct-identifier (PII) firewall.

IMPORTANT SCIENTIFIC & PRIVACY LIMITATION:
Pseudonymization replaces direct identifiers with random UUID-based codes and separates
identity metadata from EEG signals/features. It does NOT make EEG data fully anonymous:
neural time-series carry biometric characteristics that may allow re-identification
when linked with external information.
"""

from __future__ import annotations
import hashlib
import re
import uuid
from typing import Dict, List
import pandas as pd

from src.security.auth import has_permission

# Column names that indicate direct patient identifiers (NEVER allowed in ML pipeline)
PROHIBITED_PII_COLUMNS = {
    "name", "full_name", "patient_name", "first_name", "last_name", "surname",
    "email", "email_address", "phone", "phone_number", "mobile", "telephone",
    "mrn", "medical_record_number", "patient_mrn", "hospital_id", "nhs_number",
    "ssn", "social_security", "national_id", "aadhaar", "passport",
    "dob", "date_of_birth", "birth_date", "birthday",
    "address", "home_address", "street", "postal_code", "zip_code",
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def generate_participant_uuid() -> str:
    """Generate a random UUIDv4 identifier for a newly registered synthetic/demo participant."""
    return str(uuid.uuid4())


def generate_pseudonym_code(participant_uuid: str | None = None) -> str:
    """Derive a short non-reversible display pseudonym code (e.g., SUBJ-4F9A1C2B)."""
    base = participant_uuid or generate_participant_uuid()
    digest = hashlib.sha256(base.encode("utf-8")).hexdigest()[:8].upper()
    return f"SUBJ-{digest}"


def detect_direct_identifiers(df: pd.DataFrame, max_scan_rows: int = 200) -> Dict[str, List[str]]:
    """
    Scan column names and a bounded sample of string/object columns for direct identifiers
    (names, emails, phone numbers, MRNs, SSNs, DOBs, addresses).
    """
    flagged_columns: List[str] = []
    flagged_values: List[str] = []

    for col in df.columns:
        norm_col = re.sub(r"[^a-z0-9_]", "_", str(col).strip().lower())
        if norm_col in PROHIBITED_PII_COLUMNS or any(
            norm_col.startswith(p + "_") or norm_col.endswith("_" + p)
            for p in ("patient_name", "mrn", "phone", "email", "ssn", "dob")
        ):
            flagged_columns.append(str(col))
            continue

        # Check object/string column content for regex matches
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            sample_vals = df[col].dropna().astype(str).head(max_scan_rows).tolist()
            for v in sample_vals:
                if _EMAIL_RE.search(v) or _PHONE_RE.search(v) or _SSN_RE.search(v):
                    flagged_values.append(str(col))
                    break

    return {
        "prohibited_columns": sorted(set(flagged_columns)),
        "pii_pattern_columns": sorted(set(flagged_values)),
    }


def reject_direct_identifiers_in_df(df: pd.DataFrame) -> None:
    """
    Raise ValueError if a DataFrame destined for EEG processing or ML inference
    contains direct patient identifier columns or PII patterns.
    """
    findings = detect_direct_identifiers(df)
    if findings["prohibited_columns"] or findings["pii_pattern_columns"]:
        parts = []
        if findings["prohibited_columns"]:
            parts.append(f"prohibited identifier column(s): {findings['prohibited_columns']}")
        if findings["pii_pattern_columns"]:
            parts.append(f"PII pattern detected in column(s): {findings['pii_pattern_columns']}")
        raise ValueError(
            "Rejected input containing direct patient identifiers ("
            + "; ".join(parts)
            + "). Remove all names, phone numbers, emails, MRNs, SSNs, DOBs, and addresses before uploading."
        )


def mask_participant_id(raw_id: str, viewer_role: str = "researcher") -> str:
    """
    Mask dataset participant IDs (e.g., ES140 -> PSEUDO-8A12F3) for roles without
    explicit 'view_cohort_identifiers' permission, preserving deterministic grouping
    within the UI without unnecessarily exposing original cohort codes.
    """
    if has_permission(viewer_role, "view_cohort_identifiers"):
        return str(raw_id)
    digest = hashlib.sha256(f"epistress-mask-v1:{raw_id}".encode("utf-8")).hexdigest()[:6].upper()
    return f"PSEUDO-{digest}"
