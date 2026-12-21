"""
Safe model/data deserialization and SHA-256 artifact integrity verification.

IMPORTANT DISTINCTION:
SHA-256 hash verification detects unauthorized tampering or corruption ONLY when the
trusted manifest file (models/artifact_manifest.json) itself is protected from unauthorized writes.
SHA-256 hashing is NOT encryption.
"""

from __future__ import annotations
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import scipy.io

from src.security.audit_log import log_security_event
from src.security.config import SecurityConfig, get_security_config
from src.security.crypto import compute_sha256_file

TRUSTED_MODEL_FILENAMES = [
    "stress_pipeline.joblib",
    "calibrated_stress_pipeline.joblib",
    "spectral_calibrated_stress_pipeline.joblib",
    "anxiety_pipeline.joblib",
]


class ArtifactIntegrityError(RuntimeError):
    """Raised when a model artifact is unlisted, missing, or fails SHA-256 verification."""


def validate_path_within_root(target_path: Union[str, Path], allowed_root: Union[str, Path]) -> Path:
    """Prevent path traversal by ensuring target_path resolves strictly inside allowed_root."""
    root_res = Path(allowed_root).resolve()
    tgt_res = Path(target_path).resolve()
    try:
        tgt_res.relative_to(root_res)
    except ValueError as exc:
        raise ValueError("Path escapes the permitted storage directory.") from exc
    return tgt_res


def generate_artifact_manifest(config: Optional[SecurityConfig] = None) -> Dict[str, Any]:
    """
    Compute SHA-256 digests and sizes for the 4 preserved trusted model artifacts and
    persist models/artifact_manifest.json. Does NOT modify any .joblib file.
    """
    cfg = config or get_security_config()
    artifacts: Dict[str, Dict[str, Any]] = {}
    for fname in TRUSTED_MODEL_FILENAMES:
        p = cfg.models_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Expected trusted model artifact not found: {fname}")
        artifacts[fname] = {
            "sha256": compute_sha256_file(p),
            "size_bytes": int(p.stat().st_size),
            "algorithm": "SHA-256",
        }

    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "security_note": (
            "SHA-256 hashes verify artifact integrity against unauthorized modification or corruption. "
            "Integrity verification is NOT encryption and relies on protecting this manifest file."
        ),
        "artifacts": artifacts,
    }
    cfg.artifact_manifest_file.parent.mkdir(parents=True, exist_ok=True)
    cfg.artifact_manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_model_artifact(
    model_path: Union[str, Path],
    config: Optional[SecurityConfig] = None,
) -> Dict[str, Any]:
    """
    Fail-closed SHA-256 integrity verification against models/artifact_manifest.json.
    Raises ArtifactIntegrityError if the manifest is missing, artifact is unlisted, size mismatches,
    or SHA-256 digest does not match.
    """
    cfg = config or get_security_config()
    target = Path(model_path).resolve()

    if not target.exists():
        raise FileNotFoundError(f"Model artifact not found: {target.name}")

    if not cfg.artifact_manifest_file.exists():
        log_security_event(
            "ARTIFACT_INTEGRITY_FAILED", status="blocked", resource_id=target.name,
            details={"reason": "manifest_missing"}, config=cfg,
        )
        raise ArtifactIntegrityError(
            "Trusted model artifact manifest is missing. Run 'python scripts/security_init.py' to initialize."
        )

    try:
        manifest = json.loads(cfg.artifact_manifest_file.read_text(encoding="utf-8"))
        entries = manifest.get("artifacts", {})
    except Exception as exc:
        raise ArtifactIntegrityError("Trusted model artifact manifest is unreadable or corrupt.") from exc

    fname = target.name
    if fname not in entries:
        log_security_event(
            "ARTIFACT_INTEGRITY_FAILED", status="blocked", resource_id=fname,
            details={"reason": "unlisted_artifact"}, config=cfg,
        )
        raise ArtifactIntegrityError(f"Refusing to load unlisted serialized model artifact '{fname}'.")

    expected = entries[fname]
    actual_size = int(target.stat().st_size)
    if actual_size != int(expected["size_bytes"]):
        log_security_event(
            "ARTIFACT_INTEGRITY_FAILED", status="blocked", resource_id=fname,
            details={"reason": "size_mismatch"}, config=cfg,
        )
        raise ArtifactIntegrityError(f"Integrity verification failed for '{fname}' (unexpected file size).")

    actual_hash = compute_sha256_file(target)
    if actual_hash != expected["sha256"]:
        log_security_event(
            "ARTIFACT_INTEGRITY_FAILED", status="blocked", resource_id=fname,
            details={"reason": "sha256_mismatch"}, config=cfg,
        )
        raise ArtifactIntegrityError(f"Integrity verification failed for '{fname}' (SHA-256 mismatch).")

    return {"artifact": fname, "sha256": actual_hash, "size_bytes": actual_size, "verified": True}


def verify_all_model_artifacts(config: Optional[SecurityConfig] = None) -> List[Dict[str, Any]]:
    """Verify integrity of all 4 trusted model artifacts for the Admin Security Console."""
    cfg = config or get_security_config()
    results = []
    for fname in TRUSTED_MODEL_FILENAMES:
        p = cfg.models_dir / fname
        try:
            res = verify_model_artifact(p, config=cfg)
            results.append(res)
        except Exception as exc:
            results.append({"artifact": fname, "sha256": None, "size_bytes": None, "verified": False, "error": str(exc)})
    return results


def safe_joblib_load(
    model_path: Union[str, Path],
    config: Optional[SecurityConfig] = None,
) -> Any:
    """
    Safely load a trusted .joblib model artifact ONLY AFTER SHA-256 integrity verification passes.
    Fails closed on any verification error.
    """
    verify_model_artifact(model_path, config=config)
    return joblib.load(model_path)


def safe_numpy_load(source: Union[str, Path, io.BytesIO], max_bytes: int = 50 * 1024 * 1024) -> np.ndarray:
    """Load NumPy .npy data strictly with allow_pickle=False to block arbitrary code execution."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.stat().st_size > max_bytes:
            raise ValueError("NumPy file exceeds maximum permitted size.")
        arr = np.load(p, allow_pickle=False)
    else:
        data = source.getvalue()
        if len(data) > max_bytes:
            raise ValueError("NumPy payload exceeds maximum permitted size.")
        arr = np.load(io.BytesIO(data), allow_pickle=False)

    if not isinstance(arr, np.ndarray) or arr.dtype == object:
        raise ValueError("Unsafe or non-numeric NumPy array rejected.")
    return arr


def safe_mat_load(
    source: Union[str, Path, io.BytesIO],
    max_bytes: int = 50 * 1024 * 1024,
) -> Dict[str, Any]:
    """
    Validate MATLAB v5/v7 header, enforce size limit, and safely load numeric arrays via scipy.io.loadmat.
    """
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.stat().st_size > max_bytes:
            raise ValueError("MAT file exceeds maximum permitted size.")
        with open(p, "rb") as f:
            header = f.read(16)
        if not header.startswith(b"MATLAB "):
            raise ValueError("Invalid MATLAB v5/v7 header.")
        mat = scipy.io.loadmat(p, simplify_cells=False)
    else:
        raw = source.getvalue()
        if len(raw) > max_bytes:
            raise ValueError("MAT payload exceeds maximum permitted size.")
        if not raw[:16].startswith(b"MATLAB "):
            raise ValueError("Invalid MATLAB v5/v7 header.")
        mat = scipy.io.loadmat(io.BytesIO(raw), simplify_cells=False)

    # Filter out object/executable-like metadata surprises; keep numeric ndarrays + safe metadata
    safe_out: Dict[str, Any] = {}
    for k, v in mat.items():
        if k.startswith("__"):
            continue
        if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number):
            safe_out[k] = v
    if not safe_out:
        raise ValueError("MAT file contains no valid numeric EEG arrays.")
    return safe_out
