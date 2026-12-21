"""
Authenticated encryption at rest (AES-256-GCM) and SHA-256 integrity hashing.

IMPORTANT DISTINCTIONS:
- AES-256-GCM provides confidentiality AND integrity (authenticated encryption) for stored
  participant metadata and uploaded EEG files.
- SHA-256 hashing verifies file INTEGRITY only — it is NOT encryption.
- Encryption at rest does NOT replace HTTPS/TLS transport encryption.
- This module NEVER falls back silently to plaintext storage if a key is missing or invalid.
- Encryption keys are NEVER logged.
"""

from __future__ import annotations
import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from src.security.config import SecurityConfig, get_security_config

ENVELOPE_MAGIC = b"EPSE\x01"  # EPIStress Encrypted envelope v1
NONCE_SIZE = 12  # 96-bit GCM nonce
KEY_SIZE = 32    # 256-bit AES key


class EncryptionKeyError(RuntimeError):
    """Raised when the encryption key is missing, unreadable, or malformed."""


def generate_encryption_key() -> str:
    """Generate a cryptographically random 256-bit AES key encoded as URL-safe base64."""
    raw = os.urandom(KEY_SIZE)
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _decode_key(key_b64: str) -> bytes:
    """Decode and validate a base64-encoded 32-byte AES-256 key."""
    try:
        raw = base64.urlsafe_b64decode(key_b64.strip().encode("ascii"))
    except Exception as exc:
        raise EncryptionKeyError("Encryption key is not valid base64.") from exc
    if len(raw) != KEY_SIZE:
        raise EncryptionKeyError(f"Encryption key must be exactly {KEY_SIZE} bytes (256-bit).")
    return raw


def initialize_external_key_file(key_file: Optional[Path] = None, overwrite: bool = False) -> Path:
    """
    Create a protected external master key file outside the source repository.
    Refuses to overwrite an existing key unless explicitly requested.
    """
    cfg = get_security_config()
    target = Path(key_file) if key_file else cfg.external_key_file

    # Prevent accidentally writing keys inside the repository source tree
    try:
        target.resolve().relative_to(cfg.project_root.resolve())
        raise EncryptionKeyError(
            "Refusing to store encryption master key inside the project repository. "
            "Use an external protected path or the EPISTRESS_ENCRYPTION_KEY environment variable."
        )
    except ValueError:
        pass

    if target.exists() and not overwrite:
        raise FileExistsError("Master key file already exists; refusing to overwrite.")

    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, 0o700)
    except OSError:
        pass

    key_b64 = generate_encryption_key()
    target.write_text(key_b64, encoding="ascii")
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    return target


def load_encryption_key(config: Optional[SecurityConfig] = None) -> bytes:
    """
    Load the 256-bit master key from:
      1. Environment variable EPISTRESS_ENCRYPTION_KEY (preferred in deployment), OR
      2. Protected external key file outside the repository (EPISTRESS_KEY_FILE or ~/.epistress_eeg/master.key).

    Fails closed by raising EncryptionKeyError if unavailable. Never falls back to plaintext.
    """
    cfg = config or get_security_config()
    env_val = os.environ.get(cfg.encryption_key_env, "").strip()
    if env_val:
        return _decode_key(env_val)

    key_path = cfg.external_key_file
    if key_path.exists():
        # Safety check: refuse key files located inside the source repository
        try:
            key_path.resolve().relative_to(cfg.project_root.resolve())
            raise EncryptionKeyError(
                "Key file located inside source repository is disallowed. Move it outside the repo."
            )
        except ValueError:
            pass
        content = key_path.read_text(encoding="ascii").strip()
        return _decode_key(content)

    raise EncryptionKeyError(
        "No encryption key configured. Set EPISTRESS_ENCRYPTION_KEY or run "
        "'python scripts/security_init.py' to initialize a protected external key file."
    )


def encrypt_bytes(
    plaintext: bytes,
    aad: Optional[bytes] = None,
    key: Optional[bytes] = None,
    config: Optional[SecurityConfig] = None,
) -> bytes:
    """
    Encrypt bytes using AES-256-GCM with a fresh random 96-bit nonce.
    Envelope format: [5-byte magic][12-byte nonce][ciphertext + 16-byte GCM tag].
    """
    if not isinstance(plaintext, (bytes, bytearray)):
        raise TypeError("plaintext must be bytes.")
    raw_key = key if key is not None else load_encryption_key(config)
    if len(raw_key) != KEY_SIZE:
        raise EncryptionKeyError("Invalid AES-256 key length.")

    nonce = os.urandom(NONCE_SIZE)
    aesgcm = AESGCM(raw_key)
    ct = aesgcm.encrypt(nonce, bytes(plaintext), aad)
    return ENVELOPE_MAGIC + nonce + ct


def decrypt_bytes(
    envelope: bytes,
    aad: Optional[bytes] = None,
    key: Optional[bytes] = None,
    config: Optional[SecurityConfig] = None,
) -> bytes:
    """
    Decrypt and authenticate an AES-256-GCM envelope.
    Raises ValueError on malformed envelopes or failed authentication tag verification.
    """
    if not isinstance(envelope, (bytes, bytearray)):
        raise TypeError("envelope must be bytes.")
    data = bytes(envelope)
    min_len = len(ENVELOPE_MAGIC) + NONCE_SIZE + 16
    if len(data) < min_len or not data.startswith(ENVELOPE_MAGIC):
        raise ValueError("Invalid or corrupted encrypted data envelope.")

    nonce_start = len(ENVELOPE_MAGIC)
    nonce = data[nonce_start:nonce_start + NONCE_SIZE]
    ct = data[nonce_start + NONCE_SIZE:]
    raw_key = key if key is not None else load_encryption_key(config)
    aesgcm = AESGCM(raw_key)
    try:
        return aesgcm.decrypt(nonce, ct, aad)
    except Exception as exc:
        raise ValueError("Decryption failed: authentication tag mismatch or wrong key.") from exc


def encrypt_json(
    payload: Any,
    aad: Optional[bytes] = None,
    key: Optional[bytes] = None,
    config: Optional[SecurityConfig] = None,
) -> bytes:
    """Serialize JSON and encrypt with AES-256-GCM."""
    raw = json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
    return encrypt_bytes(raw, aad=aad, key=key, config=config)


def decrypt_json(
    envelope: bytes,
    aad: Optional[bytes] = None,
    key: Optional[bytes] = None,
    config: Optional[SecurityConfig] = None,
) -> Any:
    """Decrypt an AES-256-GCM envelope and parse UTF-8 JSON."""
    raw = decrypt_bytes(envelope, aad=aad, key=key, config=config)
    return json.loads(raw.decode("utf-8"))


def compute_sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of bytes (integrity check only, NOT encryption)."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest of a file (integrity check only, NOT encryption)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
