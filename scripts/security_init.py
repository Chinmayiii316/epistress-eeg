"""
Secure One-Time Bootstrap & Security Initialization CLI.

Performs:
1. Initializes an AES-256-GCM master key OUTSIDE the source repository
   (default: ~/.epistress_eeg/master.key, or instructs how to set EPISTRESS_ENCRYPTION_KEY).
2. Generates/verifies models/artifact_manifest.json with SHA-256 hashes of the
   4 existing trusted .joblib model artifacts (without altering any model file).
3. Interactively creates the initial Administrator account using getpass (NO hardcoded
   passwords or default production credentials).

Usage:
    python scripts/security_init.py
"""

from __future__ import annotations
import getpass
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.security.config import get_security_config
from src.security.crypto import initialize_external_key_file, load_encryption_key, EncryptionKeyError
from src.security.integrity import generate_artifact_manifest, verify_all_model_artifacts
from src.security.auth import users_exist, create_user, ROLE_ADMIN, validate_password_strength


def main() -> None:
    cfg = get_security_config()
    cfg.ensure_directories()
    print("=== EPIStress EEG Security Initialization ===")
    print("Project: Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis\n")

    # 1. Encryption Master Key (external to repo!)
    try:
        load_encryption_key(cfg)
        print("[OK] Encryption key already configured (not displayed or logged).")
    except EncryptionKeyError:
        key_path = initialize_external_key_file(cfg.external_key_file, overwrite=False)
        print(f"[OK] Created external AES-256 master key file at: {key_path}")
        print("     Keep this file protected and backed up separately from the repository.")
        print("     Alternatively, store the key in environment variable EPISTRESS_ENCRYPTION_KEY.")

    # 2. Trusted Model Artifact SHA-256 Manifest
    manifest = generate_artifact_manifest(cfg)
    print(f"\n[OK] Generated trusted SHA-256 manifest for {len(manifest['artifacts'])} model artifacts:")
    for res in verify_all_model_artifacts(cfg):
        status = "VERIFIED" if res["verified"] else "FAILED"
        print(f"     - {res['artifact']}: {status} ({res['size_bytes']} bytes)")

    # 3. Initial Administrator Account (interactive only — ZERO defaults!)
    print("")
    if users_exist(cfg):
        print("[INFO] At least one user account already exists. Skipping bootstrap account creation.")
    else:
        print("Create initial Administrator account (password policy: >=12 chars, upper, lower, digit, symbol).")
        username = input("Administrator username: ").strip()
        while True:
            pw1 = getpass.getpass("Administrator password: ")
            pw2 = getpass.getpass("Confirm password: ")
            if pw1 != pw2:
                print("[ERROR] Passwords do not match. Try again.")
                continue
            try:
                validate_password_strength(pw1)
                break
            except ValueError as exc:
                print(f"[ERROR] {exc}")
        created = create_user(username=username, password=pw1, role=ROLE_ADMIN, bootstrap=True, config=cfg)
        print(f"[OK] Created Administrator account '{created['username']}' ({created['user_id']}).")

    print("\n=== Security Initialization Complete ===")
    print("Note: Local Streamlit runs over HTTP on 127.0.0.1 only (NOT production HTTPS/TLS).")
    print("See docs/SECURITY_AND_PRIVACY.md for reverse-proxy HTTPS deployment guidance.")


if __name__ == "__main__":
    main()
