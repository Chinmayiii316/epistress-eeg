"""
Comprehensive Security, Privacy, Cryptography, RBAC, Upload Vault, Consent,
and Safe Deserialization Test Suite.
Uses isolated temporary directories — NEVER modifies live user data, backup copies,
raw datasets, or the 4 trusted production model artifacts.
"""

from __future__ import annotations
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.security.config import get_security_config
from src.security.crypto import (
    EncryptionKeyError,
    generate_encryption_key,
    load_encryption_key,
    encrypt_bytes,
    decrypt_bytes,
    encrypt_json,
    decrypt_json,
    compute_sha256_file,
)
from src.security.auth import (
    ROLE_ADMIN,
    ROLE_RESEARCHER,
    hash_password,
    verify_password,
    validate_password_strength,
    create_user,
    authenticate_user,
    validate_session,
    logout_session,
    require_permission,
    list_users,
    set_user_active,
    set_user_role,
)
from src.security.pseudonymizer import (
    generate_participant_uuid,
    generate_pseudonym_code,
    detect_direct_identifiers,
    reject_direct_identifiers_in_df,
    mask_participant_id,
)
from src.security.consent import (
    register_participant_consent,
    list_consent_records,
    get_consent_record,
    withdraw_consent,
    delete_participant_data,
    is_processing_permitted,
)
from src.security.uploads import (
    UploadValidationError,
    store_encrypted_upload,
    load_encrypted_upload_bytes,
    delete_upload_record,
    cleanup_expired_uploads,
)
from src.security.integrity import (
    ArtifactIntegrityError,
    verify_model_artifact,
    verify_all_model_artifacts,
    safe_joblib_load,
    safe_numpy_load,
    safe_mat_load,
    validate_path_within_root,
)
from src.security.audit_log import log_security_event, read_audit_events


class TestSecurityAndPrivacy(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="epistress_sec_test_"))
        self.cfg = get_security_config(
            security_dir=self.tmp_dir / "security",
            uploads_dir=self.tmp_dir / "uploads",
            audit_log_file=self.tmp_dir / "logs" / "audit.jsonl",
        )
        # Provide an ephemeral 256-bit key strictly for this test case via env var
        self._orig_key_env = os.environ.get("EPISTRESS_ENCRYPTION_KEY")
        os.environ["EPISTRESS_ENCRYPTION_KEY"] = generate_encryption_key()

    def tearDown(self):
        if self._orig_key_env is None:
            os.environ.pop("EPISTRESS_ENCRYPTION_KEY", None)
        else:
            os.environ["EPISTRESS_ENCRYPTION_KEY"] = self._orig_key_env
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # --- 1. Encryption at Rest (AES-256-GCM) ---
    def test_aes256_gcm_roundtrip_tamper_and_aad(self):
        payload = b"sensitive synthetic EEG payload bytes"
        aad = b"user:1:file:abc"
        env = encrypt_bytes(payload, aad=aad, config=self.cfg)
        self.assertNotIn(b"sensitive", env)
        self.assertEqual(decrypt_bytes(env, aad=aad, config=self.cfg), payload)

        # Wrong AAD must fail
        with self.assertRaises(ValueError):
            decrypt_bytes(env, aad=b"user:2:file:abc", config=self.cfg)

        # Tampered ciphertext must fail authentication tag check
        tampered = bytearray(env)
        tampered[-1] ^= 0xFF
        with self.assertRaises(ValueError):
            decrypt_bytes(bytes(tampered), aad=aad, config=self.cfg)

    def test_encryption_fails_closed_without_key(self):
        os.environ.pop("EPISTRESS_ENCRYPTION_KEY", None)
        # Point external key file to a non-existent temp file
        bad_cfg = get_security_config(
            security_dir=self.tmp_dir / "sec2",
            uploads_dir=self.tmp_dir / "up2",
            audit_log_file=self.tmp_dir / "logs" / "a2.jsonl",
        )
        orig_kf = os.environ.get("EPISTRESS_KEY_FILE")
        os.environ["EPISTRESS_KEY_FILE"] = str(self.tmp_dir / "nonexistent.key")
        try:
            bad_cfg2 = get_security_config(security_dir=self.tmp_dir / "sec2")
            with self.assertRaises(EncryptionKeyError):
                encrypt_bytes(b"never-plaintext", config=bad_cfg2)
        finally:
            if orig_kf is None:
                os.environ.pop("EPISTRESS_KEY_FILE", None)
            else:
                os.environ["EPISTRESS_KEY_FILE"] = orig_kf

    # --- 2. Authentication, Password Hashing & Backend RBAC ---
    def test_scrypt_password_hashing_and_policy(self):
        pw = "Strong!TestPass#2026"
        h = hash_password(pw)
        self.assertTrue(h.startswith("scrypt$"))
        self.assertNotIn(pw, h)
        self.assertTrue(verify_password(pw, h))
        self.assertFalse(verify_password("Wrong!TestPass#2026", h))
        with self.assertRaises(ValueError):
            validate_password_strength("weak123")

    def test_bootstrap_rbac_lockout_and_logout(self):
        admin_pw = "Admin!Strong#2026"
        res_pw = "Resch!Strong#2026"
        create_user("admin1", admin_pw, role=ROLE_ADMIN, bootstrap=True, config=self.cfg)

        # Second bootstrap attempt must be rejected
        with self.assertRaises(PermissionError):
            create_user("rogue", "Rogue!Strong#2026", role=ROLE_ADMIN, bootstrap=True, config=self.cfg)

        admin_ctx = authenticate_user("admin1", admin_pw, config=self.cfg)
        create_user("researcher1", res_pw, role=ROLE_RESEARCHER, actor_session=admin_ctx, config=self.cfg)
        res_ctx = authenticate_user("researcher1", res_pw, config=self.cfg)

        # Verify no plaintext passwords stored in users.json
        raw_users_txt = self.cfg.users_file.read_text(encoding="utf-8")
        self.assertNotIn(admin_pw, raw_users_txt)
        self.assertNotIn(res_pw, raw_users_txt)

        # Backend RBAC: researcher MUST NOT access admin operations
        with self.assertRaises(PermissionError):
            require_permission(res_ctx, "manage_users", config=self.cfg)
        with self.assertRaises(PermissionError):
            list_users(res_ctx, config=self.cfg)
        with self.assertRaises(PermissionError):
            require_permission(res_ctx, "delete_participant_data", config=self.cfg)

        # Admin succeeds
        self.assertEqual(len(list_users(admin_ctx, config=self.cfg)), 2)

        # Logout revokes session
        logout_session(res_ctx, config=self.cfg)
        self.assertIsNone(validate_session(res_ctx.token, config=self.cfg))

        # Rate-limiting lockout after 5 failures
        for _ in range(5):
            with self.assertRaises(PermissionError):
                authenticate_user("researcher1", "WrongPassword!99", config=self.cfg)
        with self.assertRaises(PermissionError) as ctx_err:
            authenticate_user("researcher1", res_pw, config=self.cfg)
        self.assertIn("locked", str(ctx_err.exception).lower())

    # --- 3. Pseudonymization & Direct PII Firewall ---
    def test_pseudonymization_and_pii_rejection(self):
        u1 = generate_participant_uuid()
        u2 = generate_participant_uuid()
        self.assertNotEqual(u1, u2)
        self.assertTrue(generate_pseudonym_code(u1).startswith("SUBJ-"))

        # Researcher sees masked cohort ID; Admin sees original
        masked = mask_participant_id("ES140", viewer_role=ROLE_RESEARCHER)
        self.assertTrue(masked.startswith("PSEUDO-"))
        self.assertNotIn("ES140", masked)
        self.assertEqual(mask_participant_id("ES140", viewer_role=ROLE_ADMIN), "ES140")

        # Direct PII column rejected
        df_pii = pd.DataFrame({
            "patient_name": ["Alice Smith"],
            "RAW_AF7": [1.0], "RAW_AF8": [2.0], "RAW_TP9": [3.0], "RAW_TP10": [4.0],
        })
        with self.assertRaises(ValueError):
            reject_direct_identifiers_in_df(df_pii)

        # Phone/email regex value rejected even in innocuous column
        df_phone = pd.DataFrame({
            "note": ["Call 555-123-4567"],
            "RAW_AF7": [1.0], "RAW_AF8": [2.0], "RAW_TP9": [3.0], "RAW_TP10": [4.0],
        })
        with self.assertRaises(ValueError):
            reject_direct_identifiers_in_df(df_phone)

    # --- 4. Encrypted Consent Lifecycle ---
    def test_consent_grant_withdraw_and_admin_purge(self):
        create_user("adm", "Admin!Strong#2026", role=ROLE_ADMIN, bootstrap=True, config=self.cfg)
        adm = authenticate_user("adm", "Admin!Strong#2026", config=self.cfg)
        create_user("res", "Resch!Strong#2026", role=ROLE_RESEARCHER, actor_session=adm, config=self.cfg)
        res = authenticate_user("res", "Resch!Strong#2026", config=self.cfg)

        # Must confirm synthetic only
        with self.assertRaises(ValueError):
            register_participant_consent(res, "Synth-1", True, synthetic_only_confirmed=False, config=self.cfg)

        rec = register_participant_consent(res, "Synth-Demo-A", True, synthetic_only_confirmed=True, config=self.cfg)
        p_uuid = rec["participant_uuid"]
        self.assertTrue(is_processing_permitted(p_uuid, config=self.cfg))

        # Encrypted at rest: label MUST NOT appear in plaintext on disk
        raw_reg = self.cfg.consent_registry_file.read_bytes()
        self.assertNotIn(b"Synth-Demo-A", raw_reg)

        # Attach encrypted upload to this participant
        csv_bytes = b"RAW_AF7,RAW_AF8,RAW_TP9,RAW_TP10\n1.0,2.0,3.0,4.0\n"
        meta = store_encrypted_upload(
            res, csv_bytes, "demo.csv", allowed_extensions=(".csv",),
            participant_uuid=p_uuid, config=self.cfg,
        )

        # Withdraw blocks processing immediately
        withdraw_consent(res, p_uuid, reason="Withdrawn in test", config=self.cfg)
        self.assertFalse(is_processing_permitted(p_uuid, config=self.cfg))

        # Researcher cannot permanently delete
        with self.assertRaises(PermissionError):
            delete_participant_data(res, p_uuid, config=self.cfg)

        # Admin purges identity + cascaded encrypted upload
        del_res = delete_participant_data(adm, p_uuid, reason="Authorized purge", config=self.cfg)
        self.assertEqual(del_res["status"], "DELETED")
        self.assertEqual(del_res["purged_uploads"], 1)
        with self.assertRaises(FileNotFoundError):
            load_encrypted_upload_bytes(adm, meta["file_id"], config=self.cfg)

    # --- 5. Secure File Upload Vault (Path Traversal, Isolation, Content, TTL) ---
    def test_upload_vault_security_and_isolation(self):
        create_user("adm", "Admin!Strong#2026", role=ROLE_ADMIN, bootstrap=True, config=self.cfg)
        adm = authenticate_user("adm", "Admin!Strong#2026", config=self.cfg)
        create_user("res1", "Resch1!Strong#2026", role=ROLE_RESEARCHER, actor_session=adm, config=self.cfg)
        create_user("res2", "Resch2!Strong#2026", role=ROLE_RESEARCHER, actor_session=adm, config=self.cfg)
        r1 = authenticate_user("res1", "Resch1!Strong#2026", config=self.cfg)
        r2 = authenticate_user("res2", "Resch2!Strong#2026", config=self.cfg)

        csv_bytes = b"RAW_AF7,RAW_AF8,RAW_TP9,RAW_TP10\n1.5,2.5,3.5,4.5\n"

        # Path traversal filename must NEVER create a file outside vault or use client name
        meta = store_encrypted_upload(
            r1, csv_bytes, "../../evil_override.csv", allowed_extensions=(".csv",), config=self.cfg
        )
        self.assertNotIn("evil_override", meta["relative_blob"])
        self.assertTrue(meta["relative_blob"].endswith(".enc"))
        blob_path = self.cfg.uploads_dir / meta["relative_blob"]
        self.assertTrue(blob_path.exists())
        self.assertNotIn(b"RAW_AF7", blob_path.read_bytes())  # encrypted at rest!

        # Double extension rejected
        with self.assertRaises(UploadValidationError):
            store_encrypted_upload(r1, csv_bytes, "malware.exe.csv", allowed_extensions=(".csv",), config=self.cfg)

        # Binary content masquerading as CSV rejected
        with self.assertRaises(UploadValidationError):
            store_encrypted_upload(r1, b"MZ\x90\x00\x00binary", "fake.csv", allowed_extensions=(".csv",), config=self.cfg)

        # Fake .mat header rejected
        with self.assertRaises(UploadValidationError):
            store_encrypted_upload(r1, b"not a matlab file", "bad.mat", allowed_extensions=(".mat",), config=self.cfg)

        # Cross-user access blocked
        with self.assertRaises(PermissionError):
            load_encrypted_upload_bytes(r2, meta["file_id"], config=self.cfg)

        # Owner can decrypt in memory
        dec, _ = load_encrypted_upload_bytes(r1, meta["file_id"], config=self.cfg)
        self.assertEqual(dec, csv_bytes)

        # PII inside uploaded CSV rejected
        pii_csv = b"full_name,RAW_AF7,RAW_AF8,RAW_TP9,RAW_TP10\nJohn Doe,1,2,3,4\n"
        with self.assertRaises(UploadValidationError):
            store_encrypted_upload(r1, pii_csv, "with_pii.csv", allowed_extensions=(".csv",), config=self.cfg)

        # Delete works
        self.assertTrue(delete_upload_record(r1, meta["file_id"], config=self.cfg))

    # --- 6. Safe Deserialization & SHA-256 Artifact Integrity ---
    def test_model_artifact_manifest_and_fail_closed_tampering(self):
        results = verify_all_model_artifacts()
        self.assertEqual(len(results), 4)
        for r in results:
            self.assertTrue(r["verified"], f"Artifact failed verification: {r}")

        # Tampered artifact copy must FAIL CLOSED before joblib.load runs
        fake_models = self.tmp_dir / "models"
        fake_models.mkdir()
        tampered_file = fake_models / "stress_pipeline.joblib"
        tampered_file.write_bytes(b"tampered payload bytes")
        with self.assertRaises(ArtifactIntegrityError):
            safe_joblib_load(tampered_file)

        # Unlisted artifact must FAIL CLOSED
        unlisted = fake_models / "rogue_model.joblib"
        unlisted.write_bytes(b"unlisted")
        with self.assertRaises(ArtifactIntegrityError):
            safe_joblib_load(unlisted)

    def test_safe_numpy_blocks_object_pickles_and_path_traversal(self):
        # Object array requiring pickle must be rejected
        obj_buf = io.BytesIO()
        np.save(obj_buf, np.array([{"evil": 1}], dtype=object), allow_pickle=True)
        with self.assertRaises(ValueError):
            safe_numpy_load(obj_buf)

        # Numeric array works cleanly
        num_buf = io.BytesIO()
        np.save(num_buf, np.zeros((4, 1024), dtype=np.float64), allow_pickle=False)
        arr = safe_numpy_load(num_buf)
        self.assertEqual(arr.shape, (4, 1024))

        # Path traversal guard
        with self.assertRaises(ValueError):
            validate_path_within_root(self.tmp_dir.parent / "outside.txt", self.tmp_dir)

    # --- 7. Audit Log Redaction ---
    def test_audit_log_redacts_secrets_and_paths(self):
        log_security_event(
            "TEST_EVENT",
            actor="alice",
            role="researcher",
            details={
                "password": "SuperSecretPassword!",
                "api_key": "xyz123",
                "note": r"error at C:\Users\victim\secret\file.csv",
            },
            config=self.cfg,
        )
        events = read_audit_events(limit=10, config=self.cfg)
        self.assertEqual(len(events), 1)
        det = events[0]["details"]
        self.assertEqual(det["password"], "[REDACTED]")
        self.assertEqual(det["api_key"], "[REDACTED]")
        self.assertNotIn("victim", det["note"])
        self.assertIn("[REDACTED_PATH]", det["note"])


if __name__ == "__main__":
    unittest.main()
