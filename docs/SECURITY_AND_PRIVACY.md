# Privacy, Cybersecurity & Patient Data Protection Architecture

**Project Title:** Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis

## 1. Security Summary & Honest Scope

This upgrade adds defense-in-depth security controls around the existing preserved research platform without modifying any of the four trained model artifacts, raw datasets, or evaluation reports.

| Control | Implementation | Important Limitation / Distinction |
| :--- | :--- | :--- |
| **Authentication** | Memory-hard `hashlib.scrypt` (`N=16384, r=8, p=1`, random 128-bit salt, constant-time verify), rate-limited lockout, server-side SHA-256-hashed session tokens, idle (`30 min`) & absolute (`8 hr`) expiry. | **No default passwords.** Initial admin must be created via `python scripts/security_init.py`. |
| **RBAC (Backend Enforced)** | `administrator` and `researcher` roles verified via `require_permission()` on backend functions — never UI hiding alone. | Single-host file-backed store is suited for local/lab research prototypes; multi-node clinical deployment should use a hardened DB/IdP. |
| **Encryption at Rest** | **AES-256-GCM** (`cryptography.hazmat`) with random 96-bit nonces and Associated Data (AAD) binding for uploaded EEG files (`data/secure_uploads/<user_id>/<uuid>.enc`), uploads index, and consent registry (`data/security/participants.enc`). Fails closed if key is missing. | **Encryption at rest is NOT HTTPS/TLS.** Raw public research datasets already on disk remain in their original read-only format for reproducibility. |
| **Transport Security (HTTPS/TLS)** | `.streamlit/config.toml` binds strictly to `127.0.0.1` with `enableXsrfProtection = true`, `enableCORS = true`, `showErrorDetails = false`, `gatherUsageStats = false`. | **Local HTTP (`http://127.0.0.1:8501`) is NOT HTTPS/TLS.** Production or networked deployment MUST terminate TLS via a reverse proxy (nginx, Caddy, IIS) with CA-issued certificates. |
| **Upload Security** | Server-side UUID filenames, per-user isolated vault dirs, extension allowlist, binary/magic-byte & CSV structural validation, PII rejection, size cap (`50 MB`), in-memory decryption, automatic TTL cleanup (`24 hr`). | Never writes `uploaded_file.name` to disk; never exposes raw server paths in error messages. |
| **Model & Data Integrity** | `models/artifact_manifest.json` stores SHA-256 digests of all 4 trusted `.joblib` artifacts; `safe_joblib_load()` fails closed on missing/unlisted/tampered files. `safe_numpy_load()` uses `allow_pickle=False`. `safe_mat_load()` verifies MATLAB v5/v7 headers. | **SHA-256 verifies integrity only — it is NOT encryption** — and protects against tampering only when `artifact_manifest.json` itself is protected from unauthorized writes. |
| **Pseudonymization & Consent** | Random UUIDv4 participant IDs, separate encrypted identity/consent metadata, PII column/regex firewall blocking names/phones/emails/MRNs/SSNs/DOBs from ML pipelines, Researcher-level masking of cohort IDs, full grant/withdraw/delete lifecycle. | **Pseudonymization does NOT make EEG fully anonymous** (neural signals carry biometric patterns). Public datasets (EPIStress, Mendeley) do NOT imply consent to collect new patient data. |
| **Security Audit Log** | Append-only rotated JSONL (`logs/security_audit.jsonl`, 5 MB × 5 backups) with automatic redaction of passwords, keys, tokens, and filesystem paths. | Accessible only to `administrator` role. |

## 2. One-Time Secure Initialization Procedure

```powershell
cd C:\Users\chinm\epistress-eeg
python scripts/security_init.py
```

This CLI:
1. Generates an external **AES-256 master key** outside the repository at `~/.epistress_eeg/master.key` (never printed or logged).
   - For deployment, prefer the environment variable `EPISTRESS_ENCRYPTION_KEY` (base64-encoded 32 random bytes) or a secrets manager (AWS Secrets Manager, Azure Key Vault, HashiCorp Vault).
2. Writes `models/artifact_manifest.json` with SHA-256 hashes of the 4 untouched `.joblib` artifacts.
3. Prompts interactively (`getpass`) to create the initial **Administrator** account (policy: ≥12 chars, uppercase, lowercase, digit, symbol).

## 3. Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `EPISTRESS_ENCRYPTION_KEY` | *(unset)* | Base64 32-byte AES-256 master key (preferred over key file). |
| `EPISTRESS_KEY_FILE` | `~/.epistress_eeg/master.key` | External key file path (refused if inside repo). |
| `EPISTRESS_UPLOAD_MAX_MB` | `50` | Maximum allowed EEG upload size (MB). |
| `EPISTRESS_UPLOAD_RETENTION_HOURS` | `24` | Auto-purge TTL for encrypted uploads. |
| `EPISTRESS_SESSION_TIMEOUT_MIN` | `30` | Idle session expiration timeout. |
| `EPISTRESS_SESSION_ABS_HOURS` | `8` | Absolute session expiration timeout. |
| `EPISTRESS_TLS_CERT` / `EPISTRESS_TLS_KEY` | *(unset)* | Set only when real TLS certificate & key files are deployed. |

## 4. Production HTTPS/TLS Deployment Guidance

Streamlit localhost access is **HTTP only** and must NOT be exposed directly to a clinic LAN or the public internet. Place it behind a TLS-terminating reverse proxy:
- Terminate HTTPS (TLS 1.2/1.3) with CA-issued certificates at nginx / Caddy / IIS.
- Forward WebSocket headers (`Upgrade`, `Connection`) to `http://127.0.0.1:8501`.
- Restrict firewall rules so port `8501` is unreachable externally.
- Protect `models/artifact_manifest.json`, `data/security/`, and the external key file with OS ACLs restricted to the service account.

## 5. Legacy Pickle Notice

The original read-only **EPIStress** research dataset stores preprocessed task EEG as legacy pandas `.pickle` files. `src/ingestion/loader.py` and `src/ingestion/dataset_scanner.py` now strictly constrain reads inside the configured dataset root via `validate_path_within_root()`. Never load `.pickle` files from untrusted sources.
