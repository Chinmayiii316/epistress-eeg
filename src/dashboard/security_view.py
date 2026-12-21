"""
Streamlit Authentication Gate & View 9: Privacy, Consent & Security Administration.
Enforces backend RBAC via src.security.auth.require_permission on every operation.
"""

from __future__ import annotations
from typing import Optional
import io
import pandas as pd
import scipy.io
import streamlit as st

from src.security.config import get_security_config
from src.security.auth import (
    SessionContext,
    ROLE_ADMIN,
    ROLE_RESEARCHER,
    users_exist,
    authenticate_user,
    validate_session,
    logout_session,
    require_permission,
    has_permission,
    create_user,
    list_users,
    set_user_active,
    set_user_role,
)
from src.security.audit_log import read_audit_events, log_security_event
from src.security.consent import (
    CONSENT_DISCLOSURE_TEXT,
    register_participant_consent,
    list_consent_records,
    withdraw_consent,
    delete_participant_data,
)
from src.security.crypto import load_encryption_key, EncryptionKeyError
from src.security.integrity import verify_all_model_artifacts
from src.security.uploads import (
    list_user_uploads,
    delete_upload_record,
    cleanup_expired_uploads,
    load_encrypted_upload_bytes,
)


def parse_uploaded_bytes_for_inference(raw_bytes: bytes, ext: str):
    """Parse decrypted in-memory upload bytes without ever writing plaintext to disk."""
    if ext == ".csv":
        return pd.read_csv(io.BytesIO(raw_bytes))
    elif ext == ".mat":
        from src.security.integrity import safe_mat_load
        return safe_mat_load(io.BytesIO(raw_bytes))
    raise ValueError("Unsupported upload format.")


def ensure_authenticated() -> Optional[SessionContext]:
    """
    Render login gate if user is not authenticated or session expired.
    Returns active validated SessionContext when authenticated, else None.
    Zero default credentials or hardcoded passwords exist.
    """
    cfg = get_security_config()
    tok = st.session_state.get("auth_session_token")
    if tok:
        live = validate_session(tok, config=cfg)
        if live is not None:
            # Periodic automatic cleanup of expired uploads (non-blocking)
            try:
                cleanup_expired_uploads(session=None, config=cfg)
            except Exception:
                pass
            return live
        st.session_state.pop("auth_session_token", None)
        st.warning("Your session expired due to inactivity. Please log in again.")

    st.title("🔐 Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis")
    st.markdown("### Secure Authentication Required")

    if not cfg.tls_enabled:
        st.info(
            "ℹ️ **Local Development Mode (HTTP on `127.0.0.1`)**: Encryption at rest (AES-256-GCM) "
            "is configured for sensitive records/uploads, but **HTTPS/TLS transport encryption is NOT enabled** "
            "for localhost development. Do not expose this server over untrusted networks without TLS termination."
        )

    if not users_exist(cfg):
        st.error(
            "**No user accounts are initialized yet.**\n\n"
            "For security, this application includes **no default passwords or hardcoded credentials**. "
            "Run the one-time setup CLI in your terminal:\n"
            "```powershell\n"
            "python scripts/security_init.py\n"
            "```"
        )
        return None

    with st.form("secure_login_form", clear_on_submit=True):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign In", type="primary")
        if submitted:
            try:
                ctx = authenticate_user(username, password, config=cfg)
                st.session_state["auth_session_token"] = ctx.token
                st.rerun()
            except PermissionError as exc:
                st.error(str(exc))

    st.caption(
        "Protected by memory-hard scrypt password hashing, rate-limited account lockout, "
        "server-side session expiry, and append-only security audit logging."
    )
    return None


def render_sidebar_session_bar(session: SessionContext) -> None:
    """Display active user badge, role, and logout button in sidebar."""
    cfg = get_security_config()
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**User:** `{session.username}`")
    st.sidebar.markdown(f"**Role:** `{session.role}`")
    st.sidebar.caption(f"Idle timeout: {cfg.session_idle_timeout_min} min | TLS: {'ON' if cfg.tls_enabled else 'Local HTTP only'}")
    if st.sidebar.button("🚪 Sign Out", key="sidebar_logout_btn"):
        logout_session(session, config=cfg)
        # Clear sensitive in-memory results on logout
        for k in ("auth_session_token", "inference_result", "unified_analysis_result", "secure_upload_ids"):
            st.session_state.pop(k, None)
        st.rerun()


def render_security_governance_view(session: SessionContext) -> None:
    """View 9: Consent Management, Upload Vault & Admin Security Console."""
    cfg = get_security_config()
    st.subheader("Privacy, Consent Management & Security Administration")
    st.caption(
        "Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis • "
        "Pseudonymization, AES-256-GCM encryption at rest, SHA-256 integrity checks, RBAC & audit logging."
    )

    tab_names = ["1. Consent & Pseudonym Registry", "2. Encrypted Upload Vault & Retention"]
    is_admin = has_permission(session.role, "view_admin_settings")
    if is_admin:
        tab_names.extend(["3. Admin: Users & Roles", "4. Admin: Audit Log & Integrity"])

    tabs = st.tabs(tab_names)

    # -----------------------------------------------------------------
    # TAB 1: Consent Management (Synthetic Demo Participants Only)
    # -----------------------------------------------------------------
    with tabs[0]:
        st.markdown("#### Consent Disclosures & Governance Policy")
        st.warning(
            f"**Public Dataset Boundary:** {CONSENT_DISCLOSURE_TEXT['public_dataset_boundary']}\n\n"
            f"**Pseudonymization Limit:** {CONSENT_DISCLOSURE_TEXT['anonymization_disclaimer']}"
        )
        with st.expander("Full Participant Consent Disclosure (v1.0)", expanded=False):
            for k, v in CONSENT_DISCLOSURE_TEXT.items():
                st.markdown(f"- **{k.replace('_', ' ').title()}:** {v}")

        st.markdown("##### Register Synthetic Demonstration Participant")
        try:
            load_encryption_key(cfg)
            enc_ready = True
        except EncryptionKeyError:
            enc_ready = False
            st.error(
                "Encryption key is NOT configured. Run `python scripts/security_init.py` or set "
                "`EPISTRESS_ENCRYPTION_KEY`. Refusing to store participant records in plaintext."
            )

        if enc_ready:
            with st.form("register_consent_form"):
                c1, c2 = st.columns(2)
                label = c1.text_input("Synthetic Display Label (NO real names/MRNs/phones!)", placeholder="e.g., Demo-Cohort-Alpha")
                purpose = c2.selectbox("Processing Purpose", ["cognitive_stress_research_demo", "exploratory_anxiety_research_demo"])
                ret_days = st.number_input("Retention Window (days)", min_value=1, max_value=365, value=1)
                notes = st.text_input("Non-identifying Notes (optional)")
                synth_confirm = st.checkbox("I confirm this is a SYNTHETIC demonstration record with NO real patient PII.")
                consent_grant = st.checkbox("Explicit informed consent GRANTED for demo processing.")
                submit_c = st.form_submit_button("Register Pseudonymized Record", type="primary")
                if submit_c:
                    try:
                        rec = register_participant_consent(
                            session=session,
                            display_label=label,
                            consent_granted=consent_grant,
                            synthetic_only_confirmed=synth_confirm,
                            cohort_purpose=purpose,
                            retention_days=int(ret_days),
                            notes=notes,
                            config=cfg,
                        )
                        st.success(f"Registered `{rec['pseudonym_code']}` (status: **{rec['consent_status']}**, encrypted at rest with AES-256-GCM).")
                    except Exception as exc:
                        st.error(f"Registration failed: {exc}")

            st.markdown("##### Active Pseudonymized Consent Records (Decrypted In-Memory)")
            try:
                recs = list_consent_records(session, include_deleted=is_admin, config=cfg)
                if not recs:
                    st.info("No consent records registered yet.")
                else:
                    disp = []
                    for r in recs:
                        disp.append({
                            "Pseudonym": r["pseudonym_code"],
                            "Display Label": r["display_label"],
                            "Status": r["consent_status"],
                            "Purpose": r["cohort_purpose"],
                            "Granted (UTC)": r["granted_at_utc"],
                            "Withdrawn (UTC)": r["withdrawn_at_utc"],
                            "Deleted (UTC)": r["deleted_at_utc"],
                            "Retention (d)": r["retention_days"],
                        })
                    st.dataframe(pd.DataFrame(disp), use_container_width=True)

                    selectable = {f"{r['pseudonym_code']} — {r['display_label']} ({r['consent_status']})": r["participant_uuid"] for r in recs if r["consent_status"] != "DELETED"}
                    if selectable:
                        sel_lbl = st.selectbox("Select Record for Lifecycle Action:", list(selectable.keys()))
                        sel_uuid = selectable[sel_lbl]
                        reason = st.text_input("Action Reason (recorded in redacted audit log):", value="Participant request")
                        b1, b2 = st.columns(2)
                        if b1.button("Withdraw Consent (Blocks Processing)"):
                            try:
                                withdraw_consent(session, sel_uuid, reason=reason, config=cfg)
                                st.success("Consent withdrawn. Further processing is now blocked.")
                                st.rerun()
                            except Exception as exc:
                                st.error(str(exc))
                        if is_admin and b2.button("🗑️ Permanently Purge Data (Admin Only)"):
                            try:
                                res = delete_participant_data(session, sel_uuid, reason=reason, config=cfg)
                                st.success(f"Deleted `{res['pseudonym_code']}` and purged {res['purged_uploads']} encrypted upload(s).")
                                st.rerun()
                            except Exception as exc:
                                st.error(str(exc))
            except Exception as exc:
                st.error(f"Could not read encrypted consent registry: {exc}")

    # -----------------------------------------------------------------
    # TAB 2: Encrypted Upload Vault & Retention
    # -----------------------------------------------------------------
    with tabs[1]:
        st.markdown("#### Encrypted Per-User EEG Upload Vault (AES-256-GCM)")
        st.write(
            f"All uploaded EEG files are renamed server-side to random UUIDs, validated for format/PII, "
            f"encrypted with **AES-256-GCM**, isolated per user, and automatically purged after **{cfg.upload_retention_hours} hours**."
        )
        try:
            uploads = list_user_uploads(session, config=cfg)
            if not uploads:
                st.info("No active encrypted uploads in vault.")
            else:
                st.dataframe(pd.DataFrame(uploads), use_container_width=True)
                u_map = {f"{u['display_tag']} ({u['size_bytes']} B, {u['purpose']})": u["file_id"] for u in uploads}
                sel_u = st.selectbox("Select Upload to Delete:", list(u_map.keys()), key="sec_del_up_sel")
                if st.button("Delete Selected Encrypted Upload"):
                    delete_upload_record(session, u_map[sel_u], config=cfg)
                    st.success("Encrypted upload removed.")
                    st.rerun()
        except EncryptionKeyError:
            st.error("Encryption key unavailable. Configure key via `scripts/security_init.py`.")
        except Exception as exc:
            st.error(f"Vault error: {exc}")

        if is_admin:
            st.markdown("##### Administrator Retention Cleanup")
            if st.button("Run Expired Upload Retention Cleanup Now"):
                try:
                    n_rem = cleanup_expired_uploads(session=session, config=cfg)
                    st.success(f"Cleanup complete: removed {n_rem} expired encrypted upload(s).")
                except Exception as exc:
                    st.error(str(exc))

    # -----------------------------------------------------------------
    # TAB 3 & 4: Administrator-Only Security Console (Backend Enforced)
    # -----------------------------------------------------------------
    if is_admin:
        with tabs[2]:
            st.markdown("#### User Account & Role Management (Administrator Only)")
            try:
                require_permission(session, "manage_users", config=cfg)
                st.dataframe(pd.DataFrame(list_users(session, config=cfg)), use_container_width=True)

                with st.form("admin_create_user_form", clear_on_submit=True):
                    st.markdown("##### Create New User Account")
                    uc1, uc2, uc3 = st.columns(3)
                    new_u = uc1.text_input("Username (3–40 chars)")
                    new_role = uc2.selectbox("Role", [ROLE_RESEARCHER, ROLE_ADMIN])
                    new_pw = uc3.text_input("Password (≥12 chars, mixed)", type="password")
                    if st.form_submit_button("Create Account", type="primary"):
                        try:
                            res = create_user(new_u, new_pw, role=new_role, actor_session=session, config=cfg)
                            st.success(f"Created account `{res['username']}` with role `{res['role']}`.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

                all_u = [u["username"] for u in list_users(session, config=cfg)]
                if all_u:
                    st.markdown("##### Modify Existing Account")
                    mc1, mc2, mc3 = st.columns(3)
                    tgt_u = mc1.selectbox("Target User:", all_u)
                    tgt_role = mc2.selectbox("New Role:", [ROLE_RESEARCHER, ROLE_ADMIN], key="adm_mod_role")
                    if mc2.button("Update Role"):
                        try:
                            set_user_role(session, tgt_u, tgt_role, config=cfg)
                            st.success("Role updated and prior sessions revoked.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))
                    act_choice = mc3.selectbox("Account Status:", ["Activate / Unlock", "Deactivate"], key="adm_mod_act")
                    if mc3.button("Apply Status"):
                        try:
                            set_user_active(session, tgt_u, active=(act_choice.startswith("Activate")), config=cfg)
                            st.success("Account status updated.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))
            except PermissionError as exc:
                st.error(str(exc))

        with tabs[3]:
            st.markdown("#### Security Status, Model Artifact Integrity & Audit Log")
            try:
                require_permission(session, "view_audit_logs", config=cfg)
                sc1, sc2, sc3 = st.columns(3)
                try:
                    load_encryption_key(cfg)
                    sc1.metric("Encryption at Rest (AES-256-GCM)", "Configured")
                except EncryptionKeyError:
                    sc1.metric("Encryption at Rest (AES-256-GCM)", "MISSING KEY")
                sc2.metric("Transport Layer (HTTPS/TLS)", "ENABLED" if cfg.tls_enabled else "Local HTTP Only")
                sc3.metric("Upload Retention", f"{cfg.upload_retention_hours} hours")

                st.markdown("##### Model Artifact SHA-256 Integrity Check (Integrity Only — NOT Encryption)")
                st.caption("SHA-256 verification protects against tampering ONLY when `models/artifact_manifest.json` itself is protected from unauthorized writes.")
                art_results = verify_all_model_artifacts(cfg)
                st.dataframe(pd.DataFrame(art_results), use_container_width=True)

                st.markdown("##### Recent Redacted Security Audit Events (JSONL)")
                events = read_audit_events(limit=100, config=cfg)
                if events:
                    st.dataframe(pd.DataFrame(events), use_container_width=True)
                else:
                    st.info("No security audit events recorded yet.")
            except PermissionError as exc:
                st.error(str(exc))
