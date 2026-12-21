"""
View 8: Unified Stress-Anxiety EEG Intelligence Framework.
Modular Streamlit interface sitting cleanly above all 7 existing dashboard views.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any, Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import streamlit as st

from src.unified.schema import (
    PROJECT_TITLE,
    MODEL_REGISTRY_INFO,
    UNIFIED_CLINICAL_DISCLAIMER,
    ANATOMICAL_REGION_MAP,
    EEG_BAND_NAMES,
)
from src.unified.feature_analysis import (
    compute_cross_domain_feature_comparison,
    compute_band_region_patterns,
    compute_within_cohort_correlations,
    compute_subjective_correlations,
    compute_multidimensional_map,
)
from src.unified.framework import (
    run_unified_analysis,
    load_unified_cohort_artifacts,
)
from src.unified.report_generator import (
    generate_combined_markdown_report,
    generate_combined_json_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@st.cache_data(show_spinner=False)
def _cached_cohort_analysis() -> Dict[str, Any]:
    """Load real cohort feature tables and precompute cross-domain statistics (cached)."""
    artifacts = load_unified_cohort_artifacts(PROJECT_ROOT)
    df_stress = artifacts["df_stress"]
    df_anxiety = artifacts["df_anxiety"]
    mtl_results = artifacts["mtl_results"]

    if df_stress is None or df_anxiety is None:
        return {
            "ready": False,
            "mtl_results": mtl_results,
        }

    comp_df = compute_cross_domain_feature_comparison(df_stress, df_anxiety)
    band_rel = compute_band_region_patterns(df_stress, df_anxiety, metric="rel_power")
    band_log = compute_band_region_patterns(df_stress, df_anxiety, metric="log_power")
    corr_within = compute_within_cohort_correlations(df_stress, df_anxiety)
    subj_corr = compute_subjective_correlations(df_stress)
    map_state = compute_multidimensional_map(df_stress, df_anxiety)

    return {
        "ready": True,
        "n_stress_epochs": int(len(df_stress[df_stress["target_binary"].isin([0, 1])])),
        "n_stress_participants": int(df_stress["participant_id"].nunique()),
        "n_anxiety_epochs": int(len(df_anxiety)),
        "n_anxiety_participants": int(df_anxiety["participant_id"].nunique()),
        "comp_df": comp_df,
        "band_rel": band_rel,
        "band_log": band_log,
        "corr_within": corr_within,
        "subj_corr": subj_corr,
        "map_state": map_state,
        "mtl_results": mtl_results,
    }


def _plot_heatmap(df: pd.DataFrame, title: str, cmap: str = "RdBu_r", vmin: float = -1.0, vmax: float = 1.0, fmt: str = ".2f"):
    """Draw a clean annotated Matplotlib heatmap."""
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    mat = df.to_numpy(dtype=np.float64)
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(df.columns)))
    ax.set_xticklabels(df.columns, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(df.index)))
    ax.set_yticklabels(df.index, fontsize=8.5)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)

    # Cell annotations
    rng = max(vmax - vmin, 1e-6)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isfinite(val):
                norm_val = abs(val - 0.5 * (vmin + vmax)) / (0.5 * rng)
                txt_color = "white" if norm_val > 0.62 else "black"
                ax.text(j, i, format(val, fmt), ha="center", va="center", color=txt_color, fontsize=7.5)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)
    plt.tight_layout()
    return fig


def _plot_signed_attributions(df_attr: pd.DataFrame, title: str, xlabel: str):
    """Draw signed local attribution horizontal bar chart."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    df_p = df_attr.head(10).copy()
    y_pos = np.arange(len(df_p))
    vals = df_p["mean_signed_attribution"].to_numpy(dtype=np.float64)
    colors = ["firebrick" if v >= 0 else "teal" for v in vals]
    ax.barh(y_pos, vals, color=colors, alpha=0.88, edgecolor="black", linewidth=0.5)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_p["feature"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_title(title, fontsize=9.8, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    return fig


def _draw_architecture_diagram():
    """Render clean Matplotlib diagram of Modular Dual-Model Fusion & Masked-Loss MTL research architecture."""
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec="#2c3e50", lw=1.3):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1a1a1a")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=6.9, color="#333333")

    def arrow(x1, y1, x2, y2, color="#455a64"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.4))

    # Left: inputs
    box(0.2, 2.55, 2.15, 1.15, "EPIStress Input", "Muse S 4-ch @ 256 Hz\nN=18 Epilepsy Adults\nCognitive Tasks vs. Rest", "#e3f2fd", "#1565c0")
    box(0.2, 0.55, 2.15, 1.15, "Mendeley GAD-7 Input", "Emotiv EPOC+ 14-ch @ 128 Hz\nN=38 Non-Epilepsy Students\nResting-State Trait Anxiety", "#fff3e0", "#ef6c00")

    # Middle-top/bottom: preserved domain pipelines
    box(3.0, 2.55, 2.4, 1.15, "Preserved Stress Models", "LR-107 (57.32%)\nCalib RF-107 (66.89%)\nSpectral RF-55 (69.25%)", "#e8f5e9", "#2e7d32")
    box(3.0, 0.55, 2.4, 1.15, "Preserved Anxiety Model", "Random Forest-345\n52.52% ± 8.31% GroupKFold\n(Exploratory, Non-Clinical)", "#fce4ec", "#c2185b")

    # Shared layer: Harmonized Representation
    box(3.0, 1.82, 2.4, 0.56, "Scale-Harmonized Bridge", "47 Region/Band/Ratio Features", "#f3e5f5", "#6a1b9a", lw=1.1)

    # Right: Unified Intelligence Layer & MTL Research Track
    box(6.1, 2.25, 3.6, 1.50, "Unified Analytical Layer (Live)", "Side-by-Side Scores + Signed XAI\n(Saabas Tree-Path & Log-Odds)\nEpistemic Uncertainty & SQI Tiers\n2D Map & Combined Report Export", "#ede7f6", "#4527a0", lw=1.5)
    box(6.1, 0.45, 3.6, 1.40, "Research Track: Masked-Loss MTL", "Shared Encoder (47 -> 64 -> 32)\nhead_stress  |  head_anxiety\nZero Fabricated Paired Labels\nStrict 5-Fold GroupKFold Ablation", "#e0f7fa", "#00695c", lw=1.3)

    arrow(2.38, 3.12, 2.95, 3.12, "#1565c0")
    arrow(2.38, 1.12, 2.95, 1.12, "#ef6c00")
    arrow(2.38, 2.85, 2.95, 2.15, "#6a1b9a")
    arrow(2.38, 1.40, 2.95, 2.02, "#6a1b9a")
    arrow(5.44, 3.12, 6.05, 3.12, "#2e7d32")
    arrow(5.44, 1.12, 6.05, 2.55, "#c2185b")
    arrow(5.44, 2.10, 6.05, 1.18, "#00695c")
    arrow(5.44, 2.15, 6.05, 2.90, "#6a1b9a")

    ax.text(5.0, 4.00, "Modular Dual-Model Stress–Anxiety EEG Intelligence Architecture", ha="center", va="center", fontsize=11, fontweight="bold", color="#1a237e")
    ax.text(5.0, 0.14, "Note: Disjoint cohorts — no single blended clinical diagnosis score is generated across unpaired populations.", ha="center", va="center", fontsize=7.8, style="italic", color="#b71c1c")
    plt.tight_layout()
    return fig


def render_unified_intelligence_view(session=None) -> None:
    """Main entry point for View 8 in the Streamlit research dashboard."""
    from src.security.auth import require_permission
    from src.security.audit_log import log_security_event
    from src.security.crypto import EncryptionKeyError
    from src.security.uploads import (
        store_encrypted_upload,
        load_encrypted_upload_bytes,
        UploadValidationError,
    )
    from src.dashboard.security_view import parse_uploaded_bytes_for_inference

    if session is None:
        st.error("Authentication required to access the Unified Stress–Anxiety Intelligence Framework.")
        return
    try:
        session = require_permission(session, "view_results")
    except PermissionError as exc:
        st.error(str(exc))
        return

    st.subheader("Unified Stress–Anxiety EEG Intelligence Framework")
    st.caption(f"Integrated Analytical Layer • Preserving All Domain-Specific Models • {PROJECT_TITLE}")

    with st.expander("Research Scope & Limitations", expanded=False):
        st.markdown(UNIFIED_CLINICAL_DISCLAIMER)

    # Evidence boundary strip
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stress Cohort (Validated)", "N = 18 Epilepsy", "Muse S 4-ch @ 256 Hz")
    c2.metric("Anxiety Cohort (Exploratory)", "N = 38 Non-Epilepsy", "Emotiv 14-ch @ 128 Hz")
    c3.metric("Strongest Stress Model", "69.25% ± 10.96%", "Spectral RF-55 (LOSO)")
    c4.metric("Anxiety Screening Model", "52.52% ± 8.31%", "RF-345 (GroupKFold)")

    cohort_data = _cached_cohort_analysis()

    tabs = st.tabs([
        "1. Dual-Model Unified Analysis",
        "2. Explainable AI & Uncertainty",
        "3. Joint Feature & Band Patterns",
        "4. Multidimensional Analytical Map",
        "5. MTL, Fusion & Ablation Research",
        "6. Combined Research Report",
    ])

    sample_dir = PROJECT_ROOT / "data" / "sample_recordings"

    # =========================================================================
    # TAB 1: Dual-Model Unified Analysis & Side-by-Side Predictions
    # =========================================================================
    with tabs[0]:
        st.markdown("#### Side-by-Side Dual-Pipeline Execution")
        st.write(
            "Run **both preserved pipelines independently** within one unified analytical workspace. "
            "Each recording is routed strictly to its hardware-compatible model, enriched with signed local XAI, "
            "separate uncertainty metrics, harmonized band-power fingerprints, and multidimensional map coordinates."
        )

        col_in_s, col_in_a = st.columns(2)
        stress_eeg_input = None
        stress_base_input = None
        stress_label = ""
        base_label = ""
        anxiety_eeg_input = None
        anxiety_label = ""

        with col_in_s:
            st.markdown("##### A. EPIStress Cognitive Stress Input (Muse S 4-ch @ 256 Hz)")
            run_stress = st.checkbox("Include Stress Analysis", value=True, key="uni_run_stress")
            stress_mode_label = st.selectbox(
                "Stress Pipeline Mode:",
                [
                    "Spectral-Only Calibrated RF (55 feats, d=6 — 69.25%)",
                    "Baseline-Calibrated RF (107 feats, d=8 — 66.89%)",
                    "Task-Only Logistic Regression (107 feats — 57.32%)",
                ],
                index=0,
                disabled=not run_stress,
                key="uni_stress_mode",
            )
            if "Spectral-Only" in stress_mode_label:
                stress_mode_key = "spectral_calibrated"
            elif "Baseline-Calibrated" in stress_mode_label:
                stress_mode_key = "baseline_calibrated"
            else:
                stress_mode_key = "task_only"

            if run_stress:
                s_src = st.radio(
                    "Stress Recording Source:",
                    ["Bundled Stress Sample (ES140)", "Bundled Relaxation Sample (ES140)", "Upload Muse S CSV"],
                    key="uni_stress_src",
                )
                if s_src == "Bundled Stress Sample (ES140)":
                    p = sample_dir / "epistress_stress_sample.csv"
                    if p.exists():
                        stress_eeg_input, stress_label = p, p.name
                elif s_src == "Bundled Relaxation Sample (ES140)":
                    p = sample_dir / "epistress_relaxation_sample.csv"
                    if p.exists():
                        stress_eeg_input, stress_label = p, p.name
                else:
                    up_s = st.file_uploader("Upload Muse S Task CSV", type=["csv"], key="uni_up_stress")
                    if up_s is not None:
                        try:
                            ms = store_encrypted_upload(
                                session=session,
                                raw_bytes=bytes(up_s.getbuffer()),
                                original_filename=up_s.name,
                                allowed_extensions=(".csv",),
                                purpose="unified_stress_task",
                            )
                            raw_s, _ = load_encrypted_upload_bytes(session, ms["file_id"])
                            stress_eeg_input = parse_uploaded_bytes_for_inference(raw_s, ms["extension"])
                            stress_label = ms["display_tag"]
                            st.success(f"Encrypted & Verified: `{stress_label}`")
                        except (UploadValidationError, EncryptionKeyError, PermissionError) as exc:
                            st.error(f"Upload rejected: {exc}")

                if stress_mode_key in ("spectral_calibrated", "baseline_calibrated"):
                    b_src = st.radio(
                        "Antecedent Resting Baseline Source (≥ 4.0s):",
                        ["Bundled Relaxation Baseline (ES140)", "Upload Baseline CSV"],
                        key="uni_base_src",
                    )
                    if b_src == "Bundled Relaxation Baseline (ES140)":
                        pb = sample_dir / "epistress_relaxation_sample.csv"
                        if pb.exists():
                            stress_base_input, base_label = pb, pb.name
                    else:
                        up_b = st.file_uploader("Upload Muse S Baseline CSV", type=["csv"], key="uni_up_base")
                        if up_b is not None:
                            try:
                                mb = store_encrypted_upload(
                                    session=session,
                                    raw_bytes=bytes(up_b.getbuffer()),
                                    original_filename=up_b.name,
                                    allowed_extensions=(".csv",),
                                    purpose="unified_stress_baseline",
                                )
                                raw_b, _ = load_encrypted_upload_bytes(session, mb["file_id"])
                                stress_base_input = parse_uploaded_bytes_for_inference(raw_b, mb["extension"])
                                base_label = mb["display_tag"]
                                st.success(f"Encrypted & Verified: `{base_label}`")
                            except (UploadValidationError, EncryptionKeyError, PermissionError) as exc:
                                st.error(f"Upload rejected: {exc}")

        with col_in_a:
            st.markdown("##### B. Mendeley GAD-7 Anxiety Input (Emotiv 14-ch @ 128 Hz)")
            run_anxiety = st.checkbox("Include Exploratory Anxiety Screening", value=True, key="uni_run_anx")
            if run_anxiety:
                a_src = st.radio(
                    "Anxiety Recording Source:",
                    ["Bundled Severe Anxiety Sample (ASub1)", "Bundled Control Sample (ACSub1)", "Upload Emotiv MAT/CSV"],
                    key="uni_anx_src",
                )
                if a_src == "Bundled Severe Anxiety Sample (ASub1)":
                    pa = sample_dir / "gad7_severe_anxiety_sample.mat"
                    if pa.exists():
                        anxiety_eeg_input, anxiety_label = pa, pa.name
                elif a_src == "Bundled Control Sample (ACSub1)":
                    pa = sample_dir / "gad7_control_sample.mat"
                    if pa.exists():
                        anxiety_eeg_input, anxiety_label = pa, pa.name
                else:
                    up_a = st.file_uploader("Upload Emotiv MAT/CSV", type=["mat", "csv"], key="uni_up_anx")
                    if up_a is not None:
                        try:
                            ma = store_encrypted_upload(
                                session=session,
                                raw_bytes=bytes(up_a.getbuffer()),
                                original_filename=up_a.name,
                                allowed_extensions=(".mat", ".csv"),
                                purpose="unified_anxiety",
                            )
                            raw_a, _ = load_encrypted_upload_bytes(session, ma["file_id"])
                            anxiety_eeg_input = parse_uploaded_bytes_for_inference(raw_a, ma["extension"])
                            anxiety_label = ma["display_tag"]
                            st.success(f"Encrypted & Verified: `{anxiety_label}`")
                        except (UploadValidationError, EncryptionKeyError, PermissionError) as exc:
                            st.error(f"Upload rejected: {exc}")

                st.caption(
                    "⚠️ Non-epilepsy young-adult cohort model (52.52% ± 8.31% GroupKFold). "
                    "Outputs are strictly exploratory screening indicators."
                )

        pairing_choice = st.selectbox(
            "Input Pairing Governance Declaration:",
            [
                "unpaired_cross_dataset_demo (Different subjects / demonstration — default)",
                "same_subject_separate_devices_user_declared (User confirms same participant)",
            ],
            index=0,
            key="uni_pairing",
        )
        pairing_key = pairing_choice.split(" ")[0]

        can_run = (run_stress and stress_eeg_input is not None and (stress_mode_key == "task_only" or stress_base_input is not None)) or (run_anxiety and anxiety_eeg_input is not None)
        if st.button("🚀 Run Unified Stress–Anxiety Analysis", type="primary", disabled=not can_run, key="uni_run_btn"):
            with st.spinner("Executing preserved pipelines, exact local XAI decomposition, uncertainty profiling, and cross-domain mapping..."):
                try:
                    u_res = run_unified_analysis(
                        stress_eeg=stress_eeg_input if run_stress else None,
                        stress_baseline_eeg=stress_base_input if (run_stress and stress_mode_key != "task_only") else None,
                        stress_mode=stress_mode_key,
                        anxiety_eeg=anxiety_eeg_input if run_anxiety else None,
                        pairing_status=pairing_key,
                        stress_label_name=stress_label,
                        baseline_label_name=base_label,
                        anxiety_label_name=anxiety_label,
                        map_state=cohort_data.get("map_state") if cohort_data.get("ready") else None,
                    )
                    st.session_state["unified_analysis_result"] = u_res
                    log_security_event(
                        "ANALYSIS_RUN",
                        actor=session.username,
                        role=session.role,
                        details={"pipeline": "unified", "stress_included": bool(run_stress), "anxiety_included": bool(run_anxiety)},
                    )
                except Exception:
                    st.error("Unified Analysis Error: Unable to complete analysis on the provided recording(s). Verify format, channels, and model integrity.")

        u_res = st.session_state.get("unified_analysis_result")
        if u_res is not None:
            syn = u_res["synthesis"]
            st.markdown("---")
            st.info(
                f"**System-Level Synthesis ({syn['mode']})**: {syn['pattern_summary']}\n\n"
                f"*{syn['governance_note']}*"
            )

            col_s_out, col_a_out = st.columns(2)
            with col_s_out:
                st.markdown("#### EPIStress Cognitive Stress Output")
                if u_res.get("stress"):
                    sb = u_res["stress"]
                    ss = sb["inference"]["summary"]
                    su = sb["uncertainty"]
                    sr = sb["reliability"]
                    m1, m2 = st.columns(2)
                    m1.metric("Dominant State", ss["overall_dominant_state"])
                    m2.metric("Mean Stress Score*", f"{ss['mean_stress_probability']:.3f}")
                    m3, m4 = st.columns(2)
                    m3.metric("High-Stress Epochs", f"{ss['stress_epoch_percentage']:.1f}% ({ss['stress_epochs']}/{ss.get('total_task_epochs', ss.get('total_epochs', 0))})")
                    m4.metric("Reliability Tier", sr["reliability_tier"])
                    st.caption(
                        f"Entropy: **{su['mean_predictive_entropy_bits']:.3f} bits** | "
                        f"SQI: **{sb['sqi_summary']['valid_channels']}/{sb['sqi_summary']['total_channels']} valid** | "
                        f"CV Benchmark: **{sr['validated_cv_bal_acc_pct']:.2f}% ± {sr['validated_cv_std_pct']:.2f}%**"
                    )
                    df_ps = sb["inference"]["predictions_df"]
                    fig_s, ax_s = plt.subplots(figsize=(6.0, 2.6))
                    cols_s = ["firebrick" if c == 1 else "forestgreen" for c in df_ps["predicted_class"]]
                    ax_s.bar(df_ps["start_time_sec"], df_ps["stress_probability"], width=3.2, color=cols_s, alpha=0.85, edgecolor="black", lw=0.4)
                    ax_s.axhline(0.5, color="gray", ls="--", lw=1)
                    ax_s.set_ylim(0, 1.05)
                    ax_s.set_xlabel("Time (s)", fontsize=8)
                    ax_s.set_ylabel("Score*", fontsize=8)
                    ax_s.set_title(f"Stress Timeline ({sb.get('input_label', '')})", fontsize=9, fontweight="bold")
                    ax_s.grid(True, alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig_s)
                else:
                    st.write("_Stress analysis not executed._")

            with col_a_out:
                st.markdown("#### Mendeley GAD-7 Anxiety Output (Exploratory)")
                if u_res.get("anxiety"):
                    ab = u_res["anxiety"]
                    a_sum = ab["inference"]["summary"]
                    au = ab["uncertainty"]
                    ar = ab["reliability"]
                    m1, m2 = st.columns(2)
                    m1.metric("Dominant Group", a_sum["overall_dominant_state"])
                    m2.metric("Mean Anxiety Score*", f"{a_sum['mean_anxiety_probability']:.3f}")
                    m3, m4 = st.columns(2)
                    m3.metric("Anxiety-Ind. Epochs", f"{a_sum['anxiety_epoch_percentage']:.1f}% ({a_sum['anxiety_indication_epochs']}/{a_sum['total_epochs']})")
                    m4.metric("Reliability Tier", ar["reliability_tier"])
                    st.caption(
                        f"Entropy: **{au['mean_predictive_entropy_bits']:.3f} bits** | "
                        f"SQI: **{ab['sqi_summary']['valid_channels']}/{ab['sqi_summary']['total_channels']} valid** | "
                        f"CV Benchmark: **{ar['validated_cv_bal_acc_pct']:.2f}% ± {ar['validated_cv_std_pct']:.2f}%** (Non-Epilepsy)"
                    )
                    df_pa = ab["inference"]["predictions_df"]
                    fig_a, ax_a = plt.subplots(figsize=(6.0, 2.6))
                    cols_a = ["darkorange" if c == 1 else "steelblue" for c in df_pa["predicted_class"]]
                    ax_a.bar(df_pa["start_time_sec"], df_pa["anxiety_probability"], width=3.2, color=cols_a, alpha=0.85, edgecolor="none")
                    ax_a.axhline(0.5, color="gray", ls="--", lw=1)
                    ax_a.set_ylim(0, 1.05)
                    ax_a.set_xlabel("Time (s)", fontsize=8)
                    ax_a.set_ylabel("Score*", fontsize=8)
                    ax_a.set_title(f"Anxiety Timeline ({ab.get('input_label', '')})", fontsize=9, fontweight="bold")
                    ax_a.grid(True, alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig_a)
                else:
                    st.write("_Anxiety screening not executed._")

            st.caption("*Scores are uncalibrated model outputs (tree-vote fraction or sigmoid distance), NOT clinical diagnostic probabilities.")

            if syn.get("band_comparison_df") is not None:
                st.markdown("#### Harmonized Global Relative Band-Power Comparison")
                st.write(f"Spectral profile cosine similarity between the two analyzed recordings: **`{syn['spectral_profile_cosine_similarity']:.4f}`**")
                bc_col1, bc_col2 = st.columns([1.15, 1.0])
                with bc_col1:
                    df_bc = syn["band_comparison_df"]
                    fig_bc, ax_bc = plt.subplots(figsize=(6.5, 3.0))
                    x = np.arange(len(df_bc))
                    w = 0.36
                    ax_bc.bar(x - w / 2, df_bc["Stress Recording (Muse S Rel Power)"], w, label="Stress Rec (Muse S)", color="crimson", alpha=0.85)
                    ax_bc.bar(x + w / 2, df_bc["Anxiety Recording (Emotiv Rel Power)"], w, label="Anxiety Rec (Emotiv)", color="darkorange", alpha=0.85)
                    ax_bc.set_xticks(x)
                    ax_bc.set_xticklabels(df_bc["Band"])
                    ax_bc.set_ylabel("Median Relative Power")
                    ax_bc.set_title("Scale-Harmonized Global Band Fingerprint")
                    ax_bc.legend(fontsize=8)
                    ax_bc.grid(True, axis="y", alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig_bc)
                with bc_col2:
                    st.dataframe(syn["band_comparison_df"], use_container_width=True)

    # =========================================================================
    # TAB 2: Explainable AI (Signed Local Attributions) & Uncertainty
    # =========================================================================
    with tabs[1]:
        st.markdown("#### Explainable AI (Signed Local Attributions) & Separate Reliability Profiles")
        st.write(
            "Uses **exact Tree-Path (Saabas) decomposition** for Random Forest models "
            "(verifiably additive: `base_value + Σ φ_j = predicted probability`) and **exact Linear Log-Odds** "
            "(`w_j · z_j`) for Logistic Regression. Uncertainty and reliability are reported **separately** for each pipeline."
        )

        # Permanent Model Reliability Matrix across all 4 preserved models
        st.markdown("##### Preserved Model Validation & Reliability Registry")
        reg_rows = []
        for k, info in MODEL_REGISTRY_INFO.items():
            reg_rows.append({
                "Model": info["display_name"],
                "Cohort": info["cohort"],
                "CV Protocol": info["cv_protocol"],
                "Balanced Acc": f"{info['balanced_acc_mean']*100:.2f}% ± {info['balanced_acc_std']*100:.2f}%",
                "Macro-F1": f"{info['macro_f1_mean']*100:.2f}%",
                "Epilepsy Validated?": "Yes (Task Stress)" if info["epilepsy_validated"] else "No",
                "Clinical Anxiety Diagnosis?": "No",
            })
        st.dataframe(pd.DataFrame(reg_rows), use_container_width=True)

        u_res = st.session_state.get("unified_analysis_result")
        if u_res is None:
            st.info("Run **Dual-Model Unified Analysis** in Tab 1 to inspect exact signed local feature attributions, ensemble disagreement, and predictive entropy for your selected recordings.")
        else:
            cx1, cx2 = st.columns(2)
            with cx1:
                if u_res.get("stress"):
                    sb = u_res["stress"]
                    sx = sb["xai"]
                    su = sb["uncertainty"]
                    sr = sb["reliability"]
                    st.markdown(f"##### Stress Pipeline XAI ({sb['registry_info']['display_name']})")
                    st.caption(f"Method: **{sx['method']}** | Base value: `{sx['base_value']:.4f}` | Max additivity error: `{sx['max_additivity_error']:.2e}`")
                    st.pyplot(_plot_signed_attributions(
                        sx["top_attributions_df"],
                        "Top 10 Signed Attributions — Stress Model",
                        "Mean Contribution (+ High Stress, - Rest)"
                    ))
                    st.dataframe(sx["top_attributions_df"].head(10), use_container_width=True)
                    st.markdown("**Stress Uncertainty & SQI**")
                    st.json({
                        "reliability_tier": sr["reliability_tier"],
                        "uncertainty_type": su["uncertainty_type"],
                        "mean_predictive_entropy_bits": su["mean_predictive_entropy_bits"],
                        "mean_decision_margin": su["mean_decision_margin"],
                        "temporal_std": su["temporal_std"],
                        "borderline_epoch_pct": su["borderline_epoch_pct"],
                        "mean_ensemble_disagreement_std": su["mean_ensemble_disagreement_std"],
                        "sqi_valid_channels": f"{sb['sqi_summary']['valid_channels']}/{sb['sqi_summary']['total_channels']}",
                    })

            with cx2:
                if u_res.get("anxiety"):
                    ab = u_res["anxiety"]
                    ax_d = ab["xai"]
                    au = ab["uncertainty"]
                    ar = ab["reliability"]
                    st.markdown(f"##### Anxiety Pipeline XAI ({ab['registry_info']['display_name']})")
                    st.caption(f"Method: **{ax_d['method']}** | Base value: `{ax_d['base_value']:.4f}` | Max additivity error: `{ax_d['max_additivity_error']:.2e}`")
                    st.pyplot(_plot_signed_attributions(
                        ax_d["top_attributions_df"],
                        "Top 10 Signed Attributions — Anxiety Model",
                        "Mean Contribution (+ Anxiety Group, - Control)"
                    ))
                    st.dataframe(ax_d["top_attributions_df"].head(10), use_container_width=True)
                    st.markdown("**Anxiety Uncertainty & SQI (Exploratory)**")
                    st.json({
                        "reliability_tier": ar["reliability_tier"],
                        "uncertainty_type": au["uncertainty_type"],
                        "mean_predictive_entropy_bits": au["mean_predictive_entropy_bits"],
                        "mean_decision_margin": au["mean_decision_margin"],
                        "temporal_std": au["temporal_std"],
                        "borderline_epoch_pct": au["borderline_epoch_pct"],
                        "mean_ensemble_disagreement_std": au["mean_ensemble_disagreement_std"],
                        "sqi_valid_channels": f"{ab['sqi_summary']['valid_channels']}/{ab['sqi_summary']['total_channels']}",
                    })

    # =========================================================================
    # TAB 3: Joint Feature Analysis & Frequency-Band Patterns
    # =========================================================================
    with tabs[2]:
        st.markdown("#### Joint Cross-Domain Feature & Frequency-Band Analysis")
        if not cohort_data.get("ready"):
            st.warning("Feature tables not found. Ensure `epistress_features.parquet` and `anxiety_gad7_features.parquet` exist.")
        else:
            comp_df = cohort_data["comp_df"]
            st.write(
                f"Participant-level harmonized comparison across **{cohort_data['n_stress_participants']} EPIStress participants** "
                f"(paired High Stress vs. Rest, Wilcoxon signed-rank) and **{cohort_data['n_anxiety_participants']} Mendeley participants** "
                f"(Severe Anxiety vs. Control, Mann-Whitney *U*), with Benjamini–Hochberg FDR correction. "
                "Aggregating per participant eliminates epoch-level pseudoreplication."
            )

            # Summary metric cards for marker categories
            cat_counts = comp_df["marker_category"].value_counts().to_dict()
            mc = st.columns(5)
            mc[0].metric("Shared / Convergent", cat_counts.get("Shared / Convergent Marker", 0))
            mc[1].metric("Divergent (Opposite)", cat_counts.get("Divergent Marker (Opposite Direction)", 0))
            mc[2].metric("Stress-Specific", cat_counts.get("Stress-Specific Marker", 0))
            mc[3].metric("Anxiety-Specific", cat_counts.get("Anxiety-Specific Marker", 0))
            mc[4].metric("Low Effect (Both)", cat_counts.get("Low Effect (Both Cohorts)", 0))

            # Frequency-Band x Region Heatmaps
            st.markdown("##### Frequency-Band × Anatomical Region Patterns (Cohen's *d*)")
            hm_metric = st.radio(
                "Select Band-Power Representation:",
                ["Relative Band Power (Scale-Invariant)", "Log Absolute Band Power"],
                horizontal=True,
                key="uni_hm_metric",
            )
            band_pack = cohort_data["band_rel"] if "Relative" in hm_metric else cohort_data["band_log"]
            hc1, hc2 = st.columns(2)
            with hc1:
                st.pyplot(_plot_heatmap(
                    band_pack["stress_cohens_d"],
                    "EPIStress: High Stress − Rest (Paired Cohen's d, N=18)",
                    cmap="RdBu_r", vmin=-1.5, vmax=1.5
                ))
            with hc2:
                st.pyplot(_plot_heatmap(
                    band_pack["anxiety_cohens_d"],
                    "Mendeley GAD-7: Anxiety − Control (Cohen's d, N=38)",
                    cmap="RdBu_r", vmin=-1.5, vmax=1.5
                ))

            # Filterable Cross-Domain Feature Table
            st.markdown("##### Common vs. Domain-Specific Harmonized Feature Table")
            fc1, fc2 = st.columns(2)
            with fc1:
                sel_cats = st.multiselect(
                    "Filter by Marker Category:",
                    options=sorted(comp_df["marker_category"].unique()),
                    default=sorted(comp_df["marker_category"].unique()),
                    key="uni_cat_filter",
                )
            with fc2:
                only_inv = st.checkbox("Show only Scale-Invariant features (no gain/Hjorth bias)", value=False, key="uni_inv_only")
            df_filt = comp_df[comp_df["marker_category"].isin(sel_cats)].copy()
            if only_inv:
                df_filt = df_filt[df_filt["scale_invariant"]]
            st.dataframe(df_filt, use_container_width=True)

            # Effect-Size Scatter (Stress d vs Anxiety d)
            fig_ef, ax_ef = plt.subplots(figsize=(8.0, 4.4))
            cat_colors = {
                "Shared / Convergent Marker": "#2e7d32",
                "Divergent Marker (Opposite Direction)": "#c62828",
                "Stress-Specific Marker": "#1565c0",
                "Anxiety-Specific Marker": "#ef6c00",
                "Low Effect (Both Cohorts)": "#9e9e9e",
            }
            for cat, col in cat_colors.items():
                sub = comp_df[comp_df["marker_category"] == cat]
                if len(sub) > 0:
                    ax_ef.scatter(sub["stress_cohens_d_paired"], sub["anxiety_cohens_d"], c=col, label=cat, alpha=0.82, s=42, edgecolor="white", lw=0.4)
            ax_ef.axhline(0, color="black", lw=0.7, alpha=0.5)
            ax_ef.axvline(0, color="black", lw=0.7, alpha=0.5)
            ax_ef.axhline(0.30, color="gray", ls=":", lw=0.8)
            ax_ef.axhline(-0.30, color="gray", ls=":", lw=0.8)
            ax_ef.axvline(0.30, color="gray", ls=":", lw=0.8)
            ax_ef.axvline(-0.30, color="gray", ls=":", lw=0.8)
            # Annotate top 6 joint magnitude features
            for _, r in comp_df.head(6).iterrows():
                ax_ef.annotate(r["feature"], (r["stress_cohens_d_paired"], r["anxiety_cohens_d"]), fontsize=6.5, alpha=0.85, xytext=(4, 4), textcoords="offset points")
            ax_ef.set_xlabel("EPIStress Paired Cohen's d (High Stress vs. Rest, N=18)")
            ax_ef.set_ylabel("Mendeley Independent Cohen's d (Anxiety vs. Control, N=38)")
            ax_ef.set_title("Cross-Domain Feature Effect-Size Landscape (Exploratory)")
            ax_ef.legend(fontsize=7.2, loc="best")
            ax_ef.grid(True, alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig_ef)

            # Within-Cohort Statistical Coupling + Real Subjective Correlations
            st.markdown("##### Within-Cohort Inter-Feature Correlations (Spearman ρ)")
            st.caption("Computed strictly WITHIN each compatible cohort (never correlating unrelated subjects).")
            cw = cohort_data["corr_within"]
            cc1, cc2 = st.columns(2)
            with cc1:
                st.pyplot(_plot_heatmap(cw["stress_spearman"], "EPIStress Internal Coupling (36 subj×cond)", cmap="coolwarm", vmin=-1.0, vmax=1.0))
            with cc2:
                st.pyplot(_plot_heatmap(cw["anxiety_spearman"], "Mendeley Internal Coupling (38 subjects)", cmap="coolwarm", vmin=-1.0, vmax=1.0))

            st.markdown("##### EPIStress EEG × Subjective Stress/Affect Correlations (Real Paired Data)")
            st.caption("Aggregated at participant × task level (~162 task ratings) to prevent epoch pseudoreplication. Subjective scores exist ONLY in EPIStress.")
            st.pyplot(_plot_heatmap(cohort_data["subj_corr"], "EPIStress Spearman ρ: EEG Summaries vs. NASA-TLX / Likert / Affect", cmap="RdBu_r", vmin=-0.6, vmax=0.6))

    # =========================================================================
    # TAB 4: Multidimensional Stress-Anxiety Analytical Map
    # =========================================================================
    with tabs[3]:
        st.markdown("#### Multidimensional Stress–Anxiety Analytical Map")
        if not cohort_data.get("ready"):
            st.warning("Feature tables required for multidimensional mapping.")
        else:
            ms = cohort_data["map_state"]
            s_pts = ms["stress_points_df"]
            a_pts = ms["anxiety_points_df"]
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Construct Vector Cosine Sim.", f"{ms['construct_vector_cosine_similarity']:+.4f}")
            mc2.metric("Angle Between Constructs", f"{ms['construct_angle_deg']:.1f}°")
            mc3.metric("PCA Explained Variance (2D)", f"{sum(ms['pca_explained_variance_ratio'])*100:.1f}%")

            st.info(
                "**How to Read This Map**: Each cohort is z-scored relative to its own baseline distribution inside the **47 scale-invariant harmonized EEG features** "
                "to eliminate static headset gain shift. Axes represent empirical similarity to the participant-level Stress contrast vector (X) and "
                "Anxiety contrast vector (Y). A cosine similarity near **0** (~90°) indicates orthogonal / distinct spectral signatures, while a positive value indicates shared variance. "
                "This is an **exploratory geometric map**, NOT a clinical diagnostic space."
            )

            map_view = st.radio("Coordinate System:", ["Interpretable Construct-Contrast Axes (Stress vs. Anxiety)", "Unsupervised Shared PCA Space"], horizontal=True, key="uni_map_mode")
            x_col = "stress_axis" if "Interpretable" in map_view else "pca_1"
            y_col = "anxiety_axis" if "Interpretable" in map_view else "pca_2"
            x_lbl = "Stress-Pattern Similarity Axis (EPIStress Cohen's d Projection)" if "Interpretable" in map_view else f"PC1 ({ms['pca_explained_variance_ratio'][0]*100:.1f}% var)"
            y_lbl = "Anxiety-Pattern Similarity Axis (Mendeley Cohen's d Projection)" if "Interpretable" in map_view else f"PC2 ({ms['pca_explained_variance_ratio'][1]*100:.1f}% var)"

            fig_m, ax_m = plt.subplots(figsize=(9.2, 5.4))
            # Plot EPIStress Rest & High Stress
            for cond, col, mk in [("Rest", "#2e7d32", "o"), ("High Stress", "#c62828", "s")]:
                sub = s_pts[s_pts["condition"] == cond]
                ax_m.scatter(sub[x_col], sub[y_col], c=col, marker=mk, s=55, alpha=0.78, label=f"EPIStress: {cond} (N={len(sub)})", edgecolor="white", lw=0.5)
            # Plot Mendeley Control & Anxiety
            for cond, col, mk in [("Control (GAD-7 <= 4)", "#1565c0", "^"), ("Anxiety (GAD-7 >= 15)", "#ef6c00", "D")]:
                sub = a_pts[a_pts["condition"] == cond]
                ax_m.scatter(sub[x_col], sub[y_col], c=col, marker=mk, s=50, alpha=0.75, label=f"Mendeley: {cond} (N={len(sub)})", edgecolor="white", lw=0.5)

            # Overlay live analyzed recordings if present
            u_res = st.session_state.get("unified_analysis_result")
            if u_res is not None:
                if u_res.get("stress") and u_res["stress"].get("map_projection"):
                    mp = u_res["stress"]["map_projection"]
                    ax_m.scatter([mp[x_col]], [mp[y_col]], c="yellow", marker="*", s=320, edgecolor="black", lw=1.2, zorder=10, label=f"LIVE Stress Rec ({u_res['stress'].get('input_label', '')})")
                if u_res.get("anxiety") and u_res["anxiety"].get("map_projection"):
                    mp = u_res["anxiety"]["map_projection"]
                    ax_m.scatter([mp[x_col]], [mp[y_col]], c="cyan", marker="*", s=320, edgecolor="black", lw=1.2, zorder=10, label=f"LIVE Anxiety Rec ({u_res['anxiety'].get('input_label', '')})")

            ax_m.axhline(0, color="black", lw=0.8, ls="--", alpha=0.5)
            ax_m.axvline(0, color="black", lw=0.8, ls="--", alpha=0.5)
            ax_m.set_xlabel(x_lbl, fontsize=9.5)
            ax_m.set_ylabel(y_lbl, fontsize=9.5)
            ax_m.set_title("Multidimensional Stress–Anxiety EEG Analytical Map (Disjoint Cohorts, Within-Cohort Standardized)", fontsize=10.5, fontweight="bold")
            ax_m.legend(fontsize=8, loc="best")
            ax_m.grid(True, alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig_m)

    # =========================================================================
    # TAB 5: Multi-Task Learning, Fusion & Ablation Research
    # =========================================================================
    with tabs[4]:
        st.markdown("#### Shared-Representation, Multi-Task Learning (MTL), Fusion & Ablation Research")
        st.pyplot(_draw_architecture_diagram())

        mtl = cohort_data.get("mtl_results")
        if mtl is None:
            st.warning("MTL & ablation results not found at `reports/unified_mtl_ablation_results.json`. Run `python scripts/experiment_unified_mtl_ablation.py`.")
        else:
            st.success(f"**Empirical Verdict**: {mtl.get('summary_verdict', '')}")
            k1, k2, k3 = st.columns(3)
            k1.metric("Paired Joint Training Feasible?", "NO (Disjoint Cohorts)")
            k2.metric("MTL vs Single-Task MLP (Stress)", f"{mtl['mtl_vs_singletask_delta']['stress_delta_pct']:+.2f}%")
            k3.metric("MTL vs Single-Task MLP (Anxiety)", f"{mtl['mtl_vs_singletask_delta']['anxiety_delta_pct']:+.2f}%")

            st.caption(f"Protocol: {mtl.get('cv_protocol', '')} • Shared Features: {mtl.get('shared_feature_count', '')} • Zero leakage (in-fold within-cohort scaling)")

            ab1, ab2 = st.columns(2)
            with ab1:
                st.markdown("##### EPIStress Cognitive Stress Ablation (Shared 47-Feature Space)")
                df_sa = pd.DataFrame(mtl["stress_ablation"])
                st.dataframe(df_sa, use_container_width=True)
                fig_sa, ax_sa = plt.subplots(figsize=(6.4, 3.6))
                ax_sa.barh(df_sa["model"], df_sa["balanced_acc_mean_pct"], xerr=df_sa["balanced_acc_std_pct"], color="teal", alpha=0.85, capsize=3)
                ax_sa.axvline(50.0, color="crimson", ls="--", lw=1, label="Chance (50%)")
                ax_sa.axvline(69.25, color="purple", ls=":", lw=1.4, label="Preserved Spectral RF-55 (69.25%)")
                ax_sa.invert_yaxis()
                ax_sa.set_xlabel("Balanced Accuracy (%)")
                ax_sa.set_title("Stress Ablation vs. Preserved Domain Model", fontsize=9.5, fontweight="bold")
                ax_sa.legend(fontsize=7.2)
                ax_sa.grid(True, axis="x", alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig_sa)

            with ab2:
                st.markdown("##### Mendeley GAD-7 Anxiety Ablation (Shared 47-Feature Space)")
                df_aa = pd.DataFrame(mtl["anxiety_ablation"])
                st.dataframe(df_aa, use_container_width=True)
                fig_aa, ax_aa = plt.subplots(figsize=(6.4, 3.6))
                ax_aa.barh(df_aa["model"], df_aa["balanced_acc_mean_pct"], xerr=df_aa["balanced_acc_std_pct"], color="darkorange", alpha=0.85, capsize=3)
                ax_aa.axvline(50.0, color="crimson", ls="--", lw=1, label="Chance (50%)")
                ax_aa.axvline(52.52, color="navy", ls=":", lw=1.4, label="Preserved Anxiety RF-345 (52.52%)")
                ax_aa.invert_yaxis()
                ax_aa.set_xlabel("Balanced Accuracy (%)")
                ax_aa.set_title("Anxiety Ablation vs. Preserved Domain Model", fontsize=9.5, fontweight="bold")
                ax_aa.legend(fontsize=7.2)
                ax_aa.grid(True, axis="x", alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig_aa)

            st.markdown("##### Exploratory Cross-Domain Zero-Shot Transfer")
            st.dataframe(pd.DataFrame(mtl["zero_shot_transfer"]), use_container_width=True)

    # =========================================================================
    # TAB 6: Combined Research Report Export
    # =========================================================================
    with tabs[5]:
        st.markdown("#### Combined Research Analysis Report Generator")
        st.write(
            "Exports an integrated report combining live dual-model results (if executed in Tab 1), "
            "signed local XAI, separate reliability & uncertainty assessments, cross-domain feature statistics, "
            "MTL/fusion ablation findings, and full scientific disclaimers."
        )
        u_res = st.session_state.get("unified_analysis_result")
        md_report = generate_combined_markdown_report(
            unified_result=u_res,
            feature_comparison_df=cohort_data.get("comp_df"),
            mtl_results=cohort_data.get("mtl_results"),
            map_state=cohort_data.get("map_state"),
        )
        json_report = generate_combined_json_report(
            unified_result=u_res,
            feature_comparison_df=cohort_data.get("comp_df"),
            mtl_results=cohort_data.get("mtl_results"),
            map_state=cohort_data.get("map_state"),
        )

        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button(
            "📥 Download Combined Report (.md)",
            data=md_report.encode("utf-8"),
            file_name="unified_stress_anxiety_research_report.md",
            mime="text/markdown",
            key="uni_dl_md",
        )
        dl2.download_button(
            "📥 Download Structured Summary (.json)",
            data=json_report.encode("utf-8"),
            file_name="unified_stress_anxiety_research_report.json",
            mime="application/json",
            key="uni_dl_json",
        )
        if cohort_data.get("comp_df") is not None:
            dl3.download_button(
                "📥 Download Cross-Domain Features (.csv)",
                data=cohort_data["comp_df"].to_csv(index=False).encode("utf-8"),
                file_name="unified_cross_domain_features.csv",
                mime="text/csv",
                key="uni_dl_csv",
            )

        with st.expander("Preview Combined Markdown Report", expanded=True):
            st.markdown(md_report)
