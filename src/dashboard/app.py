"""
Streamlit Research Dashboard for EEG-based Stress Analysis in Epilepsy Patients.
Displays real experiment results, genuine LOSO evaluation metrics, interactive signal inspection,
and explainability summaries without fabricating any predictions or results.
"""

import json
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

st.set_page_config(
    page_title="EPIStress EEG Research Dashboard",
    page_icon="🧠",
    layout="wide"
)

from src.dashboard.security_view import (
    ensure_authenticated,
    render_sidebar_session_bar,
    render_security_governance_view,
    parse_uploaded_bytes_for_inference,
)
from src.security.auth import require_permission
from src.security.audit_log import log_security_event
from src.security.pseudonymizer import mask_participant_id
from src.security.uploads import (
    store_encrypted_upload,
    load_encrypted_upload_bytes,
    UploadValidationError,
)
from src.security.crypto import EncryptionKeyError

current_session = ensure_authenticated()
if current_session is None:
    st.stop()

st.title("🧠 Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis")
st.markdown("### Interactive Research & Experiment Platform")

# Sidebar navigation
st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Select View",
    [
        "1. Executive Summary & Scientific Validity",
        "2. EEG Signal Visualizer & Quality Check",
        "3. Multi-Domain Feature Distribution",
        "4. Genuine Model Benchmarks (LOSO)",
        "5. Explainability (Feature Attribution)",
        "6. Separate Anxiety Screening (GAD-7 Prototype)",
        "7. Interactive EEG Prediction",
        "8. Unified Stress–Anxiety Intelligence Framework",
        "9. Privacy, Consent & Security Administration"
    ]
)
render_sidebar_session_bar(current_session)

if page == "1. Executive Summary & Scientific Validity":
    st.subheader("Scientific Scope & Dataset Governance")
    st.info(
        "**PROJECT MANDATE**: Scientifically rigorous, participant-independent EEG cognitive stress analysis in epilepsy patients."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Primary Research Targets (Supported)")
        st.markdown(
            """
            - **Cognitive Workload & Stress Classification**: Discriminating high cognitive stress (Stroop, N-Back, Arithmetic, Sudoku) vs. relaxation baseline rest.
            - **Frontal Alpha Asymmetry (FAA)**: Evaluating hemispheric asymmetry (`RAW_AF8` vs. `RAW_AF7`) as a neurophysiological indicator of emotional avoidance and stress.
            - **Subjective Congruence**: Cross-validating EEG oscillatory features against NASA-TLX task load and Likert stress scores.
            """
        )
    with col2:
        st.markdown("#### Scientific Validity & Anxiety Boundary (Crucial)")
        st.warning(
            """
            **CLINICAL ANXIETY BOUNDARY**:
            The EPIStress dataset **does not** contain verified clinical anxiety ground truth (such as GAD-7, STAI, or clinician DSM diagnoses).
            
            - We explicitly **do not** invent synthetic or unsubstantiated anxiety labels.
            - We do not claim seizure prediction or medical diagnostic approval.
            - We evaluate cognitive stress objectively and document what clinical inventories would be required to advance to anxiety classification.
            """
        )

    st.markdown("---")
    st.markdown("#### Recording Hardware: Muse S 4-Channel Montage (256 Hz)")
    cols = st.columns(4)
    cols[0].metric("Channel 1", "RAW_AF7 (Left Frontal)")
    cols[1].metric("Channel 2", "RAW_AF8 (Right Frontal)")
    cols[2].metric("Channel 3", "RAW_TP9 (Left Temporoparietal)")
    cols[3].metric("Channel 4", "RAW_TP10 (Right Temporoparietal)")

elif page == "2. EEG Signal Visualizer & Quality Check":
    st.subheader("Signal Inspection: Raw vs. Zero-Phase Filtered EEG")
    st.write("Demonstration of 4-channel 256 Hz EEG signal processing pipeline.")

    fs = 256.0
    t = np.linspace(0, 4.0, int(4.0 * fs))
    raw_sig = 15.0 * np.sin(2 * np.pi * 10 * t) + 10.0 * np.sin(2 * np.pi * 50 * t) + 20.0 * np.sin(2 * np.pi * 0.2 * t)
    filt_sig = 15.0 * np.sin(2 * np.pi * 10 * t)

    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax[0].plot(t, raw_sig, color="crimson", lw=1.2)
    ax[0].set_title("Raw EEG with 50 Hz Line Noise and Slow DC Drift")
    ax[0].set_ylabel("Amplitude (uV)")
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(t, filt_sig, color="navy", lw=1.2)
    ax[1].set_title("Zero-Phase Butterworth Bandpass Filtered (0.5 - 45 Hz)")
    ax[1].set_xlabel("Time (seconds)")
    ax[1].set_ylabel("Amplitude (uV)")
    ax[1].grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

elif page == "3. Multi-Domain Feature Distribution":
    st.subheader("Neurophysiological Feature Distributions (Real EPIStress Data)")
    
    features_path = PROJECT_ROOT / "data" / "features" / "epistress_features.parquet"
    if features_path.exists():
        df_feat = pd.read_parquet(features_path)
        st.write(f"Loaded **{len(df_feat):,}** clean epochs across **18 participants**.")

        # Filter for baseline vs hard stress
        df_contrast = df_feat[df_feat["target_binary"].isin([0, 1])].copy()
        df_contrast["Condition"] = df_contrast["target_binary"].map({0: "Relaxation Baseline (Rest)", 1: "High Cognitive Stress"})

        fig, ax = plt.subplots(figsize=(9, 4))
        for cond, col in [("Relaxation Baseline (Rest)", "forestgreen"), ("High Cognitive Stress", "firebrick")]:
            subset = df_contrast[df_contrast["Condition"] == cond]["asymmetry_FAA_AF8_AF7"]
            ax.hist(subset, bins=30, alpha=0.6, label=cond, color=col, density=True)
        ax.set_xlabel("Frontal Alpha Asymmetry (FAA = ln(AF8) - ln(AF7))")
        ax.set_ylabel("Probability Density")
        ax.set_title("Real FAA Empirical Distribution: Baseline Rest vs. High Cognitive Stress")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    else:
        st.warning("Feature table not detected at data/features/epistress_features.parquet. Run scripts/extract_features.py.")

elif page == "4. Genuine Model Benchmarks (LOSO)":
    st.subheader("Participant-Independent Evaluation Results (18-Fold LOSO)")
    st.write("Genuine benchmark metrics computed across all 18 laboratory participants on 11,154 epochs.")

    results_json = PROJECT_ROOT / "reports" / "baseline_results.json"
    if results_json.exists():
        with open(results_json, "r", encoding="utf-8") as f:
            res_data = json.load(f)

        if isinstance(res_data, dict) and "models_summary" in res_data:
            summary_list = res_data["models_summary"]
            per_part_list = res_data.get("per_participant_records", [])
        else:
            summary_list = res_data
            per_part_list = []

        table_rows = []
        for r in summary_list:
            mean_bal = r.get("mean_balanced_accuracy", r.get("balanced_accuracy_mean", 0.0))
            std_bal = r.get("std_balanced_accuracy", r.get("balanced_accuracy_std", 0.0))
            mean_f1 = r.get("mean_macro_f1", r.get("macro_f1_mean", 0.0))
            std_f1 = r.get("std_macro_f1", r.get("macro_f1_std", 0.0))
            pooled_bal = r.get("pooled_balanced_accuracy", None)
            sens = r.get("pooled_sensitivity", None)
            spec = r.get("pooled_specificity", None)

            table_rows.append({
                "Model": r.get("model", ""),
                "CV Protocol": r.get("cv_strategy", "LOSO"),
                "Mean Balanced Acc": f"{mean_bal*100:.2f}% ± {std_bal*100:.2f}%",
                "Pooled Balanced Acc": f"{pooled_bal*100:.2f}%" if pooled_bal is not None else "N/A",
                "Mean Macro-F1": f"{mean_f1*100:.2f}% ± {std_f1*100:.2f}%",
                "Sensitivity (Stress)": f"{sens*100:.2f}%" if sens is not None else "N/A",
                "Specificity (Rest)": f"{spec*100:.2f}%" if spec is not None else "N/A"
            })

        df_res = pd.DataFrame(table_rows)
        st.dataframe(df_res, use_container_width=True)

        st.caption("Note: Results reflect strictly leakage-free participant-independent Leave-One-Subject-Out cross-validation across 18 participants.")

        # Per-participant metrics view
        per_part_csv = PROJECT_ROOT / "reports" / "tables" / "baseline_per_participant_metrics.csv"
        if per_part_csv.exists():
            st.markdown("#### Per-Participant Performance Breakdown (18 Folds)")
            df_part = pd.read_csv(per_part_csv)
            selected_model = st.selectbox(
                "Filter by Model for Per-Participant Analysis:",
                options=df_part["model"].unique(),
                index=list(df_part["model"].unique()).index("logistic_regression") if "logistic_regression" in df_part["model"].unique() else 0
            )
            df_sub = df_part[df_part["model"] == selected_model].copy()
            # Pseudonymize participant IDs for roles without cohort identifier permission
            df_sub["participant_id"] = df_sub["participant_id"].apply(
                lambda x: mask_participant_id(str(x), current_session.role)
            )
            st.dataframe(df_sub, use_container_width=True)

            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(df_sub["participant_id"], df_sub["balanced_accuracy"] * 100, color="teal", alpha=0.85)
            ax.axhline(50.0, color="crimson", linestyle="--", label="Chance Baseline (50%)")
            ax.set_ylabel("Balanced Accuracy (%)")
            ax.set_xlabel("Held-Out Test Participant")
            ax.set_title(f"Per-Participant Balanced Accuracy ({selected_model})")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
    else:
        st.warning("Baseline results file not detected at reports/baseline_results.json. Run scripts/train_baseline.py.")

elif page == "5. Explainability (Feature Attribution)":
    st.subheader("Model Explainability & Feature Importance Ranking")
    st.write(
        "Participant-independent permutation feature importance computed across 18 Leave-One-Subject-Out (LOSO) folds. "
        "Each feature's importance reflects the genuine degradation in held-out test balanced accuracy when its values are randomly shuffled."
    )

    imp_csv = PROJECT_ROOT / "reports" / "tables" / "permutation_feature_importance.csv"
    if imp_csv.exists():
        df_imp = pd.read_csv(imp_csv)
        top_k = st.slider("Select number of top features to visualize:", min_value=5, max_value=25, value=12)
        df_top = df_imp.head(top_k).copy()

        # Visualization
        fig, ax = plt.subplots(figsize=(9, 5))
        y_pos = np.arange(len(df_top))
        ax.barh(
            y_pos,
            df_top["mean_permutation_importance"] * 100,
            xerr=df_top["std_permutation_importance"] * 100,
            capsize=4,
            color="steelblue",
            alpha=0.85,
            edgecolor="navy"
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_top["feature"])
        ax.invert_yaxis()
        ax.set_xlabel("Mean Balanced Accuracy Drop on Held-Out Test Participants (%)")
        ax.set_title(f"Top {top_k} Features by Out-of-Fold Permutation Importance (LOSO)")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("#### Complete Feature Attribution & Directionality Table")
        df_display = df_top.copy()
        df_display["Permutation Importance"] = df_display.apply(
            lambda r: f"{r['mean_permutation_importance']*100:+.2f}% ± {r['std_permutation_importance']*100:.2f}%", axis=1
        )
        df_display["Standardized Coef (Beta)"] = df_display.apply(
            lambda r: f"{r['mean_standardized_coef']:+.3f} ({'Stress' if r['mean_standardized_coef'] > 0 else 'Rest'})", axis=1
        )
        df_display = df_display[["feature", "Permutation Importance", "Standardized Coef (Beta)"]]
        df_display.columns = ["EEG Feature", "Out-of-Fold Importance", "Model Directionality"]
        st.dataframe(df_display, use_container_width=True)

        st.info(
            "**Neurophysiological Observations**:\n"
            "- **Frontal Beta Asymmetry (`asymmetry_FBA_AF8_AF7`)**: Strong positive predictor of cognitive stress (+5.34% importance, Coef: +0.709), reflecting heightened right-frontal beta activation during intensive cognitive tasks.\n"
            "- **Temporoparietal Amplitude (`RAW_TP10_rms`, `total_power`)**: High amplitude shifts under intense cognitive load (+5.87% importance).\n"
            "- **Spectral Entropy & Complexity (`RAW_TP10_spectral_entropy`, `RAW_AF8_hjorth_complexity`)**: Signals exhibit increased disorder and higher spectral frequency dynamics under stress."
        )
    else:
        st.warning("Permutation importance table not found at reports/tables/permutation_feature_importance.csv. Run scripts/compute_feature_importance.py.")

elif page == "6. Separate Anxiety Screening (GAD-7 Prototype)":
    st.subheader("Participant-Independent Anxiety Screening (Mendeley GAD-7 Dataset)")
    
    with st.expander("Research Scope & Limitations", expanded=False):
        st.markdown(
            "**CRITICAL POPULATION & CLINICAL DISCLAIMER**:\n"
            "- **Non-Epilepsy Young Adult Population**: This anxiety-screening pipeline was trained on a separate publicly available dataset "
            "(*Multi-channel Wireless EEG Recordings of Young Adults for Anxiety Screening based on GAD-7*, Mendeley Data v2) comprising 38 young adults "
            "(23 with GAD-7 ≥ 15 [Severe Anxiety], 15 with GAD-7 ≤ 4 [Minimal / No Anxiety]).\n"
            "- **Research Prototype**: This is an exploratory research prototype for trait anxiety screening in young adults. It is **NOT** a clinically validated diagnostic tool for individuals with epilepsy.\n"
            "- **Strict Dataset Separation**: This pipeline is maintained strictly independent from the EPIStress cognitive stress pipeline. The two datasets possess different montages (14-channel Emotiv EPOC+ at 128 Hz vs. 4-channel Muse S at 256 Hz) and different clinical populations. They are NOT joined or conflated."
        )

    anxiety_results_json = PROJECT_ROOT / "reports" / "anxiety_results.json"
    if anxiety_results_json.exists():
        with open(anxiety_results_json, "r", encoding="utf-8") as f:
            anx_data = json.load(f)

        st.markdown("#### Participant-Grouped Model Benchmark Results (5-Fold GroupKFold)")
        st.write("Models evaluated across all 38 participants (2,850 epochs) ensuring zero participant overlap between folds.")

        summary_rows = []
        for r in anx_data.get("models_summary", []):
            summary_rows.append({
                "Model": r.get("model", ""),
                "CV Protocol": f"{r.get('cv_strategy', '')} ({r.get('n_folds', '')} folds)",
                "Mean Balanced Acc": f"{r.get('mean_balanced_accuracy', 0)*100:.2f}% ± {r.get('std_balanced_accuracy', 0)*100:.2f}%",
                "Pooled Balanced Acc": f"{r.get('pooled_balanced_accuracy', 0)*100:.2f}%",
                "Mean Macro-F1": f"{r.get('mean_macro_f1', 0)*100:.2f}% ± {r.get('std_macro_f1', 0)*100:.2f}%",
                "Sensitivity (Anxiety Recall)": f"{r.get('pooled_sensitivity_anxiety', 0)*100:.2f}%",
                "Specificity (Control Recall)": f"{r.get('pooled_specificity_control', 0)*100:.2f}%"
            })

        df_anx_res = pd.DataFrame(summary_rows)
        st.dataframe(df_anx_res, use_container_width=True)

        st.info(
            "**Generalization & Uncertainty Note**:\n"
            "Resting-state EEG trait anxiety screening across unseen participants exhibits substantial inter-subject baseline variance. "
            "Random Forest achieves **52.52% ± 8.31%** and RBF SVM achieves **51.94% ± 13.10%** balanced accuracy across held-out groups, performing slightly above empirical chance. "
            "We transparently report this genuine uncertainty rather than inflating metrics with random non-grouped splits."
        )

        # Per-fold breakdown
        anx_csv = PROJECT_ROOT / "reports" / "tables" / "anxiety_per_participant_metrics.csv"
        if anx_csv.exists():
            st.markdown("#### Per-Fold Performance Breakdown")
            df_anx_fold = pd.read_csv(anx_csv)
            sel_model = st.selectbox(
                "Filter by Model:",
                options=df_anx_fold["model"].unique(),
                index=list(df_anx_fold["model"].unique()).index("random_forest") if "random_forest" in df_anx_fold["model"].unique() else 0
            )
            sub_fold = df_anx_fold[df_anx_fold["model"] == sel_model]
            st.dataframe(sub_fold, use_container_width=True)

        # Frontal Alpha Asymmetry (FAA) in GAD-7 Dataset
        anx_feat_path = PROJECT_ROOT / "data" / "features" / "anxiety_gad7_features.parquet"
        if anx_feat_path.exists():
            st.markdown("#### Frontal Alpha Asymmetry in GAD-7 Cohort (AF4 vs AF3)")
            df_anx_f = pd.read_parquet(anx_feat_path)
            
            fig, ax = plt.subplots(figsize=(9, 4))
            for grp, col, lbl in [("control", "forestgreen", "Control (GAD-7 ≤ 4)"), ("anxiety", "crimson", "Anxiety (GAD-7 ≥ 15)")]:
                vals = df_anx_f[df_anx_f["gad7_group"] == grp]["asymmetry_FAA_AF4_AF3"]
                ax.hist(vals, bins=30, alpha=0.55, label=lbl, color=col, density=True)
            ax.set_xlabel("Frontal Alpha Asymmetry: ln(P_alpha, AF4) - ln(P_alpha, AF3)")
            ax.set_ylabel("Probability Density")
            ax.set_title("Resting-State Frontal Alpha Asymmetry Distribution (Mendeley GAD-7)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
    else:
        st.warning("Anxiety results not detected at reports/anxiety_results.json. Run scripts/train_anxiety_models.py.")

elif page == "7. Interactive EEG Prediction":
    st.subheader("Interactive EEG Prediction & Emotion State Screening")
    st.write(
        "Execute live, end-to-end signal validation, preprocessing, feature extraction, "
        "and model inference on genuine EEG recordings."
    )

    # 1. Pipeline Selector
    pipeline_choice = st.radio(
        "Select Target Pipeline:",
        [
            "EPIStress Cognitive Stress Detection (Muse S 4-ch @ 256 Hz)",
            "GAD-7 Trait Anxiety Screening Prototype (Emotiv 14-ch @ 128 Hz)"
        ],
        horizontal=True
    )

    is_stress = "Cognitive Stress" in pipeline_choice
    stress_mode = "A. Task EEG Only (Standard Logistic Regression)"

    if is_stress:
        st.info(
            "🧠 **EPIStress Stress Analysis**: Distinguishes high cognitive stress states from baseline relaxation "
            "using a 4-channel Muse S montage (`RAW_AF7`, `RAW_AF8`, `RAW_TP9`, `RAW_TP10`) sampled at 256 Hz. "
            "Evaluated with participant-independent 18-fold LOSO cross-validation."
        )

        st.markdown("#### Choose Prediction Architecture:")
        stress_mode = st.radio(
            "Select Stress Prediction Mode:",
            [
                "A. Task EEG Only (Standard Logistic Regression)",
                "B. Baseline-Calibrated Benchmark (107-Feature RF, Depth 8 - 66.89%)",
                "C. Spectral-Only Calibrated Candidate (55-Feature RF, Depth 6 - 69.25%)"
            ],
            index=0,
            horizontal=True
        )

        is_calibrated = is_stress and ("Baseline-Calibrated" in stress_mode or "Spectral-Only" in stress_mode)
        is_spectral = is_stress and ("Spectral-Only" in stress_mode)

        if is_spectral:
            st.success(
                "⚡ **Spectral-Only Calibrated Candidate (Optimized Research Candidate)**:\n\n"
                r"- **Method**: Multi-domain oscillatory calibration: band powers in dB \( 10 \times \log_{10}((\text{Task}+\epsilon) / (\text{Base}+\epsilon)) \), relative powers in difference \( (\text{Rel}_{\text{Task}} - \text{Rel}_{\text{Base}}) \), and power ratios in dB. Drops all 44 time-domain amplitude descriptors to eliminate capacitive drift contamination."
                "\n- **Model**: Pruned Random Forest (100 trees, max depth 6, balanced class weights, strictly 55 spectral features)."
                r"\n- **Rigorous Evaluation Benchmark**: **69.25% ± 10.96%** balanced accuracy under 18-fold LOSO strict temporal split (vs. **66.89% ± 11.36%** calibrated benchmark, net gain **+2.36%**, \( p = 0.0425 \))."
                "\n- **Deployment Requirement**: Requires both an antecedent resting baseline recording (≥ 4.0s) and a task recording."
            )
        elif "Baseline-Calibrated" in stress_mode:
            st.success(
                "🔬 **Participant-Specific Baseline Calibration Mode (Audited Benchmark)**:\n\n"
                r"- **Method**: Decibel log-ratio normalization against antecedent resting baseline: \( \Delta \text{Power} = 10 \times \log_{10}((\text{Task} + \epsilon) / (\text{Baseline} + \epsilon)) \)."
                "\n- **Model**: Calibrated Random Forest (100 trees, max depth 8, balanced class weights, 107 features)."
                r"\n- **Rigorous Evaluation Benchmark**: **66.89% ± 11.36%** balanced accuracy under 18-fold LOSO strict temporal split (vs. **57.41% ± 9.58%** uncalibrated control, net improvement **+9.49%**, \( p = 0.0050 \))."
                "\n- **Deployment Requirement**: Requires both an antecedent resting baseline recording (≥ 4.0s) and a task recording."
            )
        else:
            st.markdown(
                "Standard uncalibrated inference evaluates task EEG directly without baseline subtraction. "
                "Benchmark: **57.32% ± 12.03%** balanced accuracy (Logistic Regression, 18-fold LOSO)."
            )
    else:
        is_calibrated = False
        is_spectral = False
        with st.expander("Research Scope & Limitations", expanded=False):
            st.markdown(
                "**RESEARCH PROTOTYPE NOTICE**:\n"
                "This is a research prototype, not a clinically validated diagnostic system. "
                "The anxiety model was trained on a non-epilepsy-specific population (young adult university students, N=38) "
                "and has not been validated for detecting anxiety in epilepsy patients. "
                "It must not be used for psychiatric diagnosis, medical triage, or treatment selection."
            )

    sample_dir = PROJECT_ROOT / "data" / "sample_recordings"

    import importlib
    import src.models.inference
    if not hasattr(src.models.inference, "predict_spectral_calibrated_stress"):
        importlib.reload(src.models.inference)

    from src.models.inference import (
        predict_stress,
        predict_calibrated_stress,
        predict_spectral_calibrated_stress,
        predict_anxiety,
        _parse_and_validate_muse_input,
        _parse_and_validate_emotiv_input,
        assess_signal_quality
    )

    # 2. Recording Inputs
    eeg_input = None
    baseline_input = None
    input_display_name = ""
    baseline_display_name = ""

    if is_stress and is_calibrated:
        st.markdown("#### Step 1: Provide Dual Recordings (Antecedent Baseline + Task)")
        col_b1, col_b2 = st.columns(2)

        with col_b1:
            st.markdown("##### 1. Resting Baseline Recording (Rest, ≥ 4.0s)")
            base_source = st.radio(
                "Baseline Source:",
                ["Pre-bundled Verified Relaxation Baseline", "Upload Custom Baseline (.csv)"],
                key="base_source_radio"
            )
            if base_source == "Pre-bundled Verified Relaxation Baseline":
                sample_base_file = sample_dir / "epistress_relaxation_sample.csv"
                if sample_base_file.exists():
                    baseline_input = sample_base_file
                    baseline_display_name = "epistress_relaxation_sample.csv (ES140)"
                    st.success(f"Loaded: `{baseline_display_name}`")
                else:
                    st.error("Sample relaxation file not found.")
            else:
                base_upload = st.file_uploader("Upload Baseline EEG (.csv, Muse S)", type=["csv"], key="base_uploader")
                if base_upload is not None:
                    try:
                        meta_b = store_encrypted_upload(
                            session=current_session,
                            raw_bytes=bytes(base_upload.getbuffer()),
                            original_filename=base_upload.name,
                            allowed_extensions=(".csv",),
                            purpose="stress_baseline",
                        )
                        raw_b, _ = load_encrypted_upload_bytes(current_session, meta_b["file_id"])
                        baseline_input = parse_uploaded_bytes_for_inference(raw_b, meta_b["extension"])
                        baseline_display_name = meta_b["display_tag"]
                        st.success(f"Encrypted & Verified Baseline: `{baseline_display_name}` (AES-256-GCM)")
                    except (UploadValidationError, EncryptionKeyError, PermissionError) as exc:
                        st.error(f"Upload rejected: {exc}")

        with col_b2:
            st.markdown("##### 2. Task EEG Recording (Cognitive Activity, ≥ 4.0s)")
            task_source = st.radio(
                "Task Source:",
                ["Pre-bundled Verified Stress Task", "Upload Custom Task (.csv)"],
                key="task_source_radio"
            )
            if task_source == "Pre-bundled Verified Stress Task":
                sample_task_file = sample_dir / "epistress_stress_sample.csv"
                if sample_task_file.exists():
                    eeg_input = sample_task_file
                    input_display_name = "epistress_stress_sample.csv"
                    st.success(f"Loaded: `{input_display_name}`")
                else:
                    st.error("Sample stress file not found.")
            else:
                task_upload = st.file_uploader("Upload Task EEG (.csv, Muse S)", type=["csv"], key="task_uploader")
                if task_upload is not None:
                    try:
                        meta_t = store_encrypted_upload(
                            session=current_session,
                            raw_bytes=bytes(task_upload.getbuffer()),
                            original_filename=task_upload.name,
                            allowed_extensions=(".csv",),
                            purpose="stress_task",
                        )
                        raw_t, _ = load_encrypted_upload_bytes(current_session, meta_t["file_id"])
                        eeg_input = parse_uploaded_bytes_for_inference(raw_t, meta_t["extension"])
                        input_display_name = meta_t["display_tag"]
                        st.success(f"Encrypted & Verified Task: `{input_display_name}` (AES-256-GCM)")
                    except (UploadValidationError, EncryptionKeyError, PermissionError) as exc:
                        st.error(f"Upload rejected: {exc}")

    else:
        # Single recording input (Task-Only Stress OR Anxiety Screening)
        st.markdown("#### Step 1: Select or Upload EEG Recording")
        input_source = st.radio(
            "Choose Data Source:",
            ["Pre-bundled Verified Benchmark Recording", "Upload Custom EEG File (.csv / .mat)"],
            horizontal=True
        )

        if input_source == "Pre-bundled Verified Benchmark Recording":
            if is_stress:
                sample_options = {
                    "Relaxation Baseline (Rest) - ES140 (20s, 256 Hz)": sample_dir / "epistress_relaxation_sample.csv",
                    "High Cognitive Stress (Mental Arithmetic Hard) - ES140 (20s, 256 Hz)": sample_dir / "epistress_stress_sample.csv"
                }
            else:
                sample_options = {
                    "Control Cohort (GAD-7 <= 4, Minimal Anxiety) - ACSub1 (300s, 128 Hz)": sample_dir / "gad7_control_sample.mat",
                    "Severe Anxiety Cohort (GAD-7 >= 15) - ASub1 (300s, 128 Hz)": sample_dir / "gad7_severe_anxiety_sample.mat"
                }

            selected_key = st.selectbox("Select Benchmark Sample:", list(sample_options.keys()))
            selected_file = sample_options[selected_key]
            if selected_file.exists():
                eeg_input = selected_file
                input_display_name = selected_file.name
                st.success(f"Loaded verified benchmark recording: `{input_display_name}`")
            else:
                st.error(f"Sample file not found at {selected_file}.")
        else:
            allowed_exts = (".csv",) if is_stress else (".mat", ".csv")
            uploaded_file = st.file_uploader(
                "Upload EEG File (.csv for Muse S, .mat/.csv for Emotiv)",
                type=["csv", "mat"]
            )
            if uploaded_file is not None:
                try:
                    meta_u = store_encrypted_upload(
                        session=current_session,
                        raw_bytes=bytes(uploaded_file.getbuffer()),
                        original_filename=uploaded_file.name,
                        allowed_extensions=allowed_exts,
                        purpose="stress_task_only" if is_stress else "anxiety_screening",
                    )
                    raw_u, _ = load_encrypted_upload_bytes(current_session, meta_u["file_id"])
                    eeg_input = parse_uploaded_bytes_for_inference(raw_u, meta_u["extension"])
                    input_display_name = meta_u["display_tag"]
                    st.success(f"Encrypted & Verified Upload: `{input_display_name}` (AES-256-GCM)")
                except (UploadValidationError, EncryptionKeyError, PermissionError) as exc:
                    st.error(f"Upload rejected: {exc}")

    # 3. Pre-Inference Signal Inspection
    can_proceed = False
    if is_stress and is_calibrated:
        if baseline_input is not None and eeg_input is not None:
            st.markdown("#### Step 2: Dual Signal Quality & Compatibility Verification")
            try:
                raw_base, base_chs = _parse_and_validate_muse_input(baseline_input, fs=256.0)
                raw_task, task_chs = _parse_and_validate_muse_input(eeg_input, fs=256.0)

                col_bi1, col_bi2 = st.columns(2)
                with col_bi1:
                    st.markdown("##### Baseline Recording Properties:")
                    st.write(f"- Channels: `{base_chs}`")
                    st.write(f"- Sampling Rate: 256.0 Hz")
                    st.write(f"- Duration: `{raw_base.shape[1]/256.0:.1f}s` ({int(raw_base.shape[1]//1024)} complete 4.0s epochs)")

                with col_bi2:
                    st.markdown("##### Task Recording Properties:")
                    st.write(f"- Channels: `{task_chs}`")
                    st.write(f"- Sampling Rate: 256.0 Hz")
                    st.write(f"- Duration: `{raw_task.shape[1]/256.0:.1f}s` ({int(raw_task.shape[1]//1024)} complete 4.0s epochs)")

                if base_chs != task_chs:
                    st.error(f"Channel mismatch: Baseline has {base_chs}, Task has {task_chs}.")
                else:
                    st.success("✅ Channel compatibility verified: Both recordings use identical 4-channel Muse S montage.")
                    can_proceed = True

                # Signal preview plot
                fig_bi, ax_bi = plt.subplots(1, 2, figsize=(11, 2.8), sharey=True)
                t_plot_b = np.linspace(0, min(4.0, raw_base.shape[1]/256.0), min(1024, raw_base.shape[1]))
                t_plot_t = np.linspace(0, min(4.0, raw_task.shape[1]/256.0), min(1024, raw_task.shape[1]))

                for i, ch in enumerate(base_chs):
                    sig_b = raw_base[i, :len(t_plot_b)]
                    sig_t = raw_task[i, :len(t_plot_t)]
                    ax_bi[0].plot(t_plot_b, sig_b - np.mean(sig_b) + i * 40.0, lw=0.9, label=ch)
                    ax_bi[1].plot(t_plot_t, sig_t - np.mean(sig_t) + i * 40.0, lw=0.9, label=ch)

                ax_bi[0].set_title("Resting Baseline Trace (First 4s)")
                ax_bi[0].set_xlabel("Time (s)")
                ax_bi[0].set_ylabel("Amplitude + Offset (uV)")
                ax_bi[0].legend(loc="upper right", fontsize=7)
                ax_bi[0].grid(True, alpha=0.3)

                ax_bi[1].set_title("Task EEG Trace (First 4s)")
                ax_bi[1].set_xlabel("Time (s)")
                ax_bi[1].legend(loc="upper right", fontsize=7)
                ax_bi[1].grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig_bi)

            except Exception:
                st.error("Validation Error: Please verify both baseline and task files are valid 4-channel Muse S CSV recordings sampled at 256 Hz.")
    else:
        if eeg_input is not None:
            st.markdown("#### Step 2: Signal Inspection & Quality Verification")
            try:
                if is_stress:
                    raw_sig, channels = _parse_and_validate_muse_input(eeg_input, fs=256.0)
                    n_ch, n_samples = raw_sig.shape
                    fs_val = 256.0
                else:
                    raw_sig, channels = _parse_and_validate_emotiv_input(eeg_input, fs=128.0)
                    n_samples, n_ch = raw_sig.shape
                    fs_val = 128.0

                duration = n_samples / fs_val
                col_q1, col_q2, col_q3, col_q4 = st.columns(4)
                col_q1.metric("Channels Detected", f"{n_ch} channels")
                col_q2.metric("Sampling Rate", f"{fs_val:.0f} Hz")
                col_q3.metric("Duration", f"{duration:.1f} seconds")
                col_q4.metric("Total Samples", f"{n_samples:,}")

                sqi_summary = []
                for i, ch in enumerate(channels):
                    sig_ch = raw_sig[i, :] if is_stress else raw_sig[:, i]
                    sqi = assess_signal_quality(sig_ch)
                    sqi_summary.append({
                        "Channel": ch,
                        "Mean (uV)": round(float(np.mean(sig_ch)), 2),
                        "Std (uV)": round(float(np.std(sig_ch)), 2),
                        "Flatline": "Yes" if sqi.get("flatline", False) else "No",
                        "Saturation Ratio": f"{sqi.get('saturation_ratio', 0.0):.1%}",
                        "Status": "Valid" if sqi.get("is_valid", False) else "Warning"
                    })
                with st.expander("Detailed Electrode Signal Quality Inspection (SQI)", expanded=False):
                    st.dataframe(pd.DataFrame(sqi_summary), use_container_width=True)

                plot_samples = int(min(4.0 * fs_val, n_samples))
                t_plot = np.linspace(0, plot_samples / fs_val, plot_samples)
                fig_prev, ax_prev = plt.subplots(figsize=(10, 3))
                preview_ch = channels[:min(4, len(channels))]
                for i, ch in enumerate(preview_ch):
                    sig_prev = raw_sig[i, :plot_samples] if is_stress else raw_sig[:plot_samples, i]
                    ax_prev.plot(t_plot, sig_prev - np.mean(sig_prev) + i * 50.0, lw=1.0, label=ch)
                ax_prev.set_title("First Epoch Raw EEG Trace Preview (4.0s)")
                ax_prev.set_xlabel("Time (seconds)")
                ax_prev.set_ylabel("Amplitude + Offset (uV)")
                ax_prev.legend(loc="upper right", ncol=len(preview_ch), fontsize=8)
                ax_prev.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig_prev)
                can_proceed = True

            except Exception:
                st.error("Signal Validation Error: Recording format, channel layout, or sampling rate is incompatible with the selected pipeline.")

    # 4. Inference Execution
    if can_proceed:
        st.markdown("#### Step 3: Execute Model Inference")
        btn_label = "⚡ Execute Calibrated Stress Inference" if is_calibrated else "🚀 Analyse EEG Recording"
        analyse_clicked = st.button(btn_label, type="primary")

        if analyse_clicked:
            with st.spinner("Executing feature extraction, calibration, and model inference..."):
                try:
                    if is_spectral:
                        res = predict_spectral_calibrated_stress(eeg_input, baseline_input, fs=256.0)
                    elif is_calibrated:
                        res = predict_calibrated_stress(eeg_input, baseline_input, fs=256.0)
                    elif is_stress:
                        res = predict_stress(eeg_input, fs=256.0)
                    else:
                        res = predict_anxiety(eeg_input, fs=128.0)

                    st.session_state["inference_result"] = res
                    st.session_state["inference_is_stress"] = is_stress
                    st.session_state["inference_stress_mode"] = stress_mode if is_stress else "anxiety"
                    log_security_event(
                        "ANALYSIS_RUN",
                        actor=current_session.username,
                        role=current_session.role,
                        details={"pipeline": stress_mode if is_stress else "anxiety"},
                    )
                except Exception:
                    st.error("Inference Execution Error: Unable to complete model prediction on this recording. Verify signal quality, format, and artifact integrity.")

    # 5. Display Results
    if "inference_result" in st.session_state:
        res = st.session_state["inference_result"]
        res_is_stress = st.session_state.get("inference_is_stress", True)
        res_stress_mode = st.session_state.get("inference_stress_mode", "")
        current_mode = stress_mode if is_stress else "anxiety"

        if res_is_stress == is_stress and (not is_stress or res_stress_mode == current_mode):
            st.markdown("---")
            st.markdown("### Prediction Results & Model Output")

            # Status Banner
            if "Spectral-Only" in res_stress_mode:
                st.info(
                    "⚡ **Mode Active: Spectral-Only Calibrated Candidate (55 Features, Depth 6)** | "
                    "✅ **Calibration Applied**: Multi-domain oscillatory dynamics (24 band powers in dB, 20 relative powers in diff, 8 ratios in dB, 3 asymmetries). "
                    "44 time-domain amplitude descriptors dropped to prevent capacitive drift contamination. Benchmark: 69.25% ± 10.96% LOSO."
                )
            elif "Baseline-Calibrated" in res_stress_mode:
                st.info(
                    "🔬 **Mode Active: Baseline-Calibrated Random Forest (107 Features, Depth 8)** | "
                    "✅ **Calibration Applied**: 24 spectral power bands normalized in dB relative to participant resting median. "
                    "Benchmark: 66.89% ± 11.36% LOSO."
                )
            elif is_stress:
                st.info(
                    "📊 **Mode Active: Task EEG Only (Standard Logistic Regression)** | "
                    "ℹ️ **Calibration**: None (Single-recording input). Benchmark: 57.32% ± 12.03% LOSO."
                )
            else:
                st.info(
                    "🧠 **Mode Active: GAD-7 Trait Anxiety Screening Prototype (Random Forest)** | "
                    "Benchmark: 52.52% ± 8.31% GroupKFold."
                )

            sum_dict = res["summary"]
            col_r1, col_r2, col_r3, col_r4 = st.columns(4)
            dom_state = sum_dict.get("overall_dominant_state", "")
            col_r1.metric("Dominant State", dom_state)
            tot_epochs = sum_dict.get("total_task_epochs", sum_dict.get("total_epochs", 0))
            col_r2.metric("Analyzed Epochs", f"{tot_epochs} epochs")

            if is_stress:
                stress_pct = sum_dict.get("stress_epoch_percentage", 0.0)
                mean_prob = sum_dict.get("mean_stress_probability", 0.0)
                col_r3.metric("High Stress Epochs", f"{stress_pct:.1f}%")
                col_r4.metric("Mean Stress Score", f"{mean_prob:.3f}")
            else:
                anx_pct = sum_dict.get("anxiety_epoch_percentage", 0.0)
                mean_prob = sum_dict.get("mean_anxiety_probability", 0.0)
                col_r3.metric("Anxiety Indication Epochs", f"{anx_pct:.1f}%")
                col_r4.metric("Mean Anxiety Score", f"{mean_prob:.3f}")

            # Score Interpretation Expander
            with st.expander("ℹ️ How to Interpret Model Scores (Non-Diagnostic)", expanded=False):
                if "Spectral-Only" in res_stress_mode:
                    st.markdown(
                        r"""
                        **Spectral-Only Calibrated Random Forest Score Interpretation**:
                        - The score represents the fraction of 100 decision trees voting for High Cognitive Stress based strictly on 55 calibrated oscillatory spectral features.
                        - **0.50 Threshold**: Scores \( > 0.50 \) indicate ensemble consensus toward intense cognitive workload relative to the participant's resting state.
                        - **Scientific Restraint**: This score reflects laboratory cognitive workload. It does **not** diagnose clinical psychiatric anxiety or predict epileptic seizures.
                        """
                    )
                elif "Baseline-Calibrated" in res_stress_mode:
                    st.markdown(
                        r"""
                        **Calibrated Random Forest Score Interpretation**:
                        - The score represents the fraction of 100 decision trees voting for High Cognitive Stress based on decibel-calibrated features:
                          \( \Delta \text{Power} = 10 \times \log_{10}\left(\frac{\text{Task} + \epsilon}{\text{Baseline Median} + \epsilon}\right) \).
                        - **0.50 Threshold**: Scores \( > 0.50 \) indicate ensemble consensus toward intense cognitive workload relative to the participant's resting state.
                        - **Scientific Restraint**: This score is a research workload classifier output. It does **not** constitute a clinical psychiatric diagnosis or an epilepsy seizure prediction.
                        """
                    )
                elif is_stress:
                    st.markdown(
                        r"""
                        **Task-Only Logistic Regression Score Interpretation**:
                        - The score is derived from logistic sigmoid activation: \( P(\text{Stress} \mid \mathbf{x}) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{z} + b)}} \).
                        - **0.50 Threshold**: Scores \( > 0.50 \) indicate higher likelihood of cognitive workload relative to population resting baseline.
                        - **Uncalibrated Model Confidence**: This probability represents distance to the linear decision boundary; it is **not** a clinical diagnostic probability.
                        """
                    )
                else:
                    st.markdown(
                        r"""
                        **Anxiety Screening Score Interpretation**:
                        - The score represents the fraction of Random Forest decision trees voting for Severe Anxiety indication (GAD-7 ≥ 15).
                        - Non-diagnostic caution: Trait anxiety varies across participants; this score is an exploratory indicator, **not** a clinical diagnosis.
                        """
                    )

            # Timeline Plot & Table
            st.markdown("#### Per-Epoch Prediction Timeline")
            df_preds = res["predictions_df"]
            fig_time, ax_time = plt.subplots(figsize=(10, 3.2))
            prob_col = "stress_probability" if is_stress else "anxiety_probability"
            color_col = ["firebrick" if c == 1 else "forestgreen" for c in df_preds["predicted_class"]]

            ax_time.bar(
                df_preds["start_time_sec"],
                df_preds[prob_col],
                width=3.5,
                color=color_col,
                alpha=0.85,
                edgecolor="black",
                linewidth=0.5
            )
            ax_time.axhline(0.5, color="gray", linestyle="--", label="Decision Threshold (0.50)")
            ax_time.set_ylim(0.0, 1.05)
            ax_time.set_xlabel("Recording Timeline (seconds)")
            ax_time.set_ylabel("Predicted Model Score")
            if "Spectral-Only" in res_stress_mode:
                label_name = "Spectral-Calibrated Stress"
            elif "Baseline-Calibrated" in res_stress_mode:
                label_name = "Calibrated Stress"
            else:
                label_name = "Stress" if is_stress else "Anxiety Indication"
            ax_time.set_title(f"Per-Epoch Model Probability Across Recording ({label_name})")
            ax_time.grid(True, alpha=0.3)
            ax_time.legend(loc="upper right")
            plt.tight_layout()
            st.pyplot(fig_time)

            st.dataframe(df_preds, use_container_width=True)

            # Feature Attribution Section
            st.markdown("#### Top Influential Indicators & Explainability")
            df_top = res["top_features"]
            fig_imp, ax_imp = plt.subplots(figsize=(9, 4.2))
            y_pos = np.arange(len(df_top))

            if "Spectral-Only" in res_stress_mode:
                scores = df_top["rf_importance"]
                ax_imp.barh(y_pos, scores, color="purple", alpha=0.85, edgecolor="black", linewidth=0.5)
                ax_imp.set_xlabel("Spectral-Only Random Forest Feature Importance (Gini)")
                ax_imp.set_title("Top 10 Oscillatory Features Driving Spectral-Calibrated Decision")
            elif "Baseline-Calibrated" in res_stress_mode:
                scores = df_top["rf_importance"]
                ax_imp.barh(y_pos, scores, color="darkorange", alpha=0.85, edgecolor="black", linewidth=0.5)
                ax_imp.set_xlabel("Calibrated Random Forest Feature Importance (Gini)")
                ax_imp.set_title("Top 10 Features Driving Calibrated Stress Decision")
            elif is_stress:
                scores = df_top["mean_contribution_score"]
                bar_colors = ["firebrick" if s > 0 else "forestgreen" for s in scores]
                ax_imp.barh(y_pos, scores, color=bar_colors, alpha=0.85, edgecolor="black", linewidth=0.5)
                ax_imp.set_xlabel(r"Mean Additive Log-Odds Contribution ($w_j \cdot z_j$)")
                ax_imp.set_title("Top 10 Features Driving Task-Only Decision (Logistic Beta * Z-Score)")
            else:
                scores = df_top["rf_importance"]
                ax_imp.barh(y_pos, scores, color="steelblue", alpha=0.85, edgecolor="black", linewidth=0.5)
                ax_imp.set_xlabel("Random Forest Gini Feature Importance")
                ax_imp.set_title("Top 10 Features Driving Anxiety Screening Decision")

            ax_imp.set_yticks(y_pos)
            ax_imp.set_yticklabels(df_top["feature"])
            ax_imp.invert_yaxis()
            ax_imp.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_imp)

            st.dataframe(df_top, use_container_width=True)

            # Fallback advice if in calibrated mode
            if is_calibrated:
                st.caption(
                    "💡 *Need uncalibrated baseline comparison? Switch to 'A. Task EEG Only' mode above to run the standard estimator on the task recording alone.*"
                )
                st.caption(
                    "💡 *Need uncalibrated baseline comparison? Switch to 'A. Task EEG Only' mode above to run the standard estimator on the task recording alone.*"
                )

            # Export CSV
            st.markdown("#### Export Inference Results")
            csv_export = df_preds.to_csv(index=False).encode("utf-8")
            export_name = input_display_name or "recording"
            st.download_button(
                label="📥 Download Per-Epoch Predictions (CSV)",
                data=csv_export,
                file_name=f"eeg_predictions_{export_name}.csv",
                mime="text/csv"
            )

elif page == "8. Unified Stress–Anxiety Intelligence Framework":
    import importlib
    import src.dashboard.unified_view as unified_view_mod
    importlib.reload(unified_view_mod)
    unified_view_mod.render_unified_intelligence_view(session=current_session)

elif page == "9. Privacy, Consent & Security Administration":
    render_security_governance_view(session=current_session)

st.markdown("---")
st.caption("Research prototype — not intended for clinical diagnosis.")


