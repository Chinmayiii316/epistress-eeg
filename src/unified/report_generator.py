"""
Combined Research Analysis Report Generator (Markdown & JSON) for the
Unified Stress-Anxiety EEG Intelligence Framework.
Clearly separates validated benchmarks, exploratory findings, live/demo outputs,
explainability attributions, reliability/uncertainty metrics, and clinical boundaries.
"""

from __future__ import annotations
from datetime import datetime, timezone
from typing import Dict, Any, Optional
import json
import pandas as pd

from src.unified.schema import PROJECT_TITLE, UNIFIED_CLINICAL_DISCLAIMER, MODEL_REGISTRY_INFO


def _df_to_md(df: pd.DataFrame, max_rows: int = 15) -> str:
    """Render a DataFrame cleanly as a GitHub-flavored Markdown table without requiring tabulate."""
    if df is None or len(df) == 0:
        return "_No data available._"
    sub = df.head(max_rows).copy()
    cols = [str(c) for c in sub.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in sub.iterrows():
        vals = [str(v) for v in row.values]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def generate_combined_markdown_report(
    unified_result: Optional[Dict[str, Any]] = None,
    feature_comparison_df: Optional[pd.DataFrame] = None,
    mtl_results: Optional[Dict[str, Any]] = None,
    map_state: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Generate a comprehensive, scientifically grounded Markdown research report
    combining dual-model analysis outputs, XAI, reliability/uncertainty, cross-domain
    feature statistics, and Multi-Task Learning / fusion ablation findings.
    """
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    parts = [
        f"# Unified Stress–Anxiety EEG Intelligence Analysis Report",
        "",
        f"**Project Title:** {PROJECT_TITLE}  ",
        f"**Generated:** {ts}  ",
        f"**Architecture:** Modular Dual-Model Analytical & Fusion Framework (Independent Preserved Estimators)",
        "",
        "> **CRITICAL SCIENTIFIC & CLINICAL DISCLAIMER**  ",
        f"> {UNIFIED_CLINICAL_DISCLAIMER}",
        "",
        "---",
        "",
        "## 1. Evidence Classification & Cohort Separation",
        "",
        "| Analytical Layer | Cohort & Hardware | Sample Size | Validation Status | Scope |",
        "| :--- | :--- | :--- | :--- | :--- |",
        "| **Epilepsy Cognitive Stress Pipeline** | EPIStress (Adults with Epilepsy, Muse S 4-ch @ 256 Hz) | N = 18 | Validated (18-fold LOSO Strict Temporal Split) | Cognitive stress task vs. rest baseline |",
        "| **Exploratory Anxiety Screening Pipeline** | Mendeley GAD-7 (Young Adult Students, NON-EPILEPSY, Emotiv 14-ch @ 128 Hz) | N = 38 | Exploratory (5-fold GroupKFold) | Resting-state trait anxiety screening (non-clinical) |",
        "| **Integrated Cross-Domain Analysis** | Scale-Harmonized Regional Representation | N = 18 + N = 38 (Disjoint) | Exploratory Research Findings | Comparative feature shifts, mapping & uncertainty |",
        "| **Multi-Task & Fusion Ablation Research** | Masked-Loss Shared Encoder + Dual Heads | Disjoint cohorts | Experimental Benchmark | Shared representation & transfer analysis |",
        "",
        "---",
        "",
        "## 2. Preserved Production Model Benchmarks",
        "",
        "| Model Pipeline | Hardware / Features | CV Protocol | Balanced Accuracy | Macro-F1 | Clinical Status |",
        "| :--- | :--- | :--- | :---: | :---: | :--- |",
    ]
    for key, info in MODEL_REGISTRY_INFO.items():
        parts.append(
            f"| {info['display_name']} | {info['hardware']} ({info['feature_count']} feats) | "
            f"{info['cv_protocol']} | {info['balanced_acc_mean']*100:.2f}% ± {info['balanced_acc_std']*100:.2f}% | "
            f"{info['macro_f1_mean']*100:.2f}% | {info['clinical_status']} |"
        )

    # Section 3: Live / Selected Dual-Model Analysis
    parts.extend(["", "---", "", "## 3. Unified Recording Analysis (Live Model Outputs)"])
    if unified_result is None:
        parts.append("_No recording analysis executed in this report export._")
    else:
        syn = unified_result.get("synthesis", {})
        parts.extend([
            f"- **Integration Mode:** `{syn.get('mode', 'unknown')}`",
            f"- **Pairing Status:** `{syn.get('pairing_status', 'unknown')}`",
            f"- **Joint Clinical Diagnosis Computed:** `False` (scientifically prohibited on unpaired cohorts)",
            f"- **System Synthesis:** {syn.get('pattern_summary', '')}",
            f"- **Governance Note:** {syn.get('governance_note', '')}",
        ])

        if unified_result.get("stress"):
            sb = unified_result["stress"]
            ss = sb["inference"]["summary"]
            su = sb["uncertainty"]
            sr = sb["reliability"]
            parts.extend([
                "",
                "### 3A. EPIStress Cognitive Stress Output",
                f"- **Input Recording:** `{sb.get('input_label', 'N/A')}` (Baseline: `{sb.get('baseline_label', 'None')}`)",
                f"- **Model:** {sb['registry_info']['display_name']}",
                f"- **Dominant Predicted State:** **{ss['overall_dominant_state']}**",
                f"- **Mean Stress Score (Uncalibrated):** `{ss['mean_stress_probability']:.4f}` ({ss['stress_epoch_percentage']:.1f}% high-stress epochs)",
                f"- **Uncertainty:** Predictive Entropy = `{su['mean_predictive_entropy_bits']:.4f} bits`, Temporal Std = `{su['temporal_std']:.4f}`, Borderline Epochs = `{su['borderline_epoch_pct']:.1f}%`, Ensemble Std = `{su['mean_ensemble_disagreement_std']}`",
                f"- **Signal Quality (SQI):** `{sb['sqi_summary']['valid_channels']}/{sb['sqi_summary']['total_channels']}` valid channels ({sb['sqi_summary']['quality_status']})",
                f"- **Reliability Tier:** **{sr['reliability_tier']}** — {sr['rationale']}",
                f"- **XAI Method:** {sb['xai']['method']} (max additivity error: `{sb['xai']['max_additivity_error']:.2e}`)",
                "",
                _df_to_md(sb["xai"]["top_attributions_df"], max_rows=10),
            ])
            if sb.get("map_projection"):
                mp = sb["map_projection"]
                parts.append(
                    f"\n- **Multidimensional Map Position (Descriptive):** Stress Axis = `{mp['stress_axis']:+.3f}`, "
                    f"Anxiety Axis = `{mp['anxiety_axis']:+.3f}` → _{mp['quadrant']}_"
                )

        if unified_result.get("anxiety"):
            ab = unified_result["anxiety"]
            a_sum = ab["inference"]["summary"]
            au = ab["uncertainty"]
            ar = ab["reliability"]
            parts.extend([
                "",
                "### 3B. Mendeley GAD-7 Exploratory Anxiety Output (NON-EPILEPSY COHORT MODEL)",
                f"- **Input Recording:** `{ab.get('input_label', 'N/A')}`",
                f"- **Model:** {ab['registry_info']['display_name']}",
                f"- **Dominant Predicted Group:** **{a_sum['overall_dominant_state']}**",
                f"- **Mean Anxiety Score (Uncalibrated):** `{a_sum['mean_anxiety_probability']:.4f}` ({a_sum['anxiety_epoch_percentage']:.1f}% anxiety-indication epochs)",
                f"- **Uncertainty:** Predictive Entropy = `{au['mean_predictive_entropy_bits']:.4f} bits`, Temporal Std = `{au['temporal_std']:.4f}`, Borderline Epochs = `{au['borderline_epoch_pct']:.1f}%`, Ensemble Std = `{au['mean_ensemble_disagreement_std']}`",
                f"- **Signal Quality (SQI):** `{ab['sqi_summary']['valid_channels']}/{ab['sqi_summary']['total_channels']}` valid channels ({ab['sqi_summary']['quality_status']})",
                f"- **Reliability Tier:** **{ar['reliability_tier']}** — {ar['rationale']}",
                f"- **XAI Method:** {ab['xai']['method']} (max additivity error: `{ab['xai']['max_additivity_error']:.2e}`)",
                "",
                _df_to_md(ab["xai"]["top_attributions_df"], max_rows=10),
            ])
            if ab.get("map_projection"):
                mp = ab["map_projection"]
                parts.append(
                    f"\n- **Multidimensional Map Position (Descriptive):** Stress Axis = `{mp['stress_axis']:+.3f}`, "
                    f"Anxiety Axis = `{mp['anxiety_axis']:+.3f}` → _{mp['quadrant']}_"
                )

        if syn.get("band_comparison_df") is not None:
            parts.extend([
                "",
                "### 3C. Side-by-Side Global Relative Band-Power Fingerprint",
                f"- **Spectral Profile Cosine Similarity:** `{syn['spectral_profile_cosine_similarity']:.4f}`",
                "",
                _df_to_md(syn["band_comparison_df"], max_rows=10),
            ])

    # Section 4: Joint Cross-Domain Feature Comparison
    parts.extend(["", "---", "", "## 4. Cross-Domain Harmonized Feature Analysis (Cohort Level)"])
    if map_state is not None:
        parts.append(
            f"- **Empirical Construct Vector Alignment:** Cosine similarity = `{map_state['construct_vector_cosine_similarity']:+.4f}` "
            f"(angle = `{map_state['construct_angle_deg']:.1f}°` between participant-level Stress contrast vector and Anxiety contrast vector in scale-invariant space)."
        )
    if feature_comparison_df is not None and len(feature_comparison_df) > 0:
        cat_counts = feature_comparison_df["marker_category"].value_counts().to_dict()
        parts.append(f"- **Feature Category Counts (|d| ≥ 0.30 criterion):** `{cat_counts}`")
        cols_keep = [
            "feature", "family", "stress_cohens_d_paired", "stress_q_fdr",
            "anxiety_cohens_d", "anxiety_q_fdr", "marker_category"
        ]
        avail = [c for c in cols_keep if c in feature_comparison_df.columns]
        parts.extend(["", _df_to_md(feature_comparison_df[avail], max_rows=15)])
    else:
        parts.append("_Cross-domain cohort comparison table not attached._")

    # Section 5: Multi-Task Learning, Fusion & Ablation Research
    parts.extend(["", "---", "", "## 5. Multi-Task Learning, Fusion & Ablation Experiments"])
    if mtl_results is not None:
        parts.append(f"- **Joint Paired Training Feasible:** `{mtl_results.get('joint_paired_training_feasible', False)}`")
        parts.append(f"- **Scientific Conclusion:** {mtl_results.get('summary_verdict', '')}")
        if mtl_results.get("stress_ablation"):
            parts.extend(["", "### 5A. Stress Task Ablation (EPIStress, Participant-Independent CV)"])
            parts.append(_df_to_md(pd.DataFrame(mtl_results["stress_ablation"]), max_rows=15))
        if mtl_results.get("anxiety_ablation"):
            parts.extend(["", "### 5B. Anxiety Screening Ablation (Mendeley GAD-7, Participant-Independent CV)"])
            parts.append(_df_to_md(pd.DataFrame(mtl_results["anxiety_ablation"]), max_rows=15))
        if mtl_results.get("zero_shot_transfer"):
            parts.extend(["", "### 5C. Cross-Domain Zero-Shot Transfer (Exploratory Construct Overlap)"])
            parts.append(_df_to_md(pd.DataFrame(mtl_results["zero_shot_transfer"]), max_rows=10))
    else:
        parts.append("_Run `scripts/experiment_unified_mtl_ablation.py` to populate MTL & ablation metrics._")

    parts.extend([
        "",
        "---",
        "",
        "## 6. Scientific Limitations & Next-Step Requirements",
        "1. **No Paired Epilepsy Anxiety Ground Truth:** Developing a clinically valid joint stress-and-anxiety model for epilepsy patients requires prospective collection of synchronized EEG + validated GAD-7 / STAI / clinician assessments within the *same* epilepsy cohort.",
        "2. **Hardware & Montage Heterogeneity:** Muse S (4 dry electrodes, 256 Hz) and Emotiv EPOC+ (14 wet electrodes, 128 Hz) differ in spatial coverage, reference impedance, and sampling rate; harmonization is exploratory.",
        "3. **Sample Size & Generalization Uncertainty:** N=18 (EPIStress) and N=38 (Mendeley) produce substantial inter-subject fold variance. Uncalibrated probability scores should never be interpreted as diagnostic certainty.",
    ])

    return "\n".join(parts) + "\n"


def generate_combined_json_report(
    unified_result: Optional[Dict[str, Any]] = None,
    feature_comparison_df: Optional[pd.DataFrame] = None,
    mtl_results: Optional[Dict[str, Any]] = None,
    map_state: Optional[Dict[str, Any]] = None,
) -> str:
    """Serialize structured combined research summary into clean JSON."""
    payload: Dict[str, Any] = {
        "project_title": PROJECT_TITLE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "disclaimer": UNIFIED_CLINICAL_DISCLAIMER,
        "preserved_models": MODEL_REGISTRY_INFO,
        "live_analysis": None,
        "cross_domain_summary": None,
        "mtl_ablation_summary": mtl_results,
    }

    if unified_result is not None:
        syn = dict(unified_result.get("synthesis", {}))
        if isinstance(syn.get("band_comparison_df"), pd.DataFrame):
            syn["band_comparison"] = syn.pop("band_comparison_df").to_dict(orient="records")

        live_dict: Dict[str, Any] = {
            "generated_at_utc": unified_result.get("generated_at_utc"),
            "synthesis": syn,
        }
        for dom in ["stress", "anxiety"]:
            bundle = unified_result.get(dom)
            if bundle is not None:
                live_dict[dom] = {
                    "input_label": bundle.get("input_label"),
                    "baseline_label": bundle.get("baseline_label"),
                    "model_key": bundle["model_key"],
                    "summary": bundle["inference"]["summary"],
                    "uncertainty": {
                        k: v for k, v in bundle["uncertainty"].items()
                        if not k.startswith("per_epoch_")
                    },
                    "sqi_summary": bundle["sqi_summary"],
                    "reliability": bundle["reliability"],
                    "xai_method": bundle["xai"]["method"],
                    "xai_max_additivity_error": bundle["xai"]["max_additivity_error"],
                    "xai_top_attributions": bundle["xai"]["top_attributions_df"].to_dict(orient="records"),
                    "map_projection": bundle.get("map_projection"),
                }
        payload["live_analysis"] = live_dict

    if feature_comparison_df is not None:
        cd: Dict[str, Any] = {
            "n_harmonized_features": int(len(feature_comparison_df)),
            "marker_category_counts": feature_comparison_df["marker_category"].value_counts().to_dict(),
            "top_features": feature_comparison_df.head(20).to_dict(orient="records"),
        }
        if map_state is not None:
            cd["construct_vector_cosine_similarity"] = map_state["construct_vector_cosine_similarity"]
            cd["construct_angle_deg"] = map_state["construct_angle_deg"]
            cd["pca_explained_variance_ratio"] = map_state["pca_explained_variance_ratio"]
        payload["cross_domain_summary"] = cd

    return json.dumps(payload, indent=2, default=str)
