"""
Unified Dual-Model Analytical & Fusion Orchestrator.
Sits cleanly above the preserved EPIStress stress pipelines and Mendeley GAD-7 anxiety pipeline.

Does NOT modify any trained models or feed incompatible hardware data into the wrong estimator.
Enriches each model's output with:
- Exact signed local XAI attributions (RF Tree-Path / Saabas & LR Log-Odds)
- Separate epistemic/entropy uncertainty & SQI reliability profiling
- Scale-harmonized canonical feature representation & frequency-band fingerprint
- Projection onto the 2D Multidimensional Stress-Anxiety Analytical Map
- Honest cross-model pairing / population governance status
"""

from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
import json
import numpy as np
import pandas as pd

from src.models.inference import (
    load_stress_pipeline,
    load_calibrated_stress_pipeline,
    load_spectral_calibrated_stress_pipeline,
    load_anxiety_pipeline,
    predict_stress,
    predict_calibrated_stress,
    predict_spectral_calibrated_stress,
    predict_anxiety,
    MUSE_S_FS,
    EMOTIV_FS,
)
from src.unified.schema import (
    PROJECT_TITLE,
    ANATOMICAL_REGION_MAP,
    EEG_BAND_NAMES,
    UNIFIED_CLINICAL_DISCLAIMER,
    MODEL_REGISTRY_INFO,
    harmonize_stress_features,
    harmonize_anxiety_features,
)
from src.unified.explainability import (
    compute_rf_treepath_attributions,
    compute_lr_logodds_attributions,
    compute_uncertainty_profile,
    compute_sqi_reliability,
    build_model_reliability_tier,
)
from src.unified.feature_analysis import (
    compute_cross_domain_feature_comparison,
    compute_band_region_patterns,
    compute_within_cohort_correlations,
    compute_subjective_correlations,
    compute_multidimensional_map,
    project_features_onto_map,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def load_unified_cohort_artifacts(project_root: Optional[Path] = None) -> Dict[str, Any]:
    """
    Load both feature tables and precomputed MTL/ablation report (if present)
    for cohort-level cross-domain analysis.
    """
    root = project_root or PROJECT_ROOT
    stress_path = root / "data" / "features" / "epistress_features.parquet"
    anx_path = root / "data" / "features" / "anxiety_gad7_features.parquet"
    mtl_path = root / "reports" / "unified_mtl_ablation_results.json"

    df_stress = pd.read_parquet(stress_path) if stress_path.exists() else None
    df_anxiety = pd.read_parquet(anx_path) if anx_path.exists() else None
    mtl_results = None
    if mtl_path.exists():
        with open(mtl_path, "r", encoding="utf-8") as f:
            mtl_results = json.load(f)

    return {
        "df_stress": df_stress,
        "df_anxiety": df_anxiety,
        "mtl_results": mtl_results,
    }


def _extract_region_band_fingerprint(harmonized_df: pd.DataFrame) -> pd.DataFrame:
    """Compute recording-level median relative band powers (4 regions x 5 frequency bands)."""
    regions = list(ANATOMICAL_REGION_MAP.keys())
    labels = [ANATOMICAL_REGION_MAP[r]["display_name"] for r in regions]
    mat = np.zeros((len(regions), len(EEG_BAND_NAMES)), dtype=np.float64)
    for i, r in enumerate(regions):
        for j, b in enumerate(EEG_BAND_NAMES):
            mat[i, j] = float(harmonized_df[f"{r}_rel_power_{b}"].median())
    return pd.DataFrame(mat, index=labels, columns=[b.capitalize() for b in EEG_BAND_NAMES])


def _enrich_stress_result(
    res: Dict[str, Any],
    stress_mode: str,
    map_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Attach exact signed XAI, uncertainty, reliability, band fingerprint, and map coords to stress result."""
    # Load matching pipeline for exact XAI & tree ensemble disagreement
    if stress_mode == "spectral_calibrated":
        pipe = load_spectral_calibrated_stress_pipeline()
        raw_df = res["raw_task_features_df"]
        model_df = res["features_df"]
        expected = pipe["feature_names"]
        X_raw = raw_df[expected].to_numpy(dtype=np.float64)
        X_model = model_df[expected].to_numpy(dtype=np.float64)
        X_scaled = pipe["scaler"].transform(X_model)
        xai = compute_rf_treepath_attributions(
            pipe["model"], X_scaled, expected, top_k=12,
            raw_feature_values=X_raw, baseline_reference=res.get("baseline_medians")
        )
    elif stress_mode == "baseline_calibrated":
        pipe = load_calibrated_stress_pipeline()
        raw_df = res["raw_task_features_df"]
        model_df = res["features_df"]
        expected = pipe["feature_names"]
        X_raw = raw_df[expected].to_numpy(dtype=np.float64)
        X_model = model_df[expected].to_numpy(dtype=np.float64)
        X_scaled = pipe["scaler"].transform(X_model)
        xai = compute_rf_treepath_attributions(
            pipe["model"], X_scaled, expected, top_k=12,
            raw_feature_values=X_raw, baseline_reference=res.get("baseline_medians")
        )
    else:
        pipe = load_stress_pipeline()
        raw_df = res["features_df"]
        expected = pipe["feature_names"]
        X_raw = raw_df[expected].to_numpy(dtype=np.float64)
        X_scaled = pipe["scaler"].transform(X_raw)
        xai = compute_lr_logodds_attributions(
            pipe["model"], X_scaled, expected, top_k=12, raw_feature_values=X_raw
        )

    probs = res["predictions_df"]["stress_probability"].to_numpy(dtype=np.float64)
    uncertainty = compute_uncertainty_profile(probs, xai["epistemic_std_per_epoch"])
    sqi_summary = compute_sqi_reliability(res["sqi_report"])
    reliability = build_model_reliability_tier(stress_mode, uncertainty, sqi_summary)

    # Always harmonize RAW task features for apples-to-apples scale comparison across devices
    harm_df = harmonize_stress_features(raw_df)
    band_fp = _extract_region_band_fingerprint(harm_df)
    map_coords = project_features_onto_map(harm_df, map_state, cohort_type="stress") if map_state else None

    return {
        "domain": "stress",
        "model_key": stress_mode,
        "registry_info": MODEL_REGISTRY_INFO[stress_mode],
        "inference": res,
        "xai": xai,
        "uncertainty": uncertainty,
        "sqi_summary": sqi_summary,
        "reliability": reliability,
        "harmonized_features_df": harm_df,
        "band_fingerprint_df": band_fp,
        "map_projection": map_coords,
    }


def _enrich_anxiety_result(
    res: Dict[str, Any],
    map_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Attach exact signed RF Tree-Path XAI, uncertainty, reliability, band fingerprint, and map coords."""
    pipe = load_anxiety_pipeline()
    raw_df = res["features_df"]
    expected = pipe["feature_names"]
    X_raw = raw_df[expected].to_numpy(dtype=np.float64)
    X_scaled = pipe["scaler"].transform(X_raw)
    xai = compute_rf_treepath_attributions(
        pipe["model"], X_scaled, expected, top_k=12, raw_feature_values=X_raw
    )

    probs = res["predictions_df"]["anxiety_probability"].to_numpy(dtype=np.float64)
    uncertainty = compute_uncertainty_profile(probs, xai["epistemic_std_per_epoch"])
    sqi_summary = compute_sqi_reliability(res["sqi_report"])
    reliability = build_model_reliability_tier("anxiety_screening", uncertainty, sqi_summary)

    harm_df = harmonize_anxiety_features(raw_df)
    band_fp = _extract_region_band_fingerprint(harm_df)
    map_coords = project_features_onto_map(harm_df, map_state, cohort_type="anxiety") if map_state else None

    return {
        "domain": "anxiety",
        "model_key": "anxiety_screening",
        "registry_info": MODEL_REGISTRY_INFO["anxiety_screening"],
        "inference": res,
        "xai": xai,
        "uncertainty": uncertainty,
        "sqi_summary": sqi_summary,
        "reliability": reliability,
        "harmonized_features_df": harm_df,
        "band_fingerprint_df": band_fp,
        "map_projection": map_coords,
    }


def _synthesize_dual_profile(
    stress_bundle: Optional[Dict[str, Any]],
    anxiety_bundle: Optional[Dict[str, Any]],
    pairing_status: str,
) -> Dict[str, Any]:
    """
    Create a scientifically restrained system-level integration summary.
    Never fabricates a fused diagnostic score across unpaired populations.
    """
    if stress_bundle and anxiety_bundle:
        s_sum = stress_bundle["inference"]["summary"]
        a_sum = anxiety_bundle["inference"]["summary"]
        s_prob = float(s_sum["mean_stress_probability"])
        a_prob = float(a_sum["mean_anxiety_probability"])

        # Compare harmonized global relative band profiles between the two recordings
        s_harm = stress_bundle["harmonized_features_df"]
        a_harm = anxiety_bundle["harmonized_features_df"]
        shared_bands = [f"global_rel_{b}" for b in EEG_BAND_NAMES]
        s_vec = s_harm[shared_bands].median().to_numpy(dtype=np.float64)
        a_vec = a_harm[shared_bands].median().to_numpy(dtype=np.float64)
        cos_sim = float(np.dot(s_vec, a_vec) / ((np.linalg.norm(s_vec) * np.linalg.norm(a_vec)) + 1e-12))

        band_comparison = pd.DataFrame({
            "Band": [b.capitalize() for b in EEG_BAND_NAMES],
            "Stress Recording (Muse S Rel Power)": np.round(s_vec, 4),
            "Anxiety Recording (Emotiv Rel Power)": np.round(a_vec, 4),
            "Difference (Stress - Anxiety)": np.round(s_vec - a_vec, 4),
        })

        # Descriptive 2D state quadrant from separate model scores (NOT a fused clinical diagnosis!)
        s_high = s_prob >= 0.50
        a_high = a_prob >= 0.50
        if s_high and a_high:
            pattern_summary = "Both separate models indicate elevated scores (High Stress-Task + High Anxiety-Screening Pattern)."
        elif s_high and not a_high:
            pattern_summary = "Stress-task model elevated; anxiety-screening model indicates control/low pattern."
        elif not s_high and a_high:
            pattern_summary = "Stress-task model at rest baseline; anxiety-screening model indicates elevated pattern."
        else:
            pattern_summary = "Both separate models indicate baseline / lower-risk patterns."

        # Explicit refusal to emit a single blended medical diagnosis score
        return {
            "mode": "dual_separate_models",
            "pairing_status": pairing_status,
            "is_paired_same_subject": pairing_status == "same_subject_separate_devices_user_declared",
            "joint_clinical_diagnosis_computed": False,
            "stress_mean_score": round(s_prob, 4),
            "anxiety_mean_score": round(a_prob, 4),
            "stress_dominant_state": s_sum["overall_dominant_state"],
            "anxiety_dominant_state": a_sum["overall_dominant_state"],
            "spectral_profile_cosine_similarity": round(cos_sim, 4),
            "band_comparison_df": band_comparison,
            "pattern_summary": pattern_summary,
            "governance_note": (
                "No single blended diagnostic score is calculated because the Stress model "
                "(EPIStress epilepsy cohort, Muse S) and Anxiety model (Mendeley non-epilepsy cohort, Emotiv) "
                "were trained on disjoint populations with incompatible labels. Outputs are presented side-by-side "
                "with independent uncertainty and reliability ratings."
            ),
        }
    elif stress_bundle:
        s_sum = stress_bundle["inference"]["summary"]
        return {
            "mode": "stress_only",
            "pairing_status": "single_domain",
            "is_paired_same_subject": False,
            "joint_clinical_diagnosis_computed": False,
            "stress_mean_score": round(float(s_sum["mean_stress_probability"]), 4),
            "stress_dominant_state": s_sum["overall_dominant_state"],
            "pattern_summary": "Single-domain EPIStress cognitive stress analysis completed.",
            "governance_note": "Provide a compatible 14-ch Emotiv EPOC+ recording (128 Hz) to enable side-by-side exploratory anxiety screening.",
        }
    elif anxiety_bundle:
        a_sum = anxiety_bundle["inference"]["summary"]
        return {
            "mode": "anxiety_only",
            "pairing_status": "single_domain",
            "is_paired_same_subject": False,
            "joint_clinical_diagnosis_computed": False,
            "anxiety_mean_score": round(float(a_sum["mean_anxiety_probability"]), 4),
            "anxiety_dominant_state": a_sum["overall_dominant_state"],
            "pattern_summary": "Single-domain Mendeley GAD-7 exploratory anxiety screening completed.",
            "governance_note": "Provide a compatible 4-ch Muse S recording (256 Hz) to enable side-by-side cognitive stress analysis.",
        }
    else:
        raise ValueError("At least one compatible EEG input (stress_eeg or anxiety_eeg) must be provided.")


def run_unified_analysis(
    stress_eeg: Optional[Union[pd.DataFrame, np.ndarray, Path, str]] = None,
    stress_baseline_eeg: Optional[Union[pd.DataFrame, np.ndarray, Path, str]] = None,
    stress_mode: str = "spectral_calibrated",
    stress_fs: float = MUSE_S_FS,
    anxiety_eeg: Optional[Union[pd.DataFrame, np.ndarray, Path, str, Dict[str, Any]]] = None,
    anxiety_fs: float = EMOTIV_FS,
    pairing_status: str = "unpaired_cross_dataset_demo",
    stress_label_name: str = "Muse S Recording",
    baseline_label_name: str = "Muse S Baseline",
    anxiety_label_name: str = "Emotiv EPOC+ Recording",
    map_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute the Unified Stress-Anxiety EEG Analytical Framework across one or both
    preserved independent pipelines.

    Guarantees strict hardware & model isolation:
    - Muse S (4-ch @ 256 Hz) inputs are routed ONLY to stress pipelines.
    - Emotiv EPOC+ (14-ch @ 128 Hz) inputs are routed ONLY to the anxiety pipeline.
    """
    if stress_eeg is None and anxiety_eeg is None:
        raise ValueError("At least one EEG input (stress_eeg or anxiety_eeg) is required.")

    stress_bundle = None
    if stress_eeg is not None:
        if stress_mode == "spectral_calibrated":
            if stress_baseline_eeg is None:
                raise ValueError("stress_mode='spectral_calibrated' requires stress_baseline_eeg (>= 4.0s).")
            raw_stress_res = predict_spectral_calibrated_stress(stress_eeg, stress_baseline_eeg, fs=stress_fs)
        elif stress_mode == "baseline_calibrated":
            if stress_baseline_eeg is None:
                raise ValueError("stress_mode='baseline_calibrated' requires stress_baseline_eeg (>= 4.0s).")
            raw_stress_res = predict_calibrated_stress(stress_eeg, stress_baseline_eeg, fs=stress_fs)
        elif stress_mode == "task_only":
            raw_stress_res = predict_stress(stress_eeg, fs=stress_fs)
        else:
            raise ValueError(f"Unsupported stress_mode: '{stress_mode}'. Use 'task_only', 'baseline_calibrated', or 'spectral_calibrated'.")

        stress_bundle = _enrich_stress_result(raw_stress_res, stress_mode, map_state=map_state)
        stress_bundle["input_label"] = stress_label_name
        stress_bundle["baseline_label"] = baseline_label_name if stress_baseline_eeg is not None else None

    anxiety_bundle = None
    if anxiety_eeg is not None:
        raw_anx_res = predict_anxiety(anxiety_eeg, fs=anxiety_fs)
        anxiety_bundle = _enrich_anxiety_result(raw_anx_res, map_state=map_state)
        anxiety_bundle["input_label"] = anxiety_label_name

    synthesis = _synthesize_dual_profile(stress_bundle, anxiety_bundle, pairing_status=pairing_status)

    return {
        "project_title": PROJECT_TITLE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stress": stress_bundle,
        "anxiety": anxiety_bundle,
        "synthesis": synthesis,
        "disclaimer": UNIFIED_CLINICAL_DISCLAIMER,
    }
