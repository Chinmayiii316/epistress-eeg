"""
Unified Stress-Anxiety EEG Intelligence Framework.
Modular analytical, explainability, reliability, cross-domain feature harmonization,
and dual-model fusion layer sitting above the preserved EPIStress stress and
Mendeley GAD-7 anxiety pipelines.

Project Title:
"Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis"
"""

from src.unified.schema import (
    PROJECT_TITLE,
    ANATOMICAL_REGION_MAP,
    EEG_BAND_NAMES,
    HARMONIZED_REGION_FEATURES,
    HARMONIZED_ASYMMETRY_FEATURES,
    CANONICAL_HARMONIZED_FEATURES,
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
from src.unified.framework import (
    run_unified_analysis,
    load_unified_cohort_artifacts,
)
from src.unified.report_generator import (
    generate_combined_markdown_report,
    generate_combined_json_report,
)

__all__ = [
    "PROJECT_TITLE",
    "ANATOMICAL_REGION_MAP",
    "EEG_BAND_NAMES",
    "HARMONIZED_REGION_FEATURES",
    "HARMONIZED_ASYMMETRY_FEATURES",
    "CANONICAL_HARMONIZED_FEATURES",
    "MODEL_REGISTRY_INFO",
    "harmonize_stress_features",
    "harmonize_anxiety_features",
    "compute_rf_treepath_attributions",
    "compute_lr_logodds_attributions",
    "compute_uncertainty_profile",
    "compute_sqi_reliability",
    "build_model_reliability_tier",
    "compute_cross_domain_feature_comparison",
    "compute_band_region_patterns",
    "compute_within_cohort_correlations",
    "compute_subjective_correlations",
    "compute_multidimensional_map",
    "project_features_onto_map",
    "run_unified_analysis",
    "load_unified_cohort_artifacts",
    "generate_combined_markdown_report",
    "generate_combined_json_report",
]
