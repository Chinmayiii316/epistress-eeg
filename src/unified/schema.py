"""
Canonical harmonized EEG feature schema and anatomical montage mapping
bridging Muse S (4-channel, 256 Hz, EPIStress) and Emotiv EPOC+ (14-channel, 128 Hz, Mendeley GAD-7).

NOTE ON SCIENTIFIC VALIDITY:
Harmonizing regional spectral features enables cross-domain exploratory comparison,
visualization, and masked-loss shared-representation research. It does NOT create
paired participant labels or equate young-adult GAD-7 screening with epilepsy-specific
clinical anxiety diagnosis.
"""

from __future__ import annotations
from typing import Dict, List, Any
import numpy as np
import pandas as pd

PROJECT_TITLE = "Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis"

EEG_BAND_NAMES = ["delta", "theta", "alpha", "beta", "gamma"]

# Anatomically homologous region mapping between Muse S (4-ch) and Emotiv EPOC+ (14-ch)
ANATOMICAL_REGION_MAP: Dict[str, Dict[str, Any]] = {
    "Frontal_L": {
        "display_name": "Left Frontal",
        "muse_channels": ["RAW_AF7"],
        "emotiv_channels": ["AF3", "F7"],
        "notes": "Anterior left frontal cortex (approach motivation & executive control).",
    },
    "Frontal_R": {
        "display_name": "Right Frontal",
        "muse_channels": ["RAW_AF8"],
        "emotiv_channels": ["AF4", "F8"],
        "notes": "Anterior right frontal cortex (withdrawal/avoidance & stress arousal).",
    },
    "Temporal_L": {
        "display_name": "Left Temporoparietal",
        "muse_channels": ["RAW_TP9"],
        "emotiv_channels": ["T7", "P7"],
        "notes": "Left temporal-parietal junction (auditory/verbal load & artifact-sensitive dry site).",
    },
    "Temporal_R": {
        "display_name": "Right Temporoparietal",
        "muse_channels": ["RAW_TP10"],
        "emotiv_channels": ["T8", "P8"],
        "notes": "Right temporal-parietal junction (visuospatial processing & arousal).",
    },
}

# Per-region harmonized features (unit-consistent across both devices after transform)
PER_REGION_FEATURE_SUFFIXES: List[str] = [
    "rel_power_delta",
    "rel_power_theta",
    "rel_power_alpha",
    "rel_power_beta",
    "rel_power_gamma",
    "log_power_delta",
    "log_power_theta",
    "log_power_alpha",
    "log_power_beta",
    "log_power_gamma",
    "log_total_power",
    "ratio_beta_over_alpha_theta",
    "ratio_theta_over_beta",
    "spectral_entropy",
    "pfd",
    "hjorth_mobility",
    "hjorth_complexity",
]

# Scale-invariant subset (preferred for direct cross-hardware visualization & transfer)
SCALE_INVARIANT_REGION_SUFFIXES: List[str] = [
    "rel_power_delta",
    "rel_power_theta",
    "rel_power_alpha",
    "rel_power_beta",
    "rel_power_gamma",
    "ratio_beta_over_alpha_theta",
    "ratio_theta_over_beta",
    "spectral_entropy",
    "pfd",
]

HARMONIZED_REGION_FEATURES: List[str] = [
    f"{region}_{suffix}"
    for region in ANATOMICAL_REGION_MAP.keys()
    for suffix in PER_REGION_FEATURE_SUFFIXES
]

HARMONIZED_ASYMMETRY_FEATURES: List[str] = [
    "asym_FAA_Frontal",     # ln(P_alpha, R) - ln(P_alpha, L)
    "asym_FBA_Frontal",     # ln(P_beta, R) - ln(P_beta, L)
    "asym_TAA_Temporal",    # ln(P_alpha, R) - ln(P_alpha, L)
]

# Global region-averaged oscillatory summaries (device-agnostic macro features)
GLOBAL_SUMMARY_FEATURES: List[str] = [
    "global_rel_delta",
    "global_rel_theta",
    "global_rel_alpha",
    "global_rel_beta",
    "global_rel_gamma",
    "global_engagement_index",
    "global_theta_beta_ratio",
    "global_spectral_entropy",
]

CANONICAL_HARMONIZED_FEATURES: List[str] = (
    HARMONIZED_REGION_FEATURES
    + HARMONIZED_ASYMMETRY_FEATURES
    + GLOBAL_SUMMARY_FEATURES
)

# Strictly scale-invariant subset (no absolute gain / sampling-rate Hjorth bias)
SCALE_INVARIANT_CANONICAL_FEATURES: List[str] = (
    [
        f"{region}_{suffix}"
        for region in ANATOMICAL_REGION_MAP.keys()
        for suffix in SCALE_INVARIANT_REGION_SUFFIXES
    ]
    + HARMONIZED_ASYMMETRY_FEATURES
    + GLOBAL_SUMMARY_FEATURES
)

# Verified out-of-sample evaluation benchmarks from existing reports (preserved verbatim)
MODEL_REGISTRY_INFO: Dict[str, Dict[str, Any]] = {
    "task_only": {
        "display_name": "Task-Only Stress (Logistic Regression)",
        "domain": "stress",
        "cohort": "EPIStress (18 adults with epilepsy)",
        "hardware": "Muse S (4-ch @ 256 Hz)",
        "feature_count": 107,
        "cv_protocol": "18-fold LOSO (Participant-Independent)",
        "balanced_acc_mean": 0.5732,
        "balanced_acc_std": 0.1203,
        "macro_f1_mean": 0.5037,
        "dummy_most_freq": 0.5000,
        "baseline_required": False,
        "clinical_status": "Research prototype — cognitive workload classification in epilepsy cohort",
        "epilepsy_validated": True,
        "anxiety_validated": False,
    },
    "baseline_calibrated": {
        "display_name": "Baseline-Calibrated Stress (RF, 107 feats, d=8)",
        "domain": "stress",
        "cohort": "EPIStress (18 adults with epilepsy)",
        "hardware": "Muse S (4-ch @ 256 Hz)",
        "feature_count": 107,
        "cv_protocol": "18-fold LOSO Strict Temporal Split",
        "balanced_acc_mean": 0.6689,
        "balanced_acc_std": 0.1136,
        "macro_f1_mean": 0.5715,
        "dummy_most_freq": 0.5000,
        "baseline_required": True,
        "clinical_status": "Research prototype — audited pre-task baseline calibrated stress classifier",
        "epilepsy_validated": True,
        "anxiety_validated": False,
    },
    "spectral_calibrated": {
        "display_name": "Spectral-Only Calibrated Stress (RF, 55 feats, d=6)",
        "domain": "stress",
        "cohort": "EPIStress (18 adults with epilepsy)",
        "hardware": "Muse S (4-ch @ 256 Hz)",
        "feature_count": 55,
        "cv_protocol": "18-fold LOSO Strict Temporal Split",
        "balanced_acc_mean": 0.6925,
        "balanced_acc_std": 0.1096,
        "macro_f1_mean": 0.5917,
        "dummy_most_freq": 0.5000,
        "baseline_required": True,
        "clinical_status": "Strongest validated stress candidate — oscillatory dynamics only",
        "epilepsy_validated": True,
        "anxiety_validated": False,
    },
    "anxiety_screening": {
        "display_name": "GAD-7 Trait Anxiety Screening (RF, 345 feats)",
        "domain": "anxiety",
        "cohort": "Mendeley GAD-7 (38 young adults, NON-EPILEPSY)",
        "hardware": "Emotiv EPOC+ (14-ch @ 128 Hz)",
        "feature_count": 345,
        "cv_protocol": "5-fold GroupKFold (Participant-Independent)",
        "balanced_acc_mean": 0.5252,
        "balanced_acc_std": 0.0831,
        "macro_f1_mean": 0.5013,
        "dummy_most_freq": 0.5000,
        "baseline_required": False,
        "clinical_status": "Exploratory non-clinical prototype — NOT validated for epilepsy patients",
        "epilepsy_validated": False,
        "anxiety_validated": False,
    },
}

UNIFIED_CLINICAL_DISCLAIMER = (
    "SCIENTIFIC & CLINICAL BOUNDARY: This unified framework integrates two separate, "
    "independently evaluated EEG research pipelines — (1) Cognitive Stress Task Classification "
    "on the EPIStress cohort (18 adults with epilepsy, Muse S 4-ch @ 256 Hz) and "
    "(2) Exploratory Trait Anxiety Screening on the Mendeley GAD-7 cohort "
    "(38 non-epilepsy young adults, Emotiv EPOC+ 14-ch @ 128 Hz). "
    "The two datasets contain DISJOINT participants, DIFFERENT hardware, and NON-PAIRED labels. "
    "This system does NOT provide a clinical diagnosis of anxiety, depression, or epilepsy, "
    "does NOT predict seizures, and has NOT been validated for detecting anxiety in epilepsy patients."
)


def _safe_log(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Numerically stable natural logarithm."""
    return np.log(np.maximum(np.asarray(values, dtype=np.float64), eps))


def _resolve_col(df: pd.DataFrame, candidates: List[str]) -> np.ndarray:
    """Return values of first matching column name in df."""
    for c in candidates:
        if c in df.columns:
            return df[c].astype(np.float64).to_numpy()
    raise KeyError(f"None of candidate columns {candidates} found in DataFrame.")


def harmonize_stress_features(df_stress: pd.DataFrame) -> pd.DataFrame:
    """
    Map EPIStress (Muse S 4-ch) features into the canonical harmonized representation.
    Converts linear abs_power_* and total_power to natural log to match Mendeley scale.
    Preserves non-feature metadata columns if present.
    """
    out: Dict[str, np.ndarray] = {}

    for region, spec in ANATOMICAL_REGION_MAP.items():
        ch = spec["muse_channels"][0]
        clean_ch = ch.replace("RAW_", "")
        prefixes = [ch, clean_ch]

        for band in EEG_BAND_NAMES:
            rel_vals = _resolve_col(df_stress, [f"{p}_rel_power_{band}" for p in prefixes])
            abs_vals = _resolve_col(df_stress, [f"{p}_abs_power_{band}" for p in prefixes])
            out[f"{region}_rel_power_{band}"] = rel_vals
            out[f"{region}_log_power_{band}"] = _safe_log(abs_vals)

        total_vals = _resolve_col(df_stress, [f"{p}_total_power" for p in prefixes])
        out[f"{region}_log_total_power"] = _safe_log(total_vals)
        out[f"{region}_ratio_beta_over_alpha_theta"] = _resolve_col(
            df_stress, [f"{p}_ratio_beta_over_alpha_theta" for p in prefixes]
        )
        out[f"{region}_ratio_theta_over_beta"] = _resolve_col(
            df_stress, [f"{p}_ratio_theta_over_beta" for p in prefixes]
        )
        out[f"{region}_spectral_entropy"] = _resolve_col(
            df_stress, [f"{p}_spectral_entropy" for p in prefixes]
        )
        out[f"{region}_pfd"] = _resolve_col(
            df_stress, [f"{p}_pfd" for p in prefixes]
        )
        out[f"{region}_hjorth_mobility"] = _resolve_col(
            df_stress, [f"{p}_hjorth_mobility" for p in prefixes]
        )
        out[f"{region}_hjorth_complexity"] = _resolve_col(
            df_stress, [f"{p}_hjorth_complexity" for p in prefixes]
        )

    # Hemispheric asymmetries
    out["asym_FAA_Frontal"] = _resolve_col(df_stress, ["asymmetry_FAA_AF8_AF7"])
    out["asym_FBA_Frontal"] = _resolve_col(df_stress, ["asymmetry_FBA_AF8_AF7"])
    out["asym_TAA_Temporal"] = _resolve_col(df_stress, ["asymmetry_TAA_TP10_TP9"])

    # Global region-averaged summaries
    regions = list(ANATOMICAL_REGION_MAP.keys())
    for band in EEG_BAND_NAMES:
        out[f"global_rel_{band}"] = np.mean([out[f"{r}_rel_power_{band}"] for r in regions], axis=0)
    out["global_engagement_index"] = np.mean(
        [out[f"{r}_ratio_beta_over_alpha_theta"] for r in regions], axis=0
    )
    out["global_theta_beta_ratio"] = np.mean(
        [out[f"{r}_ratio_theta_over_beta"] for r in regions], axis=0
    )
    out["global_spectral_entropy"] = np.mean(
        [out[f"{r}_spectral_entropy"] for r in regions], axis=0
    )

    result = pd.DataFrame(out, index=df_stress.index)
    # Clean any accidental non-finite values safely without hiding column structure
    result = result.replace([np.inf, -np.inf], np.nan)
    return result[CANONICAL_HARMONIZED_FEATURES]


def harmonize_anxiety_features(df_anxiety: pd.DataFrame) -> pd.DataFrame:
    """
    Map Mendeley GAD-7 (Emotiv EPOC+ 14-ch) features into the canonical harmonized representation.
    Averages homologous electrode pairs per anatomical region.
    Note: Mendeley abs_power_* is ALREADY in natural log units; total_power is linear and log-transformed here.
    """
    out: Dict[str, np.ndarray] = {}

    for region, spec in ANATOMICAL_REGION_MAP.items():
        chs = spec["emotiv_channels"]

        for band in EEG_BAND_NAMES:
            rel_stack = np.vstack([df_anxiety[f"{c}_rel_power_{band}"].astype(np.float64).to_numpy() for c in chs])
            # Mendeley abs_power_* is already ln(power + 1e-12)
            log_abs_stack = np.vstack([df_anxiety[f"{c}_abs_power_{band}"].astype(np.float64).to_numpy() for c in chs])
            out[f"{region}_rel_power_{band}"] = np.mean(rel_stack, axis=0)
            out[f"{region}_log_power_{band}"] = np.mean(log_abs_stack, axis=0)

        total_stack = np.vstack([_safe_log(df_anxiety[f"{c}_total_power"].to_numpy()) for c in chs])
        out[f"{region}_log_total_power"] = np.mean(total_stack, axis=0)

        out[f"{region}_ratio_beta_over_alpha_theta"] = np.mean(
            np.vstack([df_anxiety[f"{c}_ratio_beta_over_alpha_theta"].astype(np.float64).to_numpy() for c in chs]),
            axis=0,
        )
        out[f"{region}_ratio_theta_over_beta"] = np.mean(
            np.vstack([df_anxiety[f"{c}_ratio_theta_beta"].astype(np.float64).to_numpy() for c in chs]),
            axis=0,
        )
        out[f"{region}_spectral_entropy"] = np.mean(
            np.vstack([df_anxiety[f"{c}_spectral_entropy"].astype(np.float64).to_numpy() for c in chs]),
            axis=0,
        )
        out[f"{region}_pfd"] = np.mean(
            np.vstack([df_anxiety[f"{c}_petrosian_fractal_dimension"].astype(np.float64).to_numpy() for c in chs]),
            axis=0,
        )
        out[f"{region}_hjorth_mobility"] = np.mean(
            np.vstack([df_anxiety[f"{c}_hjorth_mobility"].astype(np.float64).to_numpy() for c in chs]),
            axis=0,
        )
        out[f"{region}_hjorth_complexity"] = np.mean(
            np.vstack([df_anxiety[f"{c}_hjorth_complexity"].astype(np.float64).to_numpy() for c in chs]),
            axis=0,
        )

    # Homologous hemispheric asymmetries (averaged across mapped pairs)
    out["asym_FAA_Frontal"] = np.mean(
        np.vstack([
            df_anxiety["asymmetry_FAA_AF4_AF3"].astype(np.float64).to_numpy(),
            df_anxiety["asymmetry_FAA_F8_F7"].astype(np.float64).to_numpy(),
        ]),
        axis=0,
    )
    out["asym_FBA_Frontal"] = np.mean(
        np.vstack([
            df_anxiety["asymmetry_FBA_AF4_AF3"].astype(np.float64).to_numpy(),
            df_anxiety["asymmetry_FBA_F8_F7"].astype(np.float64).to_numpy(),
        ]),
        axis=0,
    )
    out["asym_TAA_Temporal"] = np.mean(
        np.vstack([
            df_anxiety["asymmetry_TAA_T8_T7"].astype(np.float64).to_numpy(),
            df_anxiety["asymmetry_PAA_P8_P7"].astype(np.float64).to_numpy(),
        ]),
        axis=0,
    )

    regions = list(ANATOMICAL_REGION_MAP.keys())
    for band in EEG_BAND_NAMES:
        out[f"global_rel_{band}"] = np.mean([out[f"{r}_rel_power_{band}"] for r in regions], axis=0)
    out["global_engagement_index"] = np.mean(
        [out[f"{r}_ratio_beta_over_alpha_theta"] for r in regions], axis=0
    )
    out["global_theta_beta_ratio"] = np.mean(
        [out[f"{r}_ratio_theta_over_beta"] for r in regions], axis=0
    )
    out["global_spectral_entropy"] = np.mean(
        [out[f"{r}_spectral_entropy"] for r in regions], axis=0
    )

    result = pd.DataFrame(out, index=df_anxiety.index)
    result = result.replace([np.inf, -np.inf], np.nan)
    return result[CANONICAL_HARMONIZED_FEATURES]
