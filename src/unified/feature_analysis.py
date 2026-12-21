"""
Joint Cross-Domain Stress-Anxiety EEG Feature Analysis & Multidimensional Mapping.

Strictly respects cohort boundaries:
- Participant-level aggregation (never inflating p-values with correlated epoch pseudoreplication).
- Separate within-cohort effect sizes & correlations (never pairing unrelated subjects).
- Benjamini-Hochberg FDR correction across all compared features.
- Transparently distinguishes convergent, divergent, stress-specific, and anxiety-specific patterns.
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

from src.unified.schema import (
    ANATOMICAL_REGION_MAP,
    EEG_BAND_NAMES,
    CANONICAL_HARMONIZED_FEATURES,
    SCALE_INVARIANT_CANONICAL_FEATURES,
    harmonize_stress_features,
    harmonize_anxiety_features,
)


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p
    valid_mask = np.isfinite(p)
    q = np.full(n, np.nan, dtype=np.float64)
    if not np.any(valid_mask):
        return q
    pv = p[valid_mask]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * (m / np.arange(1, m + 1))
    # Enforce monotonicity from largest to smallest
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)
    qv = np.empty(m, dtype=np.float64)
    qv[order] = ranked
    q[valid_mask] = qv
    return q


def _paired_cohens_d(high_vals: np.ndarray, low_vals: np.ndarray) -> float:
    """Paired Cohen's d = mean(diff) / std(diff, ddof=1)."""
    diff = np.asarray(high_vals, dtype=np.float64) - np.asarray(low_vals, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 2:
        return 0.0
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.mean(diff) / sd)


def _independent_cohens_d(group1: np.ndarray, group0: np.ndarray) -> float:
    """Independent Hedges-corrected / pooled-SD Cohen's d."""
    g1 = np.asarray(group1, dtype=np.float64)
    g0 = np.asarray(group0, dtype=np.float64)
    g1 = g1[np.isfinite(g1)]
    g0 = g0[np.isfinite(g0)]
    if len(g1) < 2 or len(g0) < 2:
        return 0.0
    n1, n0 = len(g1), len(g0)
    v1, v0 = float(np.var(g1, ddof=1)), float(np.var(g0, ddof=1))
    pooled_var = ((n1 - 1) * v1 + (n0 - 1) * v0) / (n1 + n0 - 2)
    if pooled_var < 1e-12:
        return 0.0
    return float((np.mean(g1) - np.mean(g0)) / np.sqrt(pooled_var))


def _feature_family(feat_name: str) -> str:
    """Assign readable domain family label to a canonical harmonized feature."""
    if feat_name.startswith("asym_"):
        return "Hemispheric Asymmetry"
    if "rel_power_" in feat_name or feat_name.startswith("global_rel_"):
        return "Relative Band Power"
    if "log_power_" in feat_name or "log_total_power" in feat_name:
        return "Log Absolute Power"
    if "ratio_" in feat_name or "engagement" in feat_name or "theta_beta" in feat_name:
        return "Spectral Power Ratio"
    if "entropy" in feat_name:
        return "Spectral Entropy"
    if "pfd" in feat_name:
        return "Fractal Dimension"
    if "hjorth_" in feat_name:
        return "Hjorth Complexity"
    return "Other"


def prepare_harmonized_cohorts(
    df_stress_raw: pd.DataFrame,
    df_anxiety_raw: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build clean participant-level and epoch-level harmonized DataFrames for both cohorts.
    For EPIStress, filters to binary Rest (0) vs. High Cognitive Stress (1).
    """
    stress_bin = df_stress_raw[df_stress_raw["target_binary"].isin([0, 1])].copy()
    stress_harm = harmonize_stress_features(stress_bin)
    stress_harm["participant_id"] = stress_bin["participant_id"].values
    stress_harm["target_binary"] = stress_bin["target_binary"].values
    stress_harm["condition_label"] = np.where(stress_bin["target_binary"].values == 1, "High Stress", "Rest")
    if "task_name" in stress_bin.columns:
        stress_harm["task_name"] = stress_bin["task_name"].values

    anx_harm = harmonize_anxiety_features(df_anxiety_raw)
    anx_harm["participant_id"] = df_anxiety_raw["participant_id"].values
    anx_harm["target_binary"] = df_anxiety_raw["target_binary"].values
    anx_harm["condition_label"] = np.where(df_anxiety_raw["target_binary"].values == 1, "Anxiety (GAD-7 >= 15)", "Control (GAD-7 <= 4)")

    return stress_harm, anx_harm


def compute_cross_domain_feature_comparison(
    df_stress_raw: pd.DataFrame,
    df_anxiety_raw: pd.DataFrame,
    effect_threshold: float = 0.30,
) -> pd.DataFrame:
    """
    Compute statistically defensible participant-level effect sizes across all harmonized features:
    - EPIStress (N=18 paired subjects): High Stress minus Rest (paired Cohen's d, Wilcoxon signed-rank).
    - Mendeley GAD-7 (N=38 independent subjects: 23 Anxiety, 15 Control): independent Cohen's d, Mann-Whitney U.
    Applies Benjamini-Hochberg FDR separately within each domain and classifies every feature as:
    Convergent (Shared), Divergent, Stress-Specific, Anxiety-Specific, or Low Effect.
    """
    stress_harm, anx_harm = prepare_harmonized_cohorts(df_stress_raw, df_anxiety_raw)

    # Participant-level aggregation (avoids epoch pseudoreplication!)
    stress_subj = (
        stress_harm.groupby(["participant_id", "target_binary"])[CANONICAL_HARMONIZED_FEATURES]
        .median()
        .reset_index()
    )
    stress_rest = stress_subj[stress_subj["target_binary"] == 0].set_index("participant_id")
    stress_high = stress_subj[stress_subj["target_binary"] == 1].set_index("participant_id")
    common_stress_ids = sorted(set(stress_rest.index).intersection(set(stress_high.index)))
    stress_rest = stress_rest.loc[common_stress_ids]
    stress_high = stress_high.loc[common_stress_ids]

    anx_subj = (
        anx_harm.groupby(["participant_id", "target_binary"])[CANONICAL_HARMONIZED_FEATURES]
        .median()
        .reset_index()
    )
    anx_ctrl = anx_subj[anx_subj["target_binary"] == 0]
    anx_sev = anx_subj[anx_subj["target_binary"] == 1]

    rows = []
    stress_ps = []
    anx_ps = []

    for feat in CANONICAL_HARMONIZED_FEATURES:
        # Paired stress test (N=18)
        s_hi = stress_high[feat].to_numpy(dtype=np.float64)
        s_lo = stress_rest[feat].to_numpy(dtype=np.float64)
        s_diff = s_hi - s_lo
        s_diff_valid = s_diff[np.isfinite(s_diff)]
        s_d = _paired_cohens_d(s_hi, s_lo)
        s_mean_diff = float(np.mean(s_diff_valid)) if len(s_diff_valid) > 0 else 0.0
        try:
            if len(s_diff_valid) >= 5 and np.any(np.abs(s_diff_valid) > 1e-12):
                _, s_p = stats.wilcoxon(s_diff_valid)
                s_p = float(s_p)
            else:
                s_p = 1.0
        except Exception:
            s_p = 1.0

        # Independent anxiety test (N=38: 23 vs 15)
        a_1 = anx_sev[feat].to_numpy(dtype=np.float64)
        a_0 = anx_ctrl[feat].to_numpy(dtype=np.float64)
        a_1v = a_1[np.isfinite(a_1)]
        a_0v = a_0[np.isfinite(a_0)]
        a_d = _independent_cohens_d(a_1v, a_0v)
        a_mean_diff = float(np.mean(a_1v) - np.mean(a_0v)) if (len(a_1v) > 0 and len(a_0v) > 0) else 0.0
        try:
            if len(a_1v) >= 2 and len(a_0v) >= 2:
                _, a_p = stats.mannwhitneyu(a_1v, a_0v, alternative="two-sided")
                a_p = float(a_p)
            else:
                a_p = 1.0
        except Exception:
            a_p = 1.0

        stress_ps.append(s_p)
        anx_ps.append(a_p)

        # Classify cross-domain relationship using effect-size criterion (exploratory)
        s_strong = abs(s_d) >= effect_threshold
        a_strong = abs(a_d) >= effect_threshold
        if s_strong and a_strong:
            if np.sign(s_d) == np.sign(a_d):
                category = "Shared / Convergent Marker"
            else:
                category = "Divergent Marker (Opposite Direction)"
        elif s_strong:
            category = "Stress-Specific Marker"
        elif a_strong:
            category = "Anxiety-Specific Marker"
        else:
            category = "Low Effect (Both Cohorts)"

        rows.append({
            "feature": feat,
            "family": _feature_family(feat),
            "scale_invariant": feat in SCALE_INVARIANT_CANONICAL_FEATURES,
            "stress_cohens_d_paired": round(s_d, 4),
            "stress_mean_diff": round(s_mean_diff, 5),
            "stress_direction": "↑ Stress" if s_d > 0 else "↓ Stress",
            "stress_p_wilcoxon": round(s_p, 6),
            "anxiety_cohens_d": round(a_d, 4),
            "anxiety_mean_diff": round(a_mean_diff, 5),
            "anxiety_direction": "↑ Anxiety" if a_d > 0 else "↓ Anxiety",
            "anxiety_p_mannwhitney": round(a_p, 6),
            "joint_magnitude": round(float(np.sqrt(s_d ** 2 + a_d ** 2)), 4),
            "marker_category": category,
        })

    df_comp = pd.DataFrame(rows)
    df_comp["stress_q_fdr"] = np.round(_benjamini_hochberg(np.array(stress_ps)), 6)
    df_comp["anxiety_q_fdr"] = np.round(_benjamini_hochberg(np.array(anx_ps)), 6)
    df_comp["stress_fdr_sig"] = df_comp["stress_q_fdr"] < 0.05
    df_comp["anxiety_fdr_sig"] = df_comp["anxiety_q_fdr"] < 0.05
    df_comp = df_comp.sort_values(by="joint_magnitude", ascending=False).reset_index(drop=True)
    return df_comp


def compute_band_region_patterns(
    df_stress_raw: pd.DataFrame,
    df_anxiety_raw: pd.DataFrame,
    metric: str = "rel_power",
) -> Dict[str, Any]:
    """
    Build 4 regions x 5 frequency bands matrices of participant-level Cohen's d
    and mean contrast shifts for BOTH Stress (High Stress - Rest) and Anxiety (GAD-7>=15 - Control).
    """
    comp_df = compute_cross_domain_feature_comparison(df_stress_raw, df_anxiety_raw)
    regions = list(ANATOMICAL_REGION_MAP.keys())
    region_labels = [ANATOMICAL_REGION_MAP[r]["display_name"] for r in regions]
    bands = list(EEG_BAND_NAMES)

    prefix_key = "rel_power" if metric == "rel_power" else "log_power"
    stress_d_mat = np.zeros((len(regions), len(bands)), dtype=np.float64)
    anxiety_d_mat = np.zeros((len(regions), len(bands)), dtype=np.float64)
    stress_diff_mat = np.zeros((len(regions), len(bands)), dtype=np.float64)
    anxiety_diff_mat = np.zeros((len(regions), len(bands)), dtype=np.float64)

    comp_idx = comp_df.set_index("feature")
    for i, r in enumerate(regions):
        for j, b in enumerate(bands):
            fname = f"{r}_{prefix_key}_{b}"
            if fname in comp_idx.index:
                stress_d_mat[i, j] = float(comp_idx.loc[fname, "stress_cohens_d_paired"])
                anxiety_d_mat[i, j] = float(comp_idx.loc[fname, "anxiety_cohens_d"])
                stress_diff_mat[i, j] = float(comp_idx.loc[fname, "stress_mean_diff"])
                anxiety_diff_mat[i, j] = float(comp_idx.loc[fname, "anxiety_mean_diff"])

    return {
        "metric": metric,
        "regions": regions,
        "region_labels": region_labels,
        "bands": [b.capitalize() for b in bands],
        "stress_cohens_d": pd.DataFrame(stress_d_mat, index=region_labels, columns=[b.capitalize() for b in bands]),
        "anxiety_cohens_d": pd.DataFrame(anxiety_d_mat, index=region_labels, columns=[b.capitalize() for b in bands]),
        "stress_mean_diff": pd.DataFrame(stress_diff_mat, index=region_labels, columns=[b.capitalize() for b in bands]),
        "anxiety_mean_diff": pd.DataFrame(anxiety_diff_mat, index=region_labels, columns=[b.capitalize() for b in bands]),
    }


def compute_within_cohort_correlations(
    df_stress_raw: pd.DataFrame,
    df_anxiety_raw: pd.DataFrame,
    selected_features: Optional[List[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Compute Spearman correlation matrices strictly WITHIN each compatible cohort
    on participant-level median profiles. Returns both matrices + their difference (Stress - Anxiety)
    to reveal where inter-regional/inter-band coupling shifts between tasks and trait anxiety.
    """
    default_feats = [
        "global_rel_delta",
        "global_rel_theta",
        "global_rel_alpha",
        "global_rel_beta",
        "global_rel_gamma",
        "global_engagement_index",
        "global_theta_beta_ratio",
        "global_spectral_entropy",
        "asym_FAA_Frontal",
        "asym_FBA_Frontal",
        "asym_TAA_Temporal",
    ]
    feats = [f for f in (selected_features or default_feats) if f in CANONICAL_HARMONIZED_FEATURES]

    stress_harm, anx_harm = prepare_harmonized_cohorts(df_stress_raw, df_anxiety_raw)
    # Use participant x condition profiles for EPIStress (36 profiles: 18 Rest, 18 Stress)
    s_prof = stress_harm.groupby(["participant_id", "target_binary"])[feats].median().dropna()
    # Use participant profiles for Mendeley (38 participants)
    a_prof = anx_harm.groupby("participant_id")[feats].median().dropna()

    corr_stress = s_prof.corr(method="spearman")
    corr_anxiety = a_prof.corr(method="spearman")
    corr_diff = corr_stress - corr_anxiety

    return {
        "features": feats,
        "stress_spearman": corr_stress,
        "anxiety_spearman": corr_anxiety,
        "difference_stress_minus_anxiety": corr_diff,
    }


def compute_subjective_correlations(df_stress_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Spearman correlations between harmonized EEG summary features and REAL
    paired subjective stress/affect scores (NASA-TLX, Likert, Valence, Arousal)
    within the EPIStress epilepsy cohort only (all tasks with non-null subjective ratings).
    """
    subj_cols = [
        "nasa_weighted_score",
        "nasa_mental_demand",
        "nasa_temporal_demand",
        "nasa_frustration",
        "likert_mental_stress",
        "likert_mental_effort",
        "valence_score",
        "arousal_score",
    ]
    avail_subj = [c for c in subj_cols if c in df_stress_raw.columns]
    eeg_feats = [
        "global_rel_delta",
        "global_rel_theta",
        "global_rel_alpha",
        "global_rel_beta",
        "global_rel_gamma",
        "global_engagement_index",
        "global_theta_beta_ratio",
        "global_spectral_entropy",
        "asym_FAA_Frontal",
        "asym_FBA_Frontal",
        "asym_TAA_Temporal",
    ]

    harm = harmonize_stress_features(df_stress_raw)
    combined = pd.concat(
        [df_stress_raw[["participant_id", "task_name"] + avail_subj].reset_index(drop=True),
         harm[eeg_feats].reset_index(drop=True)],
        axis=1,
    )
    # Aggregate to participant x task level to eliminate epoch pseudoreplication (~162 observations)
    agg_df = combined.groupby(["participant_id", "task_name"])[eeg_feats + avail_subj].median().reset_index()

    rows = []
    for ef in eeg_feats:
        row: Dict[str, Any] = {"eeg_feature": ef}
        for sc in avail_subj:
            sub = agg_df[[ef, sc]].dropna()
            if len(sub) >= 10:
                rho, _ = stats.spearmanr(sub[ef], sub[sc])
                row[sc] = round(float(rho), 4) if np.isfinite(rho) else 0.0
            else:
                row[sc] = np.nan
        rows.append(row)

    return pd.DataFrame(rows).set_index("eeg_feature")


def compute_multidimensional_map(
    df_stress_raw: pd.DataFrame,
    df_anxiety_raw: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Construct a 2D Multidimensional Stress-Anxiety Analytical Map using the
    SCALE-INVARIANT canonical EEG feature space (rel powers, ratios, entropy, PFD, asymmetries).

    Builds TWO complementary coordinate systems:
    1. Interpretable Contrast Axes:
       - X-axis (Stress-Pattern Index): Cohort-standardized projection onto the EPIStress
         participant-level paired Cohen's d vector (High Stress vs. Rest).
       - Y-axis (Anxiety-Pattern Index): Cohort-standardized projection onto the Mendeley
         participant-level Cohen's d vector (Severe Anxiety vs. Control).
       Each cohort is z-scored relative to its own distribution to prevent hardware gain separation.
    2. Shared Unsupervised PCA Space (2 components) on cohort-standardized profiles.

    IMPORTANT: Coordinates reflect descriptive similarity to each cohort's empirical
    EEG pattern — they are NOT clinical diagnoses or paired labels.
    """
    feats = list(SCALE_INVARIANT_CANONICAL_FEATURES)
    stress_harm, anx_harm = prepare_harmonized_cohorts(df_stress_raw, df_anxiety_raw)
    comp_df = compute_cross_domain_feature_comparison(df_stress_raw, df_anxiety_raw)
    comp_idx = comp_df.set_index("feature").loc[feats]

    # Participant x condition profiles
    s_prof = stress_harm.groupby(["participant_id", "target_binary", "condition_label"])[feats].median().reset_index()
    a_prof = anx_harm.groupby(["participant_id", "target_binary", "condition_label"])[feats].median().reset_index()

    # Fill any isolated NaNs with cohort median
    s_mat = s_prof[feats].copy()
    a_mat = a_prof[feats].copy()
    s_med = s_mat.median()
    a_med = a_mat.median()
    s_mat = s_mat.fillna(s_med).to_numpy(dtype=np.float64)
    a_mat = a_mat.fillna(a_med).to_numpy(dtype=np.float64)

    # Within-cohort standardization (removes Muse S vs. Emotiv static baseline offset)
    s_mean = np.mean(s_mat, axis=0)
    s_std = np.where(np.std(s_mat, axis=0) > 1e-8, np.std(s_mat, axis=0), 1.0)
    a_mean = np.mean(a_mat, axis=0)
    a_std = np.where(np.std(a_mat, axis=0) > 1e-8, np.std(a_mat, axis=0), 1.0)

    s_z = (s_mat - s_mean) / s_std
    a_z = (a_mat - a_mean) / a_std

    # Normalized contrast weight vectors (L2-unit)
    w_stress = comp_idx["stress_cohens_d_paired"].to_numpy(dtype=np.float64)
    w_stress = w_stress / (np.linalg.norm(w_stress) + 1e-12)
    w_anxiety = comp_idx["anxiety_cohens_d"].to_numpy(dtype=np.float64)
    w_anxiety = w_anxiety / (np.linalg.norm(w_anxiety) + 1e-12)

    # Cosine similarity between the two empirical construct vectors
    vector_cosine_sim = float(np.dot(w_stress, w_anxiety))

    # Shared PCA fitted on concatenated within-cohort z-scored profiles
    combined_z = np.vstack([s_z, a_z])
    pca = PCA(n_components=2, random_state=42)
    combined_pca = pca.fit_transform(combined_z)
    s_pca = combined_pca[:len(s_z)]
    a_pca = combined_pca[len(s_z):]

    # Build cohort point tables
    s_points = pd.DataFrame({
        "participant_id": s_prof["participant_id"].values,
        "cohort": "EPIStress (Epilepsy)",
        "condition": s_prof["condition_label"].values,
        "target_binary": s_prof["target_binary"].values,
        "stress_axis": np.round(s_z @ w_stress, 4),
        "anxiety_axis": np.round(s_z @ w_anxiety, 4),
        "pca_1": np.round(s_pca[:, 0], 4),
        "pca_2": np.round(s_pca[:, 1], 4),
    })

    a_points = pd.DataFrame({
        "participant_id": a_prof["participant_id"].values,
        "cohort": "Mendeley GAD-7 (Non-Epilepsy)",
        "condition": a_prof["condition_label"].values,
        "target_binary": a_prof["target_binary"].values,
        "stress_axis": np.round(a_z @ w_stress, 4),
        "anxiety_axis": np.round(a_z @ w_anxiety, 4),
        "pca_1": np.round(a_pca[:, 0], 4),
        "pca_2": np.round(a_pca[:, 1], 4),
    })

    return {
        "features": feats,
        "stress_points_df": s_points,
        "anxiety_points_df": a_points,
        "w_stress": w_stress,
        "w_anxiety": w_anxiety,
        "stress_norm_params": {"mean": s_mean, "std": s_std, "median": s_med.to_numpy(dtype=np.float64)},
        "anxiety_norm_params": {"mean": a_mean, "std": a_std, "median": a_med.to_numpy(dtype=np.float64)},
        "pca_model": pca,
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "construct_vector_cosine_similarity": round(vector_cosine_sim, 4),
        "construct_angle_deg": round(float(np.degrees(np.arccos(np.clip(vector_cosine_sim, -1.0, 1.0)))), 1),
    }


def project_features_onto_map(
    harmonized_features_df: pd.DataFrame,
    map_state: Dict[str, Any],
    cohort_type: str = "stress",
) -> Dict[str, float]:
    """
    Project a live analyzed recording's harmonized EEG features onto the precomputed
    Multidimensional Stress-Anxiety Analytical Map using its own hardware cohort's normalization.
    """
    feats = map_state["features"]
    norm = map_state["stress_norm_params"] if cohort_type == "stress" else map_state["anxiety_norm_params"]
    vals = harmonized_features_df[feats].median().to_numpy(dtype=np.float64)
    vals = np.where(np.isfinite(vals), vals, norm["median"])
    z = (vals - norm["mean"]) / norm["std"]

    stress_coord = float(z @ map_state["w_stress"])
    anxiety_coord = float(z @ map_state["w_anxiety"])
    pca_coords = map_state["pca_model"].transform(z.reshape(1, -1))[0]

    # Interpret quadrant purely descriptively (NOT a clinical label)
    if stress_coord >= 0 and anxiety_coord >= 0:
        quadrant = "Q1: Elevated Stress-Pattern & Anxiety-Pattern Similarity"
    elif stress_coord >= 0 and anxiety_coord < 0:
        quadrant = "Q4: Elevated Stress-Pattern / Lower Anxiety-Pattern Similarity"
    elif stress_coord < 0 and anxiety_coord >= 0:
        quadrant = "Q2: Lower Stress-Pattern / Elevated Anxiety-Pattern Similarity"
    else:
        quadrant = "Q3: Lower Stress-Pattern & Lower Anxiety-Pattern Similarity"

    return {
        "stress_axis": round(stress_coord, 4),
        "anxiety_axis": round(anxiety_coord, 4),
        "pca_1": round(float(pca_coords[0]), 4),
        "pca_2": round(float(pca_coords[1]), 4),
        "quadrant": quadrant,
    }
