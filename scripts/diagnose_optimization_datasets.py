#!/usr/bin/env python
"""
Phase 1: Comprehensive Read-Only Dataset Diagnostics for EEG Optimization.
Inspects BOTH EPIStress (Stress) and Mendeley GAD-7 (Anxiety) feature tables BEFORE
optimization without dropping any participants or modifying any existing files.

Checks:
- Participant count, epoch count, class distribution, task distribution
- Extreme outliers & zero/near-zero variance features
- High-collinearity redundant feature pairs (|r| > 0.95)
- Potential task/participant confounds (baseline-rest duration, epoch variance across subjects)
- Dimensionality vs. sample size (p / N_participants)
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _collinearity_summary(df: pd.DataFrame, feat_cols: list[str], threshold: float = 0.95) -> dict:
    corr = df[feat_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = []
    for c in upper.columns:
        hits = upper.index[upper[c] > threshold].tolist()
        for h in hits:
            pairs.append({"f1": h, "f2": c, "abs_r": round(float(upper.loc[h, c]), 4)})
    pairs.sort(key=lambda x: x["abs_r"], reverse=True)
    return {"n_pairs_gt_095": len(pairs), "top_10_pairs": pairs[:10]}


def _variance_summary(df: pd.DataFrame, feat_cols: list[str]) -> dict:
    stds = df[feat_cols].std()
    n_zero = int((stds < 1e-12).sum())
    n_nan_cols = int(df[feat_cols].isna().any().sum())
    n_inf_cells = int(np.isinf(df[feat_cols].to_numpy(dtype=np.float64)).sum())
    return {
        "n_zero_variance": n_zero,
        "n_cols_with_nan": n_nan_cols,
        "n_inf_cells": n_inf_cells,
    }


def _participant_outlier_summary(df: pd.DataFrame, feat_cols: list[str], group_col: str = "participant_id") -> list[dict]:
    # Compute robust z-distance of each participant's median profile from cohort median
    p_med = df.groupby(group_col)[feat_cols].median()
    c_med = p_med.median()
    c_iqr = (p_med.quantile(0.75) - p_med.quantile(0.25)).replace(0, 1.0)
    z_abs = ((p_med - c_med) / c_iqr).abs().mean(axis=1)
    # Fraction of extreme epochs (|z| > 5 in any feature)
    f_med = df[feat_cols].median()
    f_mad = (df[feat_cols] - f_med).abs().median().replace(0, 1.0) * 1.4826
    z_ep = ((df[feat_cols] - f_med) / f_mad).abs().max(axis=1)
    df_tmp = pd.DataFrame({group_col: df[group_col].values, "extreme_ep": z_ep.values > 6.0})
    ext_rate = df_tmp.groupby(group_col)["extreme_ep"].mean()

    rows = []
    for pid in sorted(p_med.index):
        sub = df[df[group_col] == pid]
        cls_counts = sub["target_binary"].value_counts().to_dict()
        rows.append({
            "participant_id": str(pid),
            "n_epochs": int(len(sub)),
            "class_0_epochs": int(cls_counts.get(0, 0)),
            "class_1_epochs": int(cls_counts.get(1, 0)),
            "median_profile_iqr_dist": round(float(z_abs.loc[pid]), 3),
            "extreme_epoch_pct_z_gt_6": round(float(ext_rate.loc[pid] * 100.0), 1),
        })
    return sorted(rows, key=lambda r: r["median_profile_iqr_dist"], reverse=True)


def run_diagnostics() -> dict:
    # 1. EPIStress
    s_raw = pd.read_parquet(PROJECT_ROOT / "data" / "features" / "epistress_features.parquet")
    s_bin = s_raw[s_raw["target_binary"].isin([0, 1])].copy()
    s_meta = [
        "participant_id", "session_id", "task_name", "condition_category", "target_binary",
        "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
        "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
        "valence_score", "arousal_score",
    ]
    s_feats = sorted([c for c in s_bin.columns if c not in s_meta])
    s_power = sorted([c for c in s_feats if "abs_power" in c or "total_power" in c])
    s_rel = sorted([c for c in s_feats if "rel_power" in c])
    s_ratio = sorted([c for c in s_feats if "ratio" in c])
    s_asym = sorted([c for c in s_feats if "asymmetry" in c])
    s_spec55 = sorted(s_power + s_rel + s_ratio + s_asym)

    # Check calibration ref epoch availability per participant
    calib_mask = (s_bin["task_name"] == "relaxation_video") & (s_bin["epoch_id"] < 75)
    calib_counts = s_bin[calib_mask].groupby("participant_id").size().to_dict()
    eval_bin = s_bin[~calib_mask]

    # Confound check: rest vs stress epoch counts per participant
    s_rest_eval = eval_bin[eval_bin["target_binary"] == 0].groupby("participant_id").size()
    s_stress_eval = eval_bin[eval_bin["target_binary"] == 1].groupby("participant_id").size()

    epistress_diag = {
        "total_raw_epochs": int(len(s_raw)),
        "binary_epochs": int(len(s_bin)),
        "strict_calib_ref_epochs": int(calib_mask.sum()),
        "strict_eval_epochs": int(len(eval_bin)),
        "n_participants": int(s_bin["participant_id"].nunique()),
        "feature_count_full": len(s_feats),
        "feature_count_spectral_55": len(s_spec55),
        "p_over_n_participants_full": round(len(s_feats) / s_bin["participant_id"].nunique(), 2),
        "p_over_n_participants_spec55": round(len(s_spec55) / s_bin["participant_id"].nunique(), 2),
        "class_distribution_eval": {str(k): int(v) for k, v in eval_bin["target_binary"].value_counts().sort_index().items()},
        "class_imbalance_ratio_eval": round(float((eval_bin["target_binary"] == 1).sum() / max((eval_bin["target_binary"] == 0).sum(), 1)), 2),
        "task_counts": {str(k): int(v) for k, v in s_bin["task_name"].value_counts().items()},
        "min_calib_ref_epochs": int(min(calib_counts.values())),
        "max_calib_ref_epochs": int(max(calib_counts.values())),
        "min_eval_rest_epochs_per_subj": int(s_rest_eval.min()),
        "max_eval_rest_epochs_per_subj": int(s_rest_eval.max()),
        "variance_checks": _variance_summary(s_bin, s_feats),
        "collinearity_full_107": _collinearity_summary(s_bin, s_feats),
        "collinearity_spec_55": _collinearity_summary(s_bin, s_spec55),
        "participant_profiles_sorted_by_outlier_dist": _participant_outlier_summary(eval_bin, s_spec55),
    }

    # 2. Mendeley GAD-7
    a_raw = pd.read_parquet(PROJECT_ROOT / "data" / "features" / "anxiety_gad7_features.parquet")
    a_meta = ["participant_id", "gad7_group", "target_binary", "epoch_id", "start_time_sec", "end_time_sec"]
    a_feats = sorted([c for c in a_raw.columns if c not in a_meta])
    a_asym = sorted([c for c in a_feats if c.startswith("asymmetry_")])
    a_rel = sorted([c for c in a_feats if "_rel_power_" in c])
    a_ratio = sorted([c for c in a_feats if "_ratio_" in c])

    anxiety_diag = {
        "total_epochs": int(len(a_raw)),
        "n_participants": int(a_raw["participant_id"].nunique()),
        "n_anxiety_participants": int(a_raw[a_raw["target_binary"] == 1]["participant_id"].nunique()),
        "n_control_participants": int(a_raw[a_raw["target_binary"] == 0]["participant_id"].nunique()),
        "epochs_per_participant": sorted(a_raw.groupby("participant_id").size().unique().tolist()),
        "feature_count_full": len(a_feats),
        "feature_count_rel_power": len(a_rel),
        "feature_count_ratios": len(a_ratio),
        "feature_count_asymmetries": len(a_asym),
        "p_over_n_participants_full": round(len(a_feats) / a_raw["participant_id"].nunique(), 2),
        "class_distribution": {str(k): int(v) for k, v in a_raw["target_binary"].value_counts().sort_index().items()},
        "class_imbalance_ratio": round(float((a_raw["target_binary"] == 1).sum() / max((a_raw["target_binary"] == 0).sum(), 1)), 2),
        "variance_checks": _variance_summary(a_raw, a_feats),
        "collinearity_full_345": _collinearity_summary(a_raw, a_feats),
        "participant_profiles_top10_outliers": _participant_outlier_summary(a_raw, a_feats)[:10],
    }

    report = {"epistress": epistress_diag, "anxiety_gad7": anxiety_diag}
    out_path = PROJECT_ROOT / "reports" / "optimization_dataset_diagnostics.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== EPISTRESS DIAGNOSTICS ===")
    print(f"Participants: {epistress_diag['n_participants']}, Binary epochs: {epistress_diag['binary_epochs']}, Strict eval: {epistress_diag['strict_eval_epochs']} (calib ref: {epistress_diag['strict_calib_ref_epochs']})")
    print(f"Class dist (eval): {epistress_diag['class_distribution_eval']} (ratio {epistress_diag['class_imbalance_ratio_eval']}:1)")
    print(f"p/N full={epistress_diag['p_over_n_participants_full']}, spec55={epistress_diag['p_over_n_participants_spec55']}")
    print(f"Collinear pairs >0.95: full={epistress_diag['collinearity_full_107']['n_pairs_gt_095']}, spec55={epistress_diag['collinearity_spec_55']['n_pairs_gt_095']}")
    print(f"Variance checks: {epistress_diag['variance_checks']}")
    print("Top 5 outlier participants:", [(r['participant_id'], r['median_profile_iqr_dist'], r['extreme_epoch_pct_z_gt_6']) for r in epistress_diag['participant_profiles_sorted_by_outlier_dist'][:5]])
    print()
    print("=== MENDELEY GAD-7 DIAGNOSTICS ===")
    print(f"Participants: {anxiety_diag['n_participants']} ({anxiety_diag['n_anxiety_participants']} anxiety, {anxiety_diag['n_control_participants']} control), Epochs: {anxiety_diag['total_epochs']} ({anxiety_diag['epochs_per_participant']}/subj)")
    print(f"Features: full={anxiety_diag['feature_count_full']} (p/N={anxiety_diag['p_over_n_participants_full']}!!), rel={anxiety_diag['feature_count_rel_power']}, ratios={anxiety_diag['feature_count_ratios']}, asym={anxiety_diag['feature_count_asymmetries']}")
    print(f"Collinear pairs >0.95: {anxiety_diag['collinearity_full_345']['n_pairs_gt_095']}")
    print(f"Variance checks: {anxiety_diag['variance_checks']}")
    print("Top 5 outlier participants:", [(r['participant_id'], r['median_profile_iqr_dist'], r['extreme_epoch_pct_z_gt_6']) for r in anxiety_diag['participant_profiles_top10_outliers'][:5]])
    print(f"\nSaved: {out_path}")
    return report


if __name__ == "__main__":
    run_diagnostics()
