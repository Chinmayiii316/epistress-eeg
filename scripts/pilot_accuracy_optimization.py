#!/usr/bin/env python
"""
Pilot Accuracy Optimization Pipeline for Calibrated Stress Detection.
Tests feature transformations:
1. Spectral dB calibration only (Current Baseline: 66.89%)
2. Time-domain Z-score baseline calibration only
3. Combined Spectral dB + Time-domain baseline Z-score calibration
4. Relative power & ratio calibration
5. In-fold SelectKBest feature selection (k=30, k=50, k=75)
Across models:
- Random Forest (depth=8)
- Extra Trees (depth=8)
- HistGradientBoosting (max_iter=100)
- Logistic Regression (L1 & L2)
Strict temporal split (first 5 min rest reference, evaluating second 5 min rest + tasks).
18-fold LOSO cross-validation with zero leakage.
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.validation.evaluator import assert_no_participant_leakage

def run_pilot():
    print("=" * 80)
    print("PILOT ACCURACY OPTIMIZATION ON STRICT TEMPORAL SPLIT")
    print("=" * 80)

    feat_path = PROJECT_ROOT / "data" / "features" / "epistress_features.parquet"
    df_raw = pd.read_parquet(feat_path)
    df_target = df_raw[df_raw["target_binary"].isin([0, 1])].copy()

    meta_cols = [
        "participant_id", "session_id", "task_name", "condition_category", "target_binary",
        "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
        "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
        "valence_score", "arousal_score"
    ]
    feature_cols = sorted([c for c in df_target.columns if c not in meta_cols])
    power_cols = sorted([c for c in feature_cols if "abs_power" in c or "total_power" in c])
    rel_power_cols = sorted([c for c in feature_cols if "rel_power" in c])
    ratio_cols = sorted([c for c in feature_cols if "ratio" in c])
    asym_cols = sorted([c for c in feature_cols if "asymmetry" in c])
    time_cols = sorted([c for c in feature_cols if any(k in c for k in ["mean", "std", "var", "rms", "ptp", "skew", "kurt", "zero_crossing", "hjorth"])])

    # Strict temporal split
    # Reference: epochs < 75 of relaxation_video
    # Evaluation set: remaining epochs (epoch_id >= 75) + all task epochs
    calib_mask = (df_target["task_name"] == "relaxation_video") & (df_target["epoch_id"] < 75)
    eval_mask = ~calib_mask

    df_calib_ref = df_target[calib_mask].copy()
    df_eval = df_target[eval_mask].copy()

    print(f"Total calibration epochs: {len(df_calib_ref)}, Evaluation epochs: {len(df_eval)}")

    # Compute baseline reference per participant from df_calib_ref
    pids = sorted(df_target["participant_id"].unique())
    p_spectral_medians = {}
    p_time_means = {}
    p_time_stds = {}
    p_rel_medians = {}
    p_ratio_medians = {}

    for p in pids:
        p_ref = df_calib_ref[df_calib_ref["participant_id"] == p]
        p_spectral_medians[p] = p_ref[power_cols].median()
        p_time_means[p] = p_ref[time_cols].mean()
        p_time_stds[p] = p_ref[time_cols].std().replace(0.0, 1.0)
        p_rel_medians[p] = p_ref[rel_power_cols].median()
        p_ratio_medians[p] = p_ref[ratio_cols].median()

    eps = 1e-6

    # 1. Dataset Config A: Spectral dB Calibration Only (Current Baseline)
    df_cfg_A = df_eval.copy()
    for p in pids:
        m = df_cfg_A["participant_id"] == p
        for c in power_cols:
            denom = p_spectral_medians[p][c] + eps
            numer = np.maximum(df_cfg_A.loc[m, c].values + eps, 1e-12)
            df_cfg_A.loc[m, c] = 10.0 * np.log10(numer / denom)

    # 2. Dataset Config B: Time-Domain Baseline Z-Score Calibration Only
    df_cfg_B = df_eval.copy()
    for p in pids:
        m = df_cfg_B["participant_id"] == p
        for c in time_cols:
            mu = p_time_means[p][c]
            sig = p_time_stds[p][c] + eps
            df_cfg_B.loc[m, c] = (df_cfg_B.loc[m, c].values - mu) / sig

    # 3. Dataset Config C: Combined Spectral dB + Time-Domain Z-Score Calibration
    df_cfg_C = df_cfg_A.copy()
    for p in pids:
        m = df_cfg_C["participant_id"] == p
        for c in time_cols:
            mu = p_time_means[p][c]
            sig = p_time_stds[p][c] + eps
            df_cfg_C.loc[m, c] = (df_cfg_C.loc[m, c].values - mu) / sig

    # 4. Dataset Config D: All Domains Calibrated (Spectral dB + Relative Diff + Ratio dB + Time Z-score)
    df_cfg_D = df_cfg_C.copy()
    for p in pids:
        m = df_cfg_D["participant_id"] == p
        for c in rel_power_cols:
            df_cfg_D.loc[m, c] = df_cfg_D.loc[m, c].values - p_rel_medians[p][c]
        for c in ratio_cols:
            denom = p_ratio_medians[p][c] + eps
            numer = np.maximum(df_cfg_D.loc[m, c].values + eps, 1e-12)
            df_cfg_D.loc[m, c] = 10.0 * np.log10(numer / denom)

    # Fast evaluation helper
    def test_loso(df_in, feats, model_fn, select_k=None):
        X = df_in[feats].values
        y = df_in["target_binary"].values.astype(int)
        groups = df_in["participant_id"].values
        splitter = LeaveOneGroupOut()
        fold_accs = []
        for tr, te in splitter.split(X, y, groups=groups):
            X_tr, X_te = X[tr], X[te]
            y_tr, y_te = y[tr], y[te]
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)
            if select_k is not None and select_k < X_tr.shape[1]:
                sel = SelectKBest(f_classif, k=select_k)
                X_tr_s = sel.fit_transform(X_tr_s, y_tr)
                X_te_s = sel.transform(X_te_s)
            clf = model_fn()
            clf.fit(X_tr_s, y_tr)
            preds = clf.predict(X_te_s)
            fold_accs.append(balanced_accuracy_score(y_te, preds))
        return np.mean(fold_accs), np.std(fold_accs), fold_accs

    print("\nEvaluating pilot candidates (18-fold LOSO strict split)...")

    # Benchmarks to test
    experiments = [
        ("Config A: Spectral dB Only (Reference)", df_cfg_A, feature_cols, lambda: RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1), None),
        ("Config A + Extra Trees (depth=8)", df_cfg_A, feature_cols, lambda: ExtraTreesClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1), None),
        ("Config A + Extra Trees (depth=12)", df_cfg_A, feature_cols, lambda: ExtraTreesClassifier(n_estimators=100, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1), None),
        ("Config A + HistGradientBoosting", df_cfg_A, feature_cols, lambda: HistGradientBoostingClassifier(max_iter=100, class_weight="balanced", random_state=42), None),
        ("Config A + RF + In-Fold SelectK=50", df_cfg_A, feature_cols, lambda: RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1), 50),
        ("Config B: Time-Domain Z-Score Only + RF", df_cfg_B, feature_cols, lambda: RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1), None),
        ("Config B: Time-Domain Z-Score Only + Logistic (L1)", df_cfg_B, feature_cols, lambda: LogisticRegression(penalty="l1", solver="liblinear", C=0.1, class_weight="balanced", random_state=42), None),
        ("Config C: Combined Spectral dB + Time Z + RF", df_cfg_C, feature_cols, lambda: RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1), None),
        ("Config C: Combined + Extra Trees (depth=8)", df_cfg_C, feature_cols, lambda: ExtraTreesClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1), None),
        ("Config C: Combined + Logistic Regression (L1, C=0.1)", df_cfg_C, feature_cols, lambda: LogisticRegression(penalty="l1", solver="liblinear", C=0.1, class_weight="balanced", random_state=42), None),
        ("Config C: Combined + Logistic Regression (L2, C=1.0)", df_cfg_C, feature_cols, lambda: LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42), None),
        ("Config D: All Domains Calibrated + RF", df_cfg_D, feature_cols, lambda: RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1), None),
        ("Config D: All Domains Calibrated + Extra Trees (depth=8)", df_cfg_D, feature_cols, lambda: ExtraTreesClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1), None),
        ("Config D + Extra Trees + In-Fold SelectK=50", df_cfg_D, feature_cols, lambda: ExtraTreesClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1), 50),
    ]

    for name, df_in, feats, model_fn, sel_k in experiments:
        mean_acc, std_acc, _ = test_loso(df_in, feats, model_fn, select_k=sel_k)
        print(f"| {name:<55} | {mean_acc*100:6.2f}% ± {std_acc*100:5.2f}% | Delta vs 66.89%: {(mean_acc - 0.6689)*100:+5.2f}% |")

if __name__ == "__main__":
    run_pilot()
