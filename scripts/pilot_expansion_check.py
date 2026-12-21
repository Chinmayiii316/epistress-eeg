#!/usr/bin/env python
"""
Pilot Expansion & Calibration Verification Script.
Evaluates:
1. Exact Reproduction of the 69.25% Benchmark
2. Robust Dispersion-Aware Calibration (IQR-scaled decibels)
3. Expanded Spectral Features (69 features: adding TAR, BAR, Spectral Entropy, FTA, TBA)
4. Alternative Classifiers (Shrinkage LDA, SVM-RBF, Linear SVM, ElasticNet, HistGB)
5. Nested In-Fold Hyperparameter Tuning for RF
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix

PROJECT_ROOT = Path(r"C:\Users\chinm\epistress-eeg")
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.seed import set_seed
from src.validation.evaluator import assert_no_participant_leakage

set_seed(42)

# Load Features
feat_path = PROJECT_ROOT / "data" / "features" / "epistress_features.parquet"
df_raw = pd.read_parquet(feat_path)
df_target = df_raw[df_raw["target_binary"].isin([0, 1])].copy()

# Base columns
meta_cols = [
    "participant_id", "session_id", "task_name", "condition_category", "target_binary",
    "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
    "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
    "valence_score", "arousal_score"
]
feature_cols = sorted([c for c in df_target.columns if c not in meta_cols])
power_cols = sorted([c for c in feature_cols if "abs_power" in c or "total_power" in c])
rel_cols = sorted([c for c in feature_cols if "rel_power" in c])
ratio_cols = sorted([c for c in feature_cols if "ratio" in c])
asym_cols = sorted([c for c in feature_cols if "asymmetry" in c])
time_cols = sorted([c for c in feature_cols if any(k in c for k in ["mean", "std", "var", "rms", "ptp", "skew", "kurt", "zero_crossing", "hjorth"])])
spectral_55_cols = sorted(power_cols + rel_cols + ratio_cols + asym_cols)

print(f"Base Spectral Features: {len(spectral_55_cols)}")

# Engineer Extended Spectral Features
epsilon = 1e-6
channels = ["RAW_AF7", "RAW_AF8", "RAW_TP9", "RAW_TP10"]

# 1. Theta/Alpha Ratio (TAR)
new_tar_cols = []
for ch in channels:
    col_name = f"{ch}_ratio_theta_over_alpha"
    df_target[col_name] = df_target[f"{ch}_abs_power_theta"] / (df_target[f"{ch}_abs_power_alpha"] + epsilon)
    new_tar_cols.append(col_name)

# 2. Beta/Alpha Ratio (BAR)
new_bar_cols = []
for ch in channels:
    col_name = f"{ch}_ratio_beta_over_alpha"
    df_target[col_name] = df_target[f"{ch}_abs_power_beta"] / (df_target[f"{ch}_abs_power_alpha"] + epsilon)
    new_bar_cols.append(col_name)

# 3. Spectral Entropy
entropy_cols = sorted([f"{ch}_spectral_entropy" for ch in channels])

# 4. Frontal Theta Asymmetry (FTA) & Temporal Beta Asymmetry (TBA)
df_target["asymmetry_FTA_AF8_AF7"] = np.log(df_target["RAW_AF8_abs_power_theta"] + epsilon) - np.log(df_target["RAW_AF7_abs_power_theta"] + epsilon)
df_target["asymmetry_TBA_TP10_TP9"] = np.log(df_target["RAW_TP10_abs_power_beta"] + epsilon) - np.log(df_target["RAW_TP9_abs_power_beta"] + epsilon)
new_asym_cols = ["asymmetry_FTA_AF8_AF7", "asymmetry_TBA_TP10_TP9"]

extended_ratio_cols = sorted(ratio_cols + new_tar_cols + new_bar_cols)
extended_asym_cols = sorted(asym_cols + new_asym_cols)
spectral_69_cols = sorted(power_cols + rel_cols + extended_ratio_cols + entropy_cols + extended_asym_cols)
print(f"Extended Spectral Features: {len(spectral_69_cols)} (added {len(spectral_69_cols) - len(spectral_55_cols)} features)")

# Strict Temporal Split: First 5 min rest (epochs 0-74) strictly as reference
calib_mask = (df_target["task_name"] == "relaxation_video") & (df_target["epoch_id"] < 75)
eval_mask = ~calib_mask

df_calib_ref = df_target[calib_mask].copy()
df_eval = df_target[eval_mask].copy()
pids = sorted(df_target["participant_id"].unique())

print(f"Calibration reference epochs: {len(df_calib_ref)}, Evaluation epochs: {len(df_eval)}")

# Build Participant Baseline Reference Dictionaries
ref_dict = {
    "spectral_med": {},
    "rel_med": {},
    "ratio_med": {},
    "entropy_med": {},
    "spectral_iqr": {},
    "ratio_iqr": {}
}

for p in pids:
    p_ref = df_calib_ref[df_calib_ref["participant_id"] == p]
    ref_dict["spectral_med"][p] = p_ref[power_cols].median()
    ref_dict["rel_med"][p] = p_ref[rel_cols].median()
    ref_dict["ratio_med"][p] = p_ref[extended_ratio_cols].median()
    ref_dict["entropy_med"][p] = p_ref[entropy_cols].median()

    # Calculate IQR in decibels
    p_power_db = 10.0 * np.log10(np.maximum(p_ref[power_cols].values + epsilon, 1e-12))
    p_iqr = np.percentile(p_power_db, 75, axis=0) - np.percentile(p_power_db, 25, axis=0)
    ref_dict["spectral_iqr"][p] = pd.Series(p_iqr, index=power_cols)

    p_ratio_db = 10.0 * np.log10(np.maximum(p_ref[extended_ratio_cols].values + epsilon, 1e-12))
    p_r_iqr = np.percentile(p_ratio_db, 75, axis=0) - np.percentile(p_ratio_db, 25, axis=0)
    ref_dict["ratio_iqr"][p] = pd.Series(p_r_iqr, index=extended_ratio_cols)

# 1. Dataset 1: Standard Calibrated (55 features) - Exact Benchmark Config
df_std_55 = df_eval.copy()
for p in pids:
    m = df_std_55["participant_id"] == p
    for c in power_cols:
        denom = max(ref_dict["spectral_med"][p][c] + epsilon, 1e-12)
        numer = np.maximum(df_std_55.loc[m, c].values + epsilon, 1e-12)
        df_std_55.loc[m, c] = 10.0 * np.log10(numer / denom)
    for c in rel_cols:
        df_std_55.loc[m, c] = df_std_55.loc[m, c].values - ref_dict["rel_med"][p][c]
    for c in ratio_cols:
        denom = max(ref_dict["ratio_med"][p][c] + epsilon, 1e-12)
        numer = np.maximum(df_std_55.loc[m, c].values + epsilon, 1e-12)
        df_std_55.loc[m, c] = 10.0 * np.log10(numer / denom)

# 2. Dataset 2: Robust Dispersion-Aware Calibrated (55 features)
df_rob_55 = df_eval.copy()
for p in pids:
    m = df_rob_55["participant_id"] == p
    for c in power_cols:
        iqr_scale = max(ref_dict["spectral_iqr"][p][c] + 1.0, 1.0)  # +1.0 dB minimum scale
        denom = max(ref_dict["spectral_med"][p][c] + epsilon, 1e-12)
        numer = np.maximum(df_rob_55.loc[m, c].values + epsilon, 1e-12)
        delta_db = 10.0 * np.log10(numer / denom)
        df_rob_55.loc[m, c] = delta_db / iqr_scale
    for c in rel_cols:
        df_rob_55.loc[m, c] = df_rob_55.loc[m, c].values - ref_dict["rel_med"][p][c]
    for c in ratio_cols:
        iqr_scale = max(ref_dict["ratio_iqr"][p][c] + 1.0, 1.0)
        denom = max(ref_dict["ratio_med"][p][c] + epsilon, 1e-12)
        numer = np.maximum(df_rob_55.loc[m, c].values + epsilon, 1e-12)
        delta_db = 10.0 * np.log10(numer / denom)
        df_rob_55.loc[m, c] = delta_db / iqr_scale

# 3. Dataset 3: Standard Calibrated (69 Extended Features)
df_std_69 = df_eval.copy()
for p in pids:
    m = df_std_69["participant_id"] == p
    for c in power_cols:
        denom = max(ref_dict["spectral_med"][p][c] + epsilon, 1e-12)
        numer = np.maximum(df_std_69.loc[m, c].values + epsilon, 1e-12)
        df_std_69.loc[m, c] = 10.0 * np.log10(numer / denom)
    for c in rel_cols:
        df_std_69.loc[m, c] = df_std_69.loc[m, c].values - ref_dict["rel_med"][p][c]
    for c in extended_ratio_cols:
        denom = max(ref_dict["ratio_med"][p][c] + epsilon, 1e-12)
        numer = np.maximum(df_std_69.loc[m, c].values + epsilon, 1e-12)
        df_std_69.loc[m, c] = 10.0 * np.log10(numer / denom)
    for c in entropy_cols:
        df_std_69.loc[m, c] = df_std_69.loc[m, c].values - ref_dict["entropy_med"][p][c]

# 4. Dataset 4: Robust Calibrated (69 Extended Features)
df_rob_69 = df_eval.copy()
for p in pids:
    m = df_rob_69["participant_id"] == p
    for c in power_cols:
        iqr_scale = max(ref_dict["spectral_iqr"][p][c] + 1.0, 1.0)
        denom = max(ref_dict["spectral_med"][p][c] + epsilon, 1e-12)
        numer = np.maximum(df_rob_69.loc[m, c].values + epsilon, 1e-12)
        df_rob_69.loc[m, c] = (10.0 * np.log10(numer / denom)) / iqr_scale
    for c in rel_cols:
        df_rob_69.loc[m, c] = df_rob_69.loc[m, c].values - ref_dict["rel_med"][p][c]
    for c in extended_ratio_cols:
        iqr_scale = max(ref_dict["ratio_iqr"][p][c] + 1.0, 1.0)
        denom = max(ref_dict["ratio_med"][p][c] + epsilon, 1e-12)
        numer = np.maximum(df_rob_69.loc[m, c].values + epsilon, 1e-12)
        df_rob_69.loc[m, c] = (10.0 * np.log10(numer / denom)) / iqr_scale
    for c in entropy_cols:
        df_rob_69.loc[m, c] = df_rob_69.loc[m, c].values - ref_dict["entropy_med"][p][c]

print("Datasets constructed successfully.")

# Evaluation Helper
def eval_loso(df_in, feat_list, model_fn):
    X = df_in[feat_list].values
    y = df_in["target_binary"].values.astype(int)
    groups = df_in["participant_id"].values
    
    splitter = LeaveOneGroupOut()
    fold_scores = []
    sens_list = []
    spec_list = []
    
    for tr_idx, te_idx in splitter.split(X, y, groups=groups):
        assert_no_participant_leakage(groups[tr_idx], groups[te_idx])
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        
        clf = model_fn()
        clf.fit(X_tr_s, y_tr)
        y_pred = clf.predict(X_te_s)
        
        ba = balanced_accuracy_score(y_te, y_pred)
        cm = confusion_matrix(y_te, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        
        fold_scores.append(ba)
        sens_list.append(sens)
        spec_list.append(spec)
        
    return {
        "mean_ba": np.mean(fold_scores),
        "std_ba": np.std(fold_scores),
        "mean_sens": np.mean(sens_list),
        "mean_spec": np.mean(spec_list),
        "folds": fold_scores
    }

# Nested Tuning Evaluator
def eval_loso_nested_rf(df_in, feat_list):
    X = df_in[feat_list].values
    y = df_in["target_binary"].values.astype(int)
    groups = df_in["participant_id"].values
    
    splitter = LeaveOneGroupOut()
    fold_scores = []
    sens_list = []
    spec_list = []
    chosen_params = []
    
    param_grid = [
        {"max_depth": 5, "min_samples_leaf": 1},
        {"max_depth": 5, "min_samples_leaf": 2},
        {"max_depth": 6, "min_samples_leaf": 1},
        {"max_depth": 6, "min_samples_leaf": 2},
        {"max_depth": 7, "min_samples_leaf": 1},
        {"max_depth": 7, "min_samples_leaf": 2},
    ]
    
    for tr_idx, te_idx in splitter.split(X, y, groups=groups):
        assert_no_participant_leakage(groups[tr_idx], groups[te_idx])
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        groups_tr = groups[tr_idx]
        
        # Inner CV strictly on 17 training participants (5-fold GroupKFold)
        inner_cv = GroupKFold(n_splits=5)
        best_p = None
        best_inner_ba = -1.0
        
        for p in param_grid:
            inner_bas = []
            for in_tr, in_val in inner_cv.split(X_tr, y_tr, groups=groups_tr):
                sc = StandardScaler()
                X_in_tr = sc.fit_transform(X_tr[in_tr])
                X_in_val = sc.transform(X_tr[in_val])
                
                m = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=p["max_depth"],
                    min_samples_leaf=p["min_samples_leaf"],
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1
                )
                m.fit(X_in_tr, y_tr[in_tr])
                pred_val = m.predict(X_in_val)
                inner_bas.append(balanced_accuracy_score(y_tr[in_val], pred_val))
                
            mean_in_ba = np.mean(inner_bas)
            if mean_in_ba > best_inner_ba:
                best_inner_ba = mean_in_ba
                best_p = p
                
        chosen_params.append(best_p)
        
        # Fit final model on full training fold with best_p
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        
        final_clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=best_p["max_depth"],
            min_samples_leaf=best_p["min_samples_leaf"],
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
        final_clf.fit(X_tr_s, y_tr)
        y_pred = final_clf.predict(X_te_s)
        
        ba = balanced_accuracy_score(y_te, y_pred)
        cm = confusion_matrix(y_te, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        
        fold_scores.append(ba)
        sens_list.append(sens)
        spec_list.append(spec)
        
    return {
        "mean_ba": np.mean(fold_scores),
        "std_ba": np.std(fold_scores),
        "mean_sens": np.mean(sens_list),
        "mean_spec": np.mean(spec_list),
        "folds": fold_scores,
        "chosen_params": chosen_params
    }

print("\n--- RUNNING SYSTEMATIC CANDIDATE EVALUATIONS ---")
candidates = [
    # 1. Benchmark Reproduction
    ("1. Benchmark: Spectral-55 Std Calib (RF depth=6)", df_std_55, spectral_55_cols, lambda: RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1)),
    
    # 2. Robust Dispersion-Aware Calibration
    ("2. Robust Calib: Spectral-55 (IQR-scaled, RF depth=6)", df_rob_55, spectral_55_cols, lambda: RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1)),
    
    # 3. Spectral Feature Expansion (69 features)
    ("3. Feature Expansion: Spectral-69 Std Calib (RF depth=6)", df_std_69, spectral_69_cols, lambda: RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1)),
    ("4. Feature Expansion + Robust Calib: Spectral-69 (RF depth=6)", df_rob_69, spectral_69_cols, lambda: RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1)),

    # 4. Alternative Classifiers on Spectral-55
    ("5. Classifier: Shrinkage LDA (Spectral-55)", df_std_55, spectral_55_cols, lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ("6. Classifier: SVM-RBF (C=1.0, Spectral-55)", df_std_55, spectral_55_cols, lambda: SVC(kernel="rbf", C=1.0, class_weight="balanced", probability=True, random_state=42)),
    ("7. Classifier: Linear SVM (C=0.1, Spectral-55)", df_std_55, spectral_55_cols, lambda: SVC(kernel="linear", C=0.1, class_weight="balanced", probability=True, random_state=42)),
    ("8. Classifier: ElasticNet (L1=0.5, C=0.1, Spectral-55)", df_std_55, spectral_55_cols, lambda: LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.1, class_weight="balanced", max_iter=500, random_state=42)),
    ("9. Classifier: HistGradientBoosting (depth=4, Spectral-55)", df_std_55, spectral_55_cols, lambda: HistGradientBoostingClassifier(max_depth=4, class_weight="balanced", random_state=42)),
    
    # 5. Alternative Classifiers on Spectral-69
    ("10. Classifier: Shrinkage LDA (Spectral-69)", df_std_69, spectral_69_cols, lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ("11. Classifier: SVM-RBF (C=1.0, Spectral-69)", df_std_69, spectral_69_cols, lambda: SVC(kernel="rbf", C=1.0, class_weight="balanced", probability=True, random_state=42)),

    # 6. Hybrid Soft-Voting Ensemble
    ("12. Ensemble: RF(depth=6) + Shrinkage LDA (Spectral-55)", df_std_55, spectral_55_cols, lambda: VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1)),
            ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        ],
        voting="soft"
    )),
    ("13. Ensemble: RF(depth=6) + SVM-RBF (Spectral-55)", df_std_55, spectral_55_cols, lambda: VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1)),
            ("svm", SVC(kernel="rbf", C=1.0, class_weight="balanced", probability=True, random_state=42))
        ],
        voting="soft"
    ))
]

results = {}
bench_folds = None

for name, d_in, f_cols, m_fn in candidates:
    res = eval_loso(d_in, f_cols, m_fn)
    results[name] = res
    if "1. Benchmark" in name:
        bench_folds = np.array(res["folds"])
    
    diff = np.array(res["folds"]) - bench_folds
    t_stat, t_pval = stats.ttest_rel(res["folds"], bench_folds) if not np.all(diff == 0) else (0.0, 1.0)
    try:
        w_res = stats.wilcoxon(res["folds"], bench_folds, alternative="two-sided")
        w_pval = float(w_res.pvalue)
    except Exception:
        w_pval = 1.0
        
    wins = int(np.sum(diff > 0.001))
    losses = int(np.sum(diff < -0.001))
    ties = int(np.sum(np.abs(diff) <= 0.001))
    
    print(f"{name:58s} | BalAcc: {res['mean_ba']*100:5.2f}% +/- {res['std_ba']*100:5.2f}% | Sens: {res['mean_sens']*100:5.2f}% | Spec: {res['mean_spec']*100:5.2f}% | Delta: {np.mean(diff)*100:+5.2f}% | W/L/T: {wins:2d}/{losses:2d}/{ties:2d} | t-p: {t_pval:.4f} | W-p: {w_pval:.4f}")

# Nested In-fold Tuning
print("\nEvaluating Nested In-Fold RF Tuning on Spectral-55...")
nested_res = eval_loso_nested_rf(df_std_55, spectral_55_cols)
diff_nested = np.array(nested_res["folds"]) - bench_folds
t_stat, t_pval = stats.ttest_rel(nested_res["folds"], bench_folds)
try:
    w_res = stats.wilcoxon(nested_res["folds"], bench_folds, alternative="two-sided")
    w_pval = float(w_res.pvalue)
except Exception:
    w_pval = 1.0
wins_n = int(np.sum(diff_nested > 0.001))
losses_n = int(np.sum(diff_nested < -0.001))
ties_n = int(np.sum(np.abs(diff_nested) <= 0.001))

print(f"{'14. In-Fold Nested Tuned RF (Spectral-55)':58s} | BalAcc: {nested_res['mean_ba']*100:5.2f}% +/- {nested_res['std_ba']*100:5.2f}% | Sens: {nested_res['mean_sens']*100:5.2f}% | Spec: {nested_res['mean_spec']*100:5.2f}% | Delta: {np.mean(diff_nested)*100:+5.2f}% | W/L/T: {wins_n:2d}/{losses_n:2d}/{ties_n:2d} | t-p: {t_pval:.4f} | W-p: {w_pval:.4f}")
print("Chosen params in nested folds:", [f"{p['max_depth']}-{p['min_samples_leaf']}" for p in nested_res["chosen_params"]])
