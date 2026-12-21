#!/usr/bin/env python
"""
ANTIGRAVITY Anxiety Model Optimization Pipeline (Mendeley GAD-7, N=38 Non-Epilepsy Cohort).
Strictly protects all existing production models, dashboard, security, and reports.

Protocol:
- Primary CV: Exact 5-fold GroupKFold matching scripts/train_anxiety_models.py (reproduces 52.52% ± 8.31%).
- Stability Check: 38-fold Leave-One-Subject-Out (LOSO) on top candidates to expose lucky-split overfitting!
- Also reports participant-level aggregated prediction accuracy (1 vote per 5-min recording, matching
  the true trait GAD-7 clinical label unit) clearly SEPARATED from epoch-level metrics.
- ALL scalers, feature selectors, PCA, and hyperparameter searches fitted strictly inside training folds.
- Saves best exploratory candidate separately to models/candidates/anxiety_best_candidate.joblib.
  NEVER overwrites models/anxiety_pipeline.joblib.
"""

from __future__ import annotations
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.seed import set_seed
from src.validation.evaluator import assert_no_participant_leakage

SEED = 42


def _build_anxiety_views() -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    df = pd.read_parquet(PROJECT_ROOT / "data" / "features" / "anxiety_gad7_features.parquet")
    meta_cols = ["participant_id", "gad7_group", "target_binary", "epoch_id", "start_time_sec", "end_time_sec"]
    full_345 = [c for c in df.columns if c not in meta_cols]
    rel_70 = [c for c in full_345 if "_rel_power_" in c]
    ratios_comp_70 = [
        c for c in full_345
        if ("_ratio_" in c or "spectral_entropy" in c or "petrosian_fractal_dimension" in c)
    ]
    asym_9 = [c for c in full_345 if c.startswith("asymmetry_")]
    faa_fba_6 = [c for c in asym_9 if "FAA" in c or "FBA" in c]
    frontal_chs = ("AF3_", "AF4_", "F3_", "F4_", "F7_", "F8_")
    frontal_cols = [c for c in full_345 if c.startswith(frontal_chs) or ("FAA" in c or "FBA" in c)]
    rel_plus_asym = rel_70 + asym_9

    subsets = {
        "full_345": full_345,
        "rel_70": rel_70,
        "ratios_comp_70": ratios_comp_70,
        "frontal_150": frontal_cols,
        "rel_plus_asym_79": rel_plus_asym,
        "asym_9_exploratory": asym_9,
        "faa_fba_6_exploratory": faa_fba_6,
    }
    return df, subsets


def _eval_cv(
    name: str,
    df: pd.DataFrame,
    feat_cols: List[str],
    splits: List[Tuple[np.ndarray, np.ndarray]],
    fit_pred_fn: Callable,
    track_fs: bool = False,
) -> Dict[str, Any]:
    X = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
    y = df["target_binary"].to_numpy(dtype=int)
    groups = df["participant_id"].to_numpy()

    fold_rows = []
    all_yt, all_yp = [], []
    all_pids, all_yt_p, all_prob_p = [], [], []
    sel_counts: Dict[str, int] = {}

    for f_idx, (tr_idx, te_idx) in enumerate(splits):
        assert_no_participant_leakage(groups[tr_idx], groups[te_idx])
        res = fit_pred_fn(X[tr_idx], y[tr_idx], groups[tr_idx], X[te_idx])
        if track_fs and isinstance(res, tuple):
            y_pred, y_prob, sel_idx = res
            for si in sel_idx:
                fn = feat_cols[int(si)]
                sel_counts[fn] = sel_counts.get(fn, 0) + 1
        else:
            y_pred, y_prob = res

        yt = y[te_idx]
        cm = confusion_matrix(yt, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        bal = float(balanced_accuracy_score(yt, y_pred))
        mf1 = float(f1_score(yt, y_pred, average="macro", zero_division=0))

        fold_rows.append({
            "candidate": name,
            "fold_index": f_idx + 1,
            "n_test_subjects": int(len(np.unique(groups[te_idx]))),
            "sample_count": int(len(yt)),
            "balanced_acc": round(bal, 4),
            "macro_f1": round(mf1, 4),
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        })
        all_yt.extend(yt.tolist())
        all_yp.extend(np.asarray(y_pred, dtype=int).tolist())
        all_pids.extend(groups[te_idx].tolist())
        all_yt_p.extend(yt.tolist())
        all_prob_p.extend(np.asarray(y_prob, dtype=np.float64).tolist())

    cm_all = confusion_matrix(all_yt, all_yp, labels=[0, 1])
    tn, fp, fn, tp = cm_all.ravel()
    p_sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    p_spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    # Participant-level aggregated voting (1 prediction per subject — matches GAD-7 trait label!)
    subj_df = pd.DataFrame({"pid": all_pids, "yt": all_yt_p, "prob": all_prob_p}).groupby("pid").mean()
    s_yt = subj_df["yt"].astype(int).to_numpy()
    s_yp = (subj_df["prob"].to_numpy() >= 0.5).astype(int)
    s_bal = float(balanced_accuracy_score(s_yt, s_yp))
    s_mf1 = float(f1_score(s_yt, s_yp, average="macro", zero_division=0))

    bal_arr = np.array([r["balanced_acc"] for r in fold_rows])
    f1_arr = np.array([r["macro_f1"] for r in fold_rows])

    return {
        "candidate": name,
        "feature_count": len(feat_cols),
        "mean_balanced_acc_pct": round(float(np.mean(bal_arr)) * 100.0, 2),
        "std_balanced_acc_pct": round(float(np.std(bal_arr)) * 100.0, 2),
        "pooled_balanced_acc_pct": round(((p_sens + p_spec) / 2.0) * 100.0, 2),
        "mean_macro_f1_pct": round(float(np.mean(f1_arr)) * 100.0, 2),
        "pooled_sensitivity_pct": round(p_sens * 100.0, 2),
        "pooled_specificity_pct": round(p_spec * 100.0, 2),
        "subj_level_bal_acc_pct": round(s_bal * 100.0, 2),
        "subj_level_macro_f1_pct": round(s_mf1 * 100.0, 2),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "fold_rows": fold_rows,
        "selected_counts": sel_counts,
    }


def _pipe_fn(factory: Callable[[], Pipeline]) -> Callable:
    def _fn(X_tr, y_tr, g_tr, X_te):
        pipe = factory().fit(X_tr, y_tr)
        if hasattr(pipe, "predict_proba"):
            prob = pipe.predict_proba(X_te)[:, 1]
            pred = (prob >= 0.5).astype(int)
        else:
            df_val = pipe.decision_function(X_te)
            prob = 1.0 / (1.0 + np.exp(-np.clip(df_val, -20.0, 20.0)))
            pred = pipe.predict(X_te)
        return pred, prob
    return _fn


def _hgb_fn(scaler_cls=StandardScaler, max_depth=3, l2_reg=2.0):
    def _fn(X_tr, y_tr, g_tr, X_te):
        sc = scaler_cls().fit(X_tr)
        sw = compute_sample_weight("balanced", y_tr)
        clf = HistGradientBoostingClassifier(
            max_depth=max_depth, l2_regularization=l2_reg, min_samples_leaf=25,
            learning_rate=0.05, max_iter=120, random_state=SEED,
        ).fit(sc.transform(X_tr), y_tr, sample_weight=sw)
        prob = clf.predict_proba(sc.transform(X_te))[:, 1]
        return (prob >= 0.5).astype(int), prob
    return _fn


def _selectk_fn(k: int, model_factory: Callable, scaler_cls=RobustScaler):
    def _fn(X_tr, y_tr, g_tr, X_te):
        sc = scaler_cls().fit(X_tr)
        Xtr_s, Xte_s = sc.transform(X_tr), sc.transform(X_te)
        sel = SelectKBest(f_classif, k=min(k, X_tr.shape[1])).fit(Xtr_s, y_tr)
        clf = model_factory().fit(sel.transform(Xtr_s), y_tr)
        if hasattr(clf, "predict_proba"):
            prob = clf.predict_proba(sel.transform(Xte_s))[:, 1]
            pred = (prob >= 0.5).astype(int)
        else:
            df_v = clf.decision_function(sel.transform(Xte_s))
            prob = 1.0 / (1.0 + np.exp(-np.clip(df_v, -20.0, 20.0)))
            pred = clf.predict(sel.transform(Xte_s))
        return pred, prob, np.where(sel.get_support())[0]
    return _fn


def main() -> int:
    t0 = time.time()
    set_seed(SEED)
    print("=== ANTIGRAVITY ANXIETY MODEL OPTIMIZATION (Mendeley GAD-7, N=38 Non-Epilepsy) ===")
    df, subsets = _build_anxiety_views()

    X_dummy = df[subsets["full_345"]].to_numpy(dtype=np.float64)
    y_all = df["target_binary"].to_numpy(dtype=int)
    groups = df["participant_id"].to_numpy()
    gkf5_splits = list(GroupKFold(n_splits=5).split(X_dummy, y_all, groups=groups))
    loso_splits = list(LeaveOneGroupOut().split(X_dummy, y_all, groups=groups))

    # Candidate definitions: (name, subset_key, fit_pred_fn, track_fs)
    candidates: List[Tuple[str, str, Callable, bool]] = [
        # 1. Exact baseline reproduction (matches scripts/train_anxiety_models.py!)
        ("Baseline: Full-345 | RF (default, bal)", "full_345",
         _pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEED, n_jobs=-1))])), False),
        ("Null: Dummy Most Frequent", "full_345",
         _pipe_fn(lambda: Pipeline([("m", DummyClassifier(strategy="most_frequent"))])), False),
        ("Null: Dummy Stratified", "full_345",
         _pipe_fn(lambda: Pipeline([("m", DummyClassifier(strategy="stratified", random_state=SEED))])), False),
        # 2. Model families on Full-345 with StandardScaler & RobustScaler
        ("Full-345 | RF (d=4, leaf=15, bal, Robust)", "full_345",
         _pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("m", RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=15, class_weight="balanced", random_state=SEED, n_jobs=-1))])), False),
        ("Full-345 | ExtraTrees (d=5, leaf=15, bal, Robust)", "full_345",
         _pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("m", ExtraTreesClassifier(n_estimators=200, max_depth=5, min_samples_leaf=15, class_weight="balanced", random_state=SEED, n_jobs=-1))])), False),
        ("Full-345 | HistGB (d=3, L2=2.0, bal, Robust)", "full_345", _hgb_fn(RobustScaler, 3, 2.0), False),
        ("Full-345 | LogReg L2 (C=0.01, bal, Robust)", "full_345",
         _pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("m", LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000, random_state=SEED))])), False),
        ("Full-345 | LogReg L1 (C=0.05, bal, Robust)", "full_345",
         _pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("m", LogisticRegression(penalty="l1", solver="saga", C=0.05, class_weight="balanced", max_iter=1500, random_state=SEED))])), False),
        ("Full-345 | LinearSVC (C=0.005, bal, Robust)", "full_345",
         _pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("m", LinearSVC(C=0.005, class_weight="balanced", max_iter=3000, random_state=SEED))])), False),
        ("Full-345 | RBF-SVM (C=0.5, bal, Robust)", "full_345",
         _pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("m", SVC(kernel="rbf", C=0.5, class_weight="balanced", probability=True, random_state=SEED))])), False),
        ("Full-345 | Shrinkage LDA (lsqr, Robust)", "full_345",
         _pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("m", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])), False),
        # 3. In-fold dimensionality reduction & controlled feature selection
        ("Full-345 | SelectK=10 + LogReg (C=0.1, Robust)", "full_345",
         _selectk_fn(10, lambda: LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED), RobustScaler), True),
        ("Full-345 | SelectK=20 + RBF-SVM (C=0.5, Robust)", "full_345",
         _selectk_fn(20, lambda: SVC(kernel="rbf", C=0.5, class_weight="balanced", probability=True, random_state=SEED), RobustScaler), True),
        ("Full-345 | SelectK=15 + RF (d=4, leaf=15, Robust)", "full_345",
         _selectk_fn(15, lambda: RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=15, class_weight="balanced", random_state=SEED, n_jobs=-1), RobustScaler), True),
        ("Full-345 | PCA(n=10) + LogReg (C=0.1, Robust)", "full_345",
         _pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("pca", PCA(n_components=10, random_state=SEED)), ("m", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED))])), False),
        # 4. Predefined neurophysiological subsets
        ("RelPower-70 | LogReg L2 (C=0.05, bal, Std)", "rel_70",
         _pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=SEED))])), False),
        ("RelPower-70 | RBF-SVM (C=0.5, bal, Std)", "rel_70",
         _pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", SVC(kernel="rbf", C=0.5, class_weight="balanced", probability=True, random_state=SEED))])), False),
        ("RelPower-70 | RF (d=4, leaf=15, bal, Std)", "rel_70",
         _pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=15, class_weight="balanced", random_state=SEED, n_jobs=-1))])), False),
        ("Ratios+Comp-70 | LogReg L2 (C=0.05, bal, Robust)", "ratios_comp_70",
         _pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("m", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=SEED))])), False),
        ("Frontal-150 | LogReg L2 (C=0.05, bal, Robust)", "frontal_150",
         _pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("m", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=SEED))])), False),
        ("Rel+Asym-79 | LogReg L2 (C=0.05, bal, Std)", "rel_plus_asym_79",
         _pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=SEED))])), False),
        # 5. EXPLORATORY Hemispheric Asymmetry subsets (clearly flagged!)
        ("[EXPLORATORY] Asym-9 | LogReg L2 (C=0.1, bal, Std)", "asym_9_exploratory",
         _pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED))])), False),
        ("[EXPLORATORY] Asym-9 | LogReg L2 (C=0.1, bal, Robust)", "asym_9_exploratory",
         _pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("m", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED))])), False),
        ("[EXPLORATORY] Asym-9 | RBF-SVM (C=0.5, bal, Std)", "asym_9_exploratory",
         _pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", SVC(kernel="rbf", C=0.5, class_weight="balanced", probability=True, random_state=SEED))])), False),
        ("[EXPLORATORY] Asym-9 | ExtraTrees (d=4, leaf=15, bal)", "asym_9_exploratory",
         _pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", ExtraTreesClassifier(n_estimators=200, max_depth=4, min_samples_leaf=15, class_weight="balanced", random_state=SEED, n_jobs=-1))])), False),
        ("[EXPLORATORY] Asym-9 | Shrinkage LDA (lsqr, Std)", "asym_9_exploratory",
         _pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])), False),
        ("[EXPLORATORY] FAA+FBA-6 | LogReg L2 (C=0.1, bal, Std)", "faa_fba_6_exploratory",
         _pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED))])), False),
        ("[EXPLORATORY] FAA+FBA-6 | RBF-SVM (C=0.5, bal, Std)", "faa_fba_6_exploratory",
         _pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", SVC(kernel="rbf", C=0.5, class_weight="balanced", probability=True, random_state=SEED))])), False),
    ]

    results = []
    all_fold_rows = []
    fs_rows = []

    for name, skey, fn, track_fs in candidates:
        res = _eval_cv(name, df, subsets[skey], gkf5_splits, fn, track_fs=track_fs)
        res["subset_key"] = skey
        results.append(res)
        all_fold_rows.extend(res["fold_rows"])
        print(f"  [{name:55s}] 5-GKF={res['mean_balanced_acc_pct']:5.2f}% ± {res['std_balanced_acc_pct']:5.2f}% | Pooled={res['pooled_balanced_acc_pct']:5.2f}% | SubjBal={res['subj_level_bal_acc_pct']:5.2f}%", flush=True)
        if track_fs and res["selected_counts"]:
            for fname, cnt in sorted(res["selected_counts"].items(), key=lambda x: x[1], reverse=True):
                fs_rows.append({"candidate": name, "feature": fname, "folds_selected_out_of_5": cnt})

    base_res = results[0]
    summary_rows = []
    for r in results:
        summary_rows.append({
            "candidate": r["candidate"],
            "subset_key": r["subset_key"],
            "feature_count": r["feature_count"],
            "mean_balanced_acc_pct": r["mean_balanced_acc_pct"],
            "std_balanced_acc_pct": r["std_balanced_acc_pct"],
            "pooled_balanced_acc_pct": r["pooled_balanced_acc_pct"],
            "mean_macro_f1_pct": r["mean_macro_f1_pct"],
            "pooled_sensitivity_pct": r["pooled_sensitivity_pct"],
            "pooled_specificity_pct": r["pooled_specificity_pct"],
            "subj_level_bal_acc_pct": r["subj_level_bal_acc_pct"],
            "subj_level_macro_f1_pct": r["subj_level_macro_f1_pct"],
            "delta_vs_baseline_pp": round(r["mean_balanced_acc_pct"] - base_res["mean_balanced_acc_pct"], 2),
            "tn": r["tn"], "fp": r["fp"], "fn": r["fn"], "tp": r["tp"],
        })
    summary_rows.sort(key=lambda x: x["pooled_balanced_acc_pct"], reverse=True)

    # Anti-Overfitting Stability Check: 38-fold LOSO on Baseline + Top 5 candidates!
    print("\n=== 38-FOLD LOSO ANTI-OVERFITTING STABILITY CHECK (Baseline + Top 5) ===")
    cand_lookup = {c[0]: c for c in candidates}
    top_check_names = [base_res["candidate"]]
    for r in summary_rows:
        if r["candidate"] not in top_check_names and not r["candidate"].startswith("Null:"):
            top_check_names.append(r["candidate"])
        if len(top_check_names) >= 6:
            break

    loso_checks = []
    for cname in top_check_names:
        _, skey, fn, _ = cand_lookup[cname]
        X_s = df[subsets[skey]].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
        all_yt_l, all_yp_l = [], []
        subj_probs = []
        for tr_idx, te_idx in loso_splits:
            assert_no_participant_leakage(groups[tr_idx], groups[te_idx])
            yp, pr = fn(X_s[tr_idx], y_all[tr_idx], groups[tr_idx], X_s[te_idx])
            all_yt_l.extend(y_all[te_idx].tolist())
            all_yp_l.extend(np.asarray(yp, dtype=int).tolist())
            subj_probs.append((int(y_all[te_idx][0]), float(np.mean(pr))))
        cm_l = confusion_matrix(all_yt_l, all_yp_l, labels=[0, 1])
        tn_l, fp_l, fn_l, tp_l = cm_l.ravel()
        sens_l = float(tp_l / (tp_l + fn_l)) if (tp_l + fn_l) > 0 else 0.0
        spec_l = float(tn_l / (tn_l + fp_l)) if (tn_l + fp_l) > 0 else 0.0
        p_bal_l = ((sens_l + spec_l) / 2.0) * 100.0
        s_yt = np.array([x[0] for x in subj_probs])
        s_yp = np.array([1 if x[1] >= 0.5 else 0 for x in subj_probs])
        s_bal_l = balanced_accuracy_score(s_yt, s_yp) * 100.0
        loso_row = {
            "candidate": cname,
            "loso38_pooled_bal_acc_pct": round(p_bal_l, 2),
            "loso38_sens_pct": round(sens_l * 100.0, 2),
            "loso38_spec_pct": round(spec_l * 100.0, 2),
            "loso38_subj_level_bal_acc_pct": round(s_bal_l, 2),
        }
        loso_checks.append(loso_row)
        print(f"  LOSO-38 [{cname:52s}] PooledBal={p_bal_l:5.2f}% (Sens={sens_l*100:.1f}%, Spec={spec_l*100:.1f}%) | SubjBal={s_bal_l:5.2f}%", flush=True)

    # Save reports
    rep_dir = PROJECT_ROOT / "reports"
    pd.DataFrame(summary_rows).to_csv(rep_dir / "optimization_anxiety_results.csv", index=False)
    pd.DataFrame(all_fold_rows).to_csv(rep_dir / "optimization_anxiety_per_fold.csv", index=False)
    pd.DataFrame(fs_rows).to_csv(rep_dir / "optimization_anxiety_feature_selection.csv", index=False)

    # Save best candidate separately (NEVER overwriting models/anxiety_pipeline.joblib!)
    best_row = next(r for r in summary_rows if not r["candidate"].startswith("Null:"))
    cand_dir = PROJECT_ROOT / "models" / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    best_cols = subsets[best_row["subset_key"]]
    X_full = df[best_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
    sc_obj = RobustScaler() if "Robust" in best_row["candidate"] else StandardScaler()
    Xs_full = sc_obj.fit_transform(X_full)
    if "LogReg" in best_row["candidate"]:
        c_val = 0.1 if "C=0.1" in best_row["candidate"] else 0.05
        mdl_obj = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=SEED).fit(Xs_full, y_all)
    elif "RBF-SVM" in best_row["candidate"]:
        mdl_obj = SVC(kernel="rbf", C=0.5, class_weight="balanced", probability=True, random_state=SEED).fit(Xs_full, y_all)
    elif "ExtraTrees" in best_row["candidate"]:
        mdl_obj = ExtraTreesClassifier(n_estimators=200, max_depth=4, min_samples_leaf=15, class_weight="balanced", random_state=SEED, n_jobs=-1).fit(Xs_full, y_all)
    else:
        mdl_obj = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEED, n_jobs=-1).fit(Xs_full, y_all)

    cand_path = cand_dir / "anxiety_best_candidate.joblib"
    joblib.dump({
        "candidate_name": best_row["candidate"],
        "subset_key": best_row["subset_key"],
        "feature_names": best_cols,
        "feature_count": len(best_cols),
        "scaler": sc_obj,
        "model": mdl_obj,
        "cv_metrics": best_row,
        "loso38_check": next((x for x in loso_checks if x["candidate"] == best_row["candidate"]), None),
        "deployment_status": "EXPLORATORY_CANDIDATE_NOT_FOR_CLINICAL_DEPLOYMENT",
        "clinical_warning": "Non-epilepsy young adult cohort (N=38). Small sample size; requires external validation.",
        "random_seed": SEED,
    }, cand_path)

    out_json = {
        "project_title": "Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis",
        "baseline_reproduction": {
            "candidate": base_res["candidate"],
            "mean_balanced_acc_pct": base_res["mean_balanced_acc_pct"],
            "std_balanced_acc_pct": base_res["std_balanced_acc_pct"],
            "pooled_balanced_acc_pct": base_res["pooled_balanced_acc_pct"],
        },
        "best_candidate": best_row,
        "candidate_artifact_path": str(cand_path.relative_to(PROJECT_ROOT)),
        "all_results": summary_rows,
        "loso38_stability_checks": loso_checks,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (rep_dir / "optimization_anxiety_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nElapsed: {out_json['elapsed_seconds']}s | Saved candidate: {cand_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
