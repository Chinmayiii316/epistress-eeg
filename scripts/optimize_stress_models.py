#!/usr/bin/env python
"""
ANTIGRAVITY Stress Model Optimization Pipeline (EPIStress, N=18 Epilepsy Cohort).
Strictly protects all existing production models, dashboard, security, and reports.

Protocol:
- 18-fold Leave-One-Subject-Out (LOSO) cross-validation with assert_no_participant_leakage().
- Strict temporal split: pre-task resting epochs (0..74) reserved ONLY for participant baseline calibration;
  evaluation uses strictly the remaining 9,804 epochs.
- ALL scalers, feature selectors, and hyperparameter searches are fitted strictly inside training folds.
- Compares every candidate against the exact reproduced 69.25% ± 10.96% benchmark with paired
  t-test, Wilcoxon signed-rank, 95% CI, wins/losses/ties, and Benjamini-Hochberg FDR correction.
- Saves best candidate separately to models/candidates/stress_best_candidate.joblib (NEVER overwrites models/*.joblib).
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
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.seed import set_seed
from src.validation.evaluator import assert_no_participant_leakage

SEED = 42
EPS = 1e-6


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * (n / np.arange(1, n + 1))
    ranked = np.clip(np.minimum.accumulate(ranked[::-1])[::-1], 0.0, 1.0)
    q = np.empty(n, dtype=np.float64)
    q[order] = ranked
    return q


def _build_stress_feature_views() -> Tuple[Dict[str, Tuple[pd.DataFrame, List[str]]], pd.DataFrame]:
    """
    Construct strictly pre-task-calibrated feature views for EPIStress under the exact
    strict temporal split (calib_ref: relaxation_video & epoch_id < 75; eval: 9,804 epochs).
    """
    df_raw = pd.read_parquet(PROJECT_ROOT / "data" / "features" / "epistress_features.parquet")
    df_target = df_raw[df_raw["target_binary"].isin([0, 1])].copy()

    meta_cols = [
        "participant_id", "session_id", "task_name", "condition_category", "target_binary",
        "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
        "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
        "valence_score", "arousal_score",
    ]
    feature_cols = sorted([c for c in df_target.columns if c not in meta_cols])
    power_cols = sorted([c for c in feature_cols if "abs_power" in c or "total_power" in c])
    rel_cols = sorted([c for c in feature_cols if "rel_power" in c])
    ratio_cols = sorted([c for c in feature_cols if "ratio" in c])
    asym_cols = sorted([c for c in feature_cols if "asymmetry" in c])
    entropy_cols = sorted([c for c in feature_cols if "spectral_entropy" in c])
    pfd_cols = sorted([c for c in feature_cols if c.endswith("_pfd")])
    spec_55 = sorted(power_cols + rel_cols + ratio_cols + asym_cols)
    spec_63 = sorted(spec_55 + entropy_cols + pfd_cols)

    calib_mask = (df_target["task_name"] == "relaxation_video") & (df_target["epoch_id"] < 75)
    df_ref = df_target[calib_mask].copy()
    df_eval = df_target[~calib_mask].copy()
    pids = sorted(df_target["participant_id"].unique())

    def _calibrate(
        calib_asym: bool = False,
        winsor_db: float | None = None,
        include_entropy_pfd: bool = False,
    ) -> pd.DataFrame:
        out = df_eval.copy()
        for p in pids:
            pr = df_ref[df_ref["participant_id"] == p]
            m = out["participant_id"] == p
            for c in power_cols:
                denom = max(float(pr[c].median()) + EPS, 1e-12)
                numer = np.maximum(out.loc[m, c].to_numpy(dtype=np.float64) + EPS, 1e-12)
                vals = 10.0 * np.log10(numer / denom)
                if winsor_db is not None:
                    vals = np.clip(vals, -winsor_db, winsor_db)
                out.loc[m, c] = vals
            for c in rel_cols:
                out.loc[m, c] = out.loc[m, c].to_numpy(dtype=np.float64) - float(pr[c].median())
            for c in ratio_cols:
                denom = max(float(pr[c].median()) + EPS, 1e-12)
                numer = np.maximum(out.loc[m, c].to_numpy(dtype=np.float64) + EPS, 1e-12)
                vals = 10.0 * np.log10(numer / denom)
                if winsor_db is not None:
                    vals = np.clip(vals, -winsor_db, winsor_db)
                out.loc[m, c] = vals
            if calib_asym:
                for c in asym_cols:
                    out.loc[m, c] = out.loc[m, c].to_numpy(dtype=np.float64) - float(pr[c].median())
            if include_entropy_pfd:
                for c in entropy_cols + pfd_cols:
                    out.loc[m, c] = out.loc[m, c].to_numpy(dtype=np.float64) - float(pr[c].median())
        return out

    df_std = _calibrate(calib_asym=False, winsor_db=None, include_entropy_pfd=False)
    df_asym = _calibrate(calib_asym=True, winsor_db=None, include_entropy_pfd=False)
    df_win = _calibrate(calib_asym=False, winsor_db=15.0, include_entropy_pfd=False)
    df_asym_win = _calibrate(calib_asym=True, winsor_db=15.0, include_entropy_pfd=False)
    df_ext63 = _calibrate(calib_asym=True, winsor_db=15.0, include_entropy_pfd=True)

    # Regional-averaged compact 29-feature view (reduces dry-electrode noise & p/N ratio!)
    df_reg = df_asym_win[["participant_id", "task_name", "target_binary", "epoch_id"]].copy()
    reg_cols = []
    suffixes_pow = [
        "total_power", "abs_power_delta", "abs_power_theta",
        "abs_power_alpha", "abs_power_beta", "abs_power_gamma",
    ]
    suffixes_rel = [
        "rel_power_delta", "rel_power_theta", "rel_power_alpha",
        "rel_power_beta", "rel_power_gamma",
    ]
    suffixes_rat = ["ratio_beta_over_alpha_theta", "ratio_theta_over_beta"]
    for reg_name, ch_pair in [("Frontal", ["RAW_AF7", "RAW_AF8"]), ("Temporal", ["RAW_TP9", "RAW_TP10"])]:
        for suf in suffixes_pow + suffixes_rel + suffixes_rat:
            cname = f"{reg_name}_mean_{suf}"
            df_reg[cname] = df_asym_win[[f"{ch}_{suf}" for ch in ch_pair]].mean(axis=1)
            reg_cols.append(cname)
    for c in asym_cols:
        df_reg[c] = df_asym_win[c].values
        reg_cols.append(c)
    reg_cols = sorted(reg_cols)

    views = {
        "spec55_std": (df_std, spec_55),
        "spec55_asym": (df_asym, spec_55),
        "spec55_win15": (df_win, spec_55),
        "spec55_asym_win15": (df_asym_win, spec_55),
        "spec63_asym_win15_comp": (df_ext63, spec_63),
        "regional29_asym_win15": (df_reg, reg_cols),
    }
    return views, df_eval


def _eval_loso_candidate(
    name: str,
    df_view: pd.DataFrame,
    feat_cols: List[str],
    fit_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    track_selector: bool = False,
) -> Dict[str, Any]:
    """Run strict 18-fold LOSO with leakage assertion on every fold."""
    X = df_view[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
    y = df_view["target_binary"].to_numpy(dtype=int)
    groups = df_view["participant_id"].to_numpy()
    logo = LeaveOneGroupOut()

    fold_rows = []
    all_y_true, all_y_pred = [], []
    selected_counts: Dict[str, int] = {}

    for fold_idx, (tr_idx, te_idx) in enumerate(logo.split(X, y, groups)):
        assert_no_participant_leakage(groups[tr_idx], groups[te_idx])
        pid = str(groups[te_idx][0])
        res = fit_predict_fn(X[tr_idx], y[tr_idx], groups[tr_idx], X[te_idx])
        if track_selector and isinstance(res, tuple):
            y_pred, sel_indices = res
            for si in sel_indices:
                fn = feat_cols[int(si)]
                selected_counts[fn] = selected_counts.get(fn, 0) + 1
        else:
            y_pred = res

        yt = y[te_idx]
        cm = confusion_matrix(yt, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        bal = float(balanced_accuracy_score(yt, y_pred))
        mf1 = float(f1_score(yt, y_pred, average="macro", zero_division=0))

        fold_rows.append({
            "candidate": name,
            "participant_id": pid,
            "n_epochs": int(len(yt)),
            "balanced_acc": bal,
            "macro_f1": mf1,
            "sensitivity": sens,
            "specificity": spec,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        })
        all_y_true.extend(yt.tolist())
        all_y_pred.extend(np.asarray(y_pred, dtype=int).tolist())

    cm_all = confusion_matrix(all_y_true, all_y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm_all.ravel()
    p_sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    p_spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    bal_arr = np.array([r["balanced_acc"] for r in fold_rows])
    f1_arr = np.array([r["macro_f1"] for r in fold_rows])
    sens_arr = np.array([r["sensitivity"] for r in fold_rows])
    spec_arr = np.array([r["specificity"] for r in fold_rows])

    return {
        "candidate": name,
        "feature_count": len(feat_cols),
        "mean_balanced_acc_pct": round(float(np.mean(bal_arr)) * 100.0, 2),
        "std_balanced_acc_pct": round(float(np.std(bal_arr)) * 100.0, 2),
        "pooled_balanced_acc_pct": round(((p_sens + p_spec) / 2.0) * 100.0, 2),
        "mean_macro_f1_pct": round(float(np.mean(f1_arr)) * 100.0, 2),
        "mean_sensitivity_pct": round(float(np.mean(sens_arr)) * 100.0, 2),
        "mean_specificity_pct": round(float(np.mean(spec_arr)) * 100.0, 2),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "fold_rows": fold_rows,
        "bal_vec": bal_arr,
        "selected_counts": selected_counts,
    }


def _make_pipe_fn(pipeline_factory: Callable[[], Pipeline]) -> Callable:
    def _fn(X_tr, y_tr, g_tr, X_te):
        pipe = pipeline_factory()
        pipe.fit(X_tr, y_tr)
        return pipe.predict(X_te)
    return _fn


def _make_hgb_fn(scaler_cls, max_depth=3, l2_reg=1.0, min_leaf=30, lr=0.05, max_iter=150):
    def _fn(X_tr, y_tr, g_tr, X_te):
        sc = scaler_cls().fit(X_tr)
        sw = compute_sample_weight("balanced", y_tr)
        clf = HistGradientBoostingClassifier(
            max_depth=max_depth, l2_regularization=l2_reg, min_samples_leaf=min_leaf,
            learning_rate=lr, max_iter=max_iter, random_state=SEED,
        )
        clf.fit(sc.transform(X_tr), y_tr, sample_weight=sw)
        return clf.predict(sc.transform(X_te))
    return _fn


def _make_selectk_rf_fn(k: int, depth: int = 6, scaler_cls=StandardScaler):
    def _fn(X_tr, y_tr, g_tr, X_te):
        sc = scaler_cls().fit(X_tr)
        Xtr_s = sc.transform(X_tr)
        Xte_s = sc.transform(X_te)
        sel = SelectKBest(f_classif, k=min(k, X_tr.shape[1])).fit(Xtr_s, y_tr)
        clf = RandomForestClassifier(
            n_estimators=100, max_depth=depth, class_weight="balanced",
            random_state=SEED, n_jobs=-1,
        )
        clf.fit(sel.transform(Xtr_s), y_tr)
        return clf.predict(sel.transform(Xte_s)), np.where(sel.get_support())[0]
    return _fn


def _make_nested_rf_fn():
    """Strictly nested inner 5-fold GroupKFold selecting (max_depth, min_samples_leaf) on training 17 subjects only."""
    grid = [(5, 5), (5, 15), (6, 5), (6, 15), (7, 10)]
    def _fn(X_tr, y_tr, g_tr, X_te):
        gkf = GroupKFold(n_splits=5)
        best_score = -1.0
        best_cfg = (6, 5)
        for depth, mleaf in grid:
            scores = []
            for itr, iva in gkf.split(X_tr, y_tr, g_tr):
                sc = StandardScaler().fit(X_tr[itr])
                clf = RandomForestClassifier(
                    n_estimators=60, max_depth=depth, min_samples_leaf=mleaf,
                    class_weight="balanced", random_state=SEED, n_jobs=-1,
                )
                clf.fit(sc.transform(X_tr[itr]), y_tr[itr])
                scores.append(balanced_accuracy_score(y_tr[iva], clf.predict(sc.transform(X_tr[iva]))))
            m_sc = float(np.mean(scores))
            if m_sc > best_score:
                best_score = m_sc
                best_cfg = (depth, mleaf)
        sc_f = StandardScaler().fit(X_tr)
        clf_f = RandomForestClassifier(
            n_estimators=200, max_depth=best_cfg[0], min_samples_leaf=best_cfg[1],
            class_weight="balanced", random_state=SEED, n_jobs=-1,
        )
        clf_f.fit(sc_f.transform(X_tr), y_tr)
        return clf_f.predict(sc_f.transform(X_te))
    return _fn


def _make_tree_ensemble_fn(scaler_cls=StandardScaler):
    """Diverse tree-only soft-voting ensemble (RF + ExtraTrees + balanced HistGB)."""
    def _fn(X_tr, y_tr, g_tr, X_te):
        sc = scaler_cls().fit(X_tr)
        Xtr_s = sc.transform(X_tr)
        Xte_s = sc.transform(X_te)
        sw = compute_sample_weight("balanced", y_tr)
        rf = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1).fit(Xtr_s, y_tr)
        et = ExtraTreesClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1).fit(Xtr_s, y_tr)
        hgb = HistGradientBoostingClassifier(max_depth=3, l2_regularization=2.0, min_samples_leaf=30, learning_rate=0.05, max_iter=150, random_state=SEED).fit(Xtr_s, y_tr, sample_weight=sw)
        p = (rf.predict_proba(Xte_s)[:, 1] + et.predict_proba(Xte_s)[:, 1] + hgb.predict_proba(Xte_s)[:, 1]) / 3.0
        return (p >= 0.5).astype(int)
    return _fn


def main() -> int:
    t0 = time.time()
    set_seed(SEED)
    print("=== ANTIGRAVITY STRESS MODEL OPTIMIZATION (18-fold LOSO, Strict Temporal Split) ===")
    views, _ = _build_stress_feature_views()

    candidates: List[Tuple[str, str, Callable, bool]] = [
        # 1. Exact baseline reproduction
        ("Baseline: Spec-55 Std | RF (d=6, n=100, bal)", "spec55_std",
         _make_pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=SEED, n_jobs=-1))])), False),
        # Null dummies
        ("Null: Dummy Most Frequent", "spec55_std",
         _make_pipe_fn(lambda: Pipeline([("m", DummyClassifier(strategy="most_frequent"))])), False),
        ("Null: Dummy Stratified", "spec55_std",
         _make_pipe_fn(lambda: Pipeline([("m", DummyClassifier(strategy="stratified", random_state=SEED))])), False),
        # 2. Calibration refinements (holding RF d=6 constant!)
        ("Calib: Spec-55 AsymCalib | RF (d=6, bal)", "spec55_asym",
         _make_pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=SEED, n_jobs=-1))])), False),
        ("Calib: Spec-55 Winsor15 | RF (d=6, bal)", "spec55_win15",
         _make_pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=SEED, n_jobs=-1))])), False),
        ("Calib: Spec-55 Asym+Win15 | RF (d=6, bal)", "spec55_asym_win15",
         _make_pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=SEED, n_jobs=-1))])), False),
        ("Calib: Spec-63 Asym+Win15+Comp | RF (d=6, bal)", "spec63_asym_win15_comp",
         _make_pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=SEED, n_jobs=-1))])), False),
        ("Calib: Regional-29 Asym+Win15 | RF (d=6, bal)", "regional29_asym_win15",
         _make_pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=SEED, n_jobs=-1))])), False),
        # 3. Model families & regularization on Spec-55 Asym+Win15
        ("Model: Spec-55 Asym+Win15 | RF (d=6, n=300, leaf=10, bal_sub)", "spec55_asym_win15",
         _make_pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=10, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1))])), False),
        ("Model: Spec-55 Std | ExtraTrees (d=8, n=200, leaf=5, bal)", "spec55_std",
         _make_pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", ExtraTreesClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1))])), False),
        ("Model: Spec-55 Asym+Win15 | ExtraTrees (d=8, n=200, leaf=5, bal)", "spec55_asym_win15",
         _make_pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", ExtraTreesClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1))])), False),
        ("Model: Spec-55 Asym+Win15 | ExtraTrees (d=10, n=300, leaf=8, bal)", "spec55_asym_win15",
         _make_pipe_fn(lambda: Pipeline([("sc", StandardScaler()), ("m", ExtraTreesClassifier(n_estimators=300, max_depth=10, min_samples_leaf=8, class_weight="balanced", random_state=SEED, n_jobs=-1))])), False),
        ("Model: Spec-55 Asym+Win15 | HistGB (d=3, L2=2.0, bal)", "spec55_asym_win15",
         _make_hgb_fn(StandardScaler, max_depth=3, l2_reg=2.0, min_leaf=30, lr=0.05, max_iter=150), False),
        ("Model: Spec-55 Asym+Win15 | LogReg L2 (C=0.05, RobustScaler)", "spec55_asym_win15",
         _make_pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("m", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=SEED))])), False),
        ("Model: Spec-55 Asym+Win15 | LogReg L1 (C=0.05, RobustScaler)", "spec55_asym_win15",
         _make_pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("m", LogisticRegression(penalty="l1", solver="saga", C=0.05, class_weight="balanced", max_iter=1000, random_state=SEED))])), False),
        ("Model: Spec-55 Asym+Win15 | LinearSVC (C=0.01, RobustScaler)", "spec55_asym_win15",
         _make_pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("m", LinearSVC(C=0.01, class_weight="balanced", max_iter=3000, random_state=SEED))])), False),
        ("Model: Spec-55 Asym+Win15 | RBF-Nystroem + LogReg (C=0.5)", "spec55_asym_win15",
         _make_pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("ny", Nystroem(kernel="rbf", gamma=0.02, n_components=200, random_state=SEED)), ("m", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=SEED))])), False),
        ("Model: Spec-55 Asym+Win15 | Shrinkage LDA (lsqr)", "spec55_asym_win15",
         _make_pipe_fn(lambda: Pipeline([("sc", RobustScaler()), ("m", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])), False),
        # 4. Controlled in-fold feature selection (ANOVA F-test strictly on 17 train subjects)
        ("FeatSel: Spec-55 Asym+Win15 | SelectK=20 + RF (d=6)", "spec55_asym_win15", _make_selectk_rf_fn(20, 6), True),
        ("FeatSel: Spec-55 Asym+Win15 | SelectK=35 + RF (d=6)", "spec55_asym_win15", _make_selectk_rf_fn(35, 6), True),
        ("FeatSel: Spec-55 Std | SelectK=30 + RF (d=6)", "spec55_std", _make_selectk_rf_fn(30, 6), True),
        # 5. Diverse Tree-Only Soft-Voting Ensemble (RF + ExtraTrees + HistGB)
        ("Ensemble: Spec-55 Std | Tree Vote (RF+ET+HGB)", "spec55_std", _make_tree_ensemble_fn(StandardScaler), False),
        ("Ensemble: Spec-55 Asym+Win15 | Tree Vote (RF+ET+HGB)", "spec55_asym_win15", _make_tree_ensemble_fn(StandardScaler), False),
        # 6. Strictly Nested In-Fold Tuned RF
        ("Nested: Spec-55 Asym+Win15 | Inner-GKF Tuned RF", "spec55_asym_win15", _make_nested_rf_fn(), False),
    ]

    results = []
    all_fold_rows = []
    feat_sel_rows = []

    for name, view_key, fn, track_fs in candidates:
        df_v, cols = views[view_key]
        print(f"  Running [{name}] ...", flush=True)
        res = _eval_loso_candidate(name, df_v, cols, fn, track_selector=track_fs)
        res["view_key"] = view_key
        results.append(res)
        all_fold_rows.extend(res["fold_rows"])
        print(f"    -> BalAcc={res['mean_balanced_acc_pct']:.2f}% ± {res['std_balanced_acc_pct']:.2f}% | F1={res['mean_macro_f1_pct']:.2f}% | Sens={res['mean_sensitivity_pct']:.2f}% | Spec={res['mean_specificity_pct']:.2f}%", flush=True)
        if track_fs and res["selected_counts"]:
            for fn_name, cnt in sorted(res["selected_counts"].items(), key=lambda x: x[1], reverse=True):
                feat_sel_rows.append({"candidate": name, "feature": fn_name, "folds_selected_out_of_18": cnt})

    # Paired stats vs exact reproduced baseline
    base_res = results[0]
    base_vec = base_res["bal_vec"]
    p_vals_t = []
    summary_rows = []
    for r in results:
        diff = (r["bal_vec"] - base_vec) * 100.0
        mean_d = float(np.mean(diff))
        std_d = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        ci_lo = mean_d - 1.96 * std_d / np.sqrt(len(diff))
        ci_hi = mean_d + 1.96 * std_d / np.sqrt(len(diff))
        wins = int(np.sum(diff > 1e-6))
        losses = int(np.sum(diff < -1e-6))
        ties = int(len(diff) - wins - losses)
        if r["candidate"] == base_res["candidate"] or np.allclose(diff, 0.0):
            pt, pw = 1.0, 1.0
        else:
            _, pt = stats.ttest_rel(r["bal_vec"], base_vec)
            pt = float(pt) if np.isfinite(pt) else 1.0
            try:
                _, pw = stats.wilcoxon(diff[np.abs(diff) > 1e-12])
                pw = float(pw) if np.isfinite(pw) else 1.0
            except Exception:
                pw = 1.0
        p_vals_t.append(pt)
        summary_rows.append({
            "candidate": r["candidate"],
            "view_key": r["view_key"],
            "feature_count": r["feature_count"],
            "mean_balanced_acc_pct": r["mean_balanced_acc_pct"],
            "std_balanced_acc_pct": r["std_balanced_acc_pct"],
            "pooled_balanced_acc_pct": r["pooled_balanced_acc_pct"],
            "mean_macro_f1_pct": r["mean_macro_f1_pct"],
            "mean_sensitivity_pct": r["mean_sensitivity_pct"],
            "mean_specificity_pct": r["mean_specificity_pct"],
            "delta_vs_baseline_pp": round(mean_d, 2),
            "ci95_lo_pp": round(ci_lo, 2),
            "ci95_hi_pp": round(ci_hi, 2),
            "wins": wins, "losses": losses, "ties": ties,
            "paired_t_p": round(pt, 5),
            "wilcoxon_p": round(pw, 5),
            "tn": r["tn"], "fp": r["fp"], "fn": r["fn"], "tp": r["tp"],
        })

    q_vals = _benjamini_hochberg(np.array(p_vals_t))
    for i, row in enumerate(summary_rows):
        row["fdr_q_t"] = round(float(q_vals[i]), 5)
        row["fdr_sig_05"] = bool(q_vals[i] < 0.05 and row["delta_vs_baseline_pp"] > 0)

    summary_rows.sort(key=lambda x: x["mean_balanced_acc_pct"], reverse=True)

    # Save reports
    rep_dir = PROJECT_ROOT / "reports"
    pd.DataFrame(summary_rows).to_csv(rep_dir / "optimization_stress_results.csv", index=False)
    pd.DataFrame(all_fold_rows).to_csv(rep_dir / "optimization_stress_per_participant.csv", index=False)
    pd.DataFrame(feat_sel_rows).to_csv(rep_dir / "optimization_stress_feature_selection.csv", index=False)

    # Save best non-null candidate separately under models/candidates/ (NEVER overwrite models/*.joblib!)
    best_row = next(r for r in summary_rows if not r["candidate"].startswith("Null:"))
    cand_dir = PROJECT_ROOT / "models" / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    best_view_df, best_cols = views[best_row["view_key"]]
    # Fit a candidate artifact ONLY as a separate experimental artifact if it's a single-pipeline ExtraTrees/RF;
    # record exact config & note clearly it is NOT deployed over production.
    cand_payload = {
        "candidate_name": best_row["candidate"],
        "view_key": best_row["view_key"],
        "feature_names": best_cols,
        "feature_count": len(best_cols),
        "cv_metrics": best_row,
        "deployment_status": "CANDIDATE_NOT_DEPLOYED",
        "baseline_reproduced_pct": base_res["mean_balanced_acc_pct"],
        "random_seed": SEED,
        "note": (
            "Experimental candidate artifact saved separately from production models. "
            "Do NOT replace models/spectral_calibrated_stress_pipeline.joblib without statistical "
            "validation and inference compatibility tests."
        ),
    }
    # Fit a reproducible StandardScaler + ExtraTrees/RF artifact if winning candidate is single RF or ET
    X_full = best_view_df[best_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
    y_full = best_view_df["target_binary"].to_numpy(dtype=int)
    if "ExtraTrees" in best_row["candidate"]:
        depth = 10 if "d=10" in best_row["candidate"] else 8
        mleaf = 8 if "leaf=8" in best_row["candidate"] else 5
        n_est = 300 if "n=300" in best_row["candidate"] else 200
        sc_c = StandardScaler().fit(X_full)
        mdl_c = ExtraTreesClassifier(n_estimators=n_est, max_depth=depth, min_samples_leaf=mleaf, class_weight="balanced", random_state=SEED, n_jobs=-1).fit(sc_c.transform(X_full), y_full)
        cand_payload["scaler"] = sc_c
        cand_payload["model"] = mdl_c
    elif "Tree Vote" in best_row["candidate"]:
        sc_c = StandardScaler().fit(X_full)
        Xs = sc_c.transform(X_full)
        sw = compute_sample_weight("balanced", y_full)
        cand_payload["scaler"] = sc_c
        cand_payload["model_rf"] = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1).fit(Xs, y_full)
        cand_payload["model_et"] = ExtraTreesClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1).fit(Xs, y_full)
        cand_payload["model_hgb"] = HistGradientBoostingClassifier(max_depth=3, l2_regularization=2.0, min_samples_leaf=30, learning_rate=0.05, max_iter=150, random_state=SEED).fit(Xs, y_full, sample_weight=sw)
    elif "RF" in best_row["candidate"]:
        sc_c = StandardScaler().fit(X_full)
        cw = "balanced_subsample" if "bal_sub" in best_row["candidate"] else "balanced"
        mleaf = 10 if "leaf=10" in best_row["candidate"] else 1
        n_est = 300 if "n=300" in best_row["candidate"] else 100
        mdl_c = RandomForestClassifier(n_estimators=n_est, max_depth=6, min_samples_leaf=mleaf, class_weight=cw, random_state=SEED, n_jobs=-1).fit(sc_c.transform(X_full), y_full)
        cand_payload["scaler"] = sc_c
        cand_payload["model"] = mdl_c

    cand_path = cand_dir / "stress_best_candidate.joblib"
    joblib.dump(cand_payload, cand_path)

    out_json = {
        "project_title": "Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis",
        "baseline_reproduction": {
            "candidate": base_res["candidate"],
            "mean_balanced_acc_pct": base_res["mean_balanced_acc_pct"],
            "std_balanced_acc_pct": base_res["std_balanced_acc_pct"],
            "mean_macro_f1_pct": base_res["mean_macro_f1_pct"],
        },
        "best_candidate": best_row,
        "candidate_artifact_path": str(cand_path.relative_to(PROJECT_ROOT)),
        "all_results": summary_rows,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (rep_dir / "optimization_stress_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    print("\n=== TOP 8 STRESS CANDIDATES ===")
    for r in summary_rows[:8]:
        print(f"  {r['candidate']:58s} | {r['mean_balanced_acc_pct']:5.2f}% ± {r['std_balanced_acc_pct']:5.2f}% | Δ={r['delta_vs_baseline_pp']:+5.2f}pp | t_p={r['paired_t_p']:.4f} | FDR={r['fdr_q_t']:.4f} | W/L/T={r['wins']}/{r['losses']}/{r['ties']}")
    print(f"\nElapsed: {out_json['elapsed_seconds']}s | Saved candidate: {cand_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
