#!/usr/bin/env python
"""
Model Investigation and Improvement Pipeline.
Implements Phases 2, 3, and 4:
- Model Comparison: Dummy, Logistic Regression (L1/L2), LinearSVC, Random Forest, HistGradientBoosting
- Feature Subdomain Investigation: Time-domain, Frequency-domain, Entropy/Nonlinear, Asymmetries, In-fold Selection
- Imbalance & Threshold Analysis: Default 0.50 threshold vs. Training-calibrated optimal Youden threshold
Strictly maintains participant-isolated cross-validation with zero leakage.
Saves all outputs to separate reports/investigation_* files without modifying existing baselines.
"""

from __future__ import annotations
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    precision_score,
    recall_score
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import setup_logger
from src.utils.seed import set_seed
from src.validation.evaluator import assert_no_participant_leakage

LOGGER = setup_logger("investigate_improvements")


def evaluate_participant_pipeline(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_factory,
    cv_strategy: str = "LOSO",
    feature_selector_k: int = None,
    tune_threshold: bool = False,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Evaluates a model pipeline with strict participant grouping and zero leakage.
    All scalers, feature selectors, and threshold tuners are fitted on training data only.
    """
    unique_groups = np.unique(groups)
    if cv_strategy == "LOSO":
        splitter = LeaveOneGroupOut()
        splits = list(splitter.split(X, y, groups=groups))
    else:
        splitter = GroupKFold(n_splits=5)
        splits = list(splitter.split(X, y, groups=groups))

    fold_metrics = []
    all_y_true = []
    all_y_pred = []
    all_y_scores = []

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        train_groups = groups[train_idx]
        test_groups = groups[test_idx]
        assert_no_participant_leakage(train_groups, test_groups)

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # 1. Scale strictly on training data
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 2. In-fold Feature Selection (if requested)
        if feature_selector_k is not None and feature_selector_k < X_train.shape[1]:
            selector = SelectKBest(f_classif, k=feature_selector_k)
            X_train_scaled = selector.fit_transform(X_train_scaled, y_train)
            X_test_scaled = selector.transform(X_test_scaled)

        # 3. Fit model
        model = model_factory()
        model.fit(X_train_scaled, y_train)

        # 4. Generate scores and predictions
        if hasattr(model, "predict_proba"):
            y_scores_train = model.predict_proba(X_train_scaled)[:, 1]
            y_scores_test = model.predict_proba(X_test_scaled)[:, 1]
        elif hasattr(model, "decision_function"):
            raw_scores_train = model.decision_function(X_train_scaled)
            raw_scores_test = model.decision_function(X_test_scaled)
            # Sigmoid scaling for decision function
            y_scores_train = 1.0 / (1.0 + np.exp(-raw_scores_train))
            y_scores_test = 1.0 / (1.0 + np.exp(-raw_scores_test))
        else:
            y_scores_test = model.predict(X_test_scaled).astype(float)
            y_scores_train = model.predict(X_train_scaled).astype(float)

        # 5. Threshold Selection (strictly on training data)
        threshold = 0.50
        if tune_threshold:
            # Find threshold maximizing balanced accuracy (Youden's J) on training data
            best_j = -1.0
            best_thresh = 0.50
            candidate_thresholds = np.linspace(0.1, 0.9, 81)
            for t_cand in candidate_thresholds:
                y_cand = (y_scores_train >= t_cand).astype(int)
                cm_cand = confusion_matrix(y_train, y_cand, labels=[0, 1])
                tn_c, fp_c, fn_c, tp_c = cm_cand.ravel()
                sens_c = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0 else 0.0
                spec_c = tn_c / (tn_c + fp_c) if (tn_c + fp_c) > 0 else 0.0
                j_score = (sens_c + spec_c) / 2.0
                if j_score > best_j:
                    best_j = j_score
                    best_thresh = t_cand
            threshold = best_thresh

        y_pred = (y_scores_test >= threshold).astype(int)

        # Calculate fold metrics
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        mf1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        f_cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = f_cm.ravel()
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        test_id = str(test_groups[0]) if len(np.unique(test_groups)) == 1 else f"fold_{fold_idx+1}"
        fold_metrics.append({
            "fold": fold_idx + 1,
            "test_id": test_id,
            "balanced_accuracy": float(bal_acc),
            "macro_f1": float(mf1),
            "sensitivity": float(sens),
            "specificity": float(spec),
            "threshold_used": float(threshold),
            "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
        })
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())
        all_y_scores.extend(y_scores_test.tolist())

    # Aggregate metrics
    bal_accs = [m["balanced_accuracy"] for m in fold_metrics]
    macro_f1s = [m["macro_f1"] for m in fold_metrics]
    sens_list = [m["sensitivity"] for m in fold_metrics]
    spec_list = [m["specificity"] for m in fold_metrics]

    ov_cm = confusion_matrix(all_y_true, all_y_pred, labels=[0, 1])
    ov_tn, ov_fp, ov_fn, ov_tp = ov_cm.ravel()
    pooled_sens = float(ov_tp / (ov_tp + ov_fn)) if (ov_tp + ov_fn) > 0 else 0.0
    pooled_spec = float(ov_tn / (ov_tn + ov_fp)) if (ov_tn + ov_fp) > 0 else 0.0
    pooled_bal_acc = float((pooled_sens + pooled_spec) / 2.0)
    prec_0 = float(ov_tn / (ov_tn + ov_fn)) if (ov_tn + ov_fn) > 0 else 0.0
    prec_1 = float(ov_tp / (ov_tp + ov_fp)) if (ov_tp + ov_fp) > 0 else 0.0

    return {
        "mean_balanced_accuracy": float(np.mean(bal_accs)),
        "std_balanced_accuracy": float(np.std(bal_accs)),
        "mean_macro_f1": float(np.mean(macro_f1s)),
        "std_macro_f1": float(np.std(macro_f1s)),
        "mean_sensitivity": float(np.mean(sens_list)),
        "mean_specificity": float(np.mean(spec_list)),
        "pooled_balanced_accuracy": pooled_bal_acc,
        "pooled_sensitivity": pooled_sens,
        "pooled_specificity": pooled_spec,
        "precision_class_0": prec_0,
        "precision_class_1": prec_1,
        "confusion_matrix": {"tn": int(ov_tn), "fp": int(ov_fp), "fn": int(ov_fn), "tp": int(ov_tp)},
        "fold_metrics": fold_metrics
    }


def run_phase2_model_comparison(X_dict: Dict[str, Any], seed: int = 42) -> List[Dict[str, Any]]:
    """Compare baseline models across both datasets."""
    LOGGER.info("--- Phase 2: Model Architecture Comparison ---")
    results = []

    models_to_test = {
        "Dummy Most Frequent": lambda: DummyClassifier(strategy="most_frequent"),
        "Dummy Stratified": lambda: DummyClassifier(strategy="stratified", random_state=seed),
        "Logistic Regression (L2, C=1.0)": lambda: LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
        "Logistic Regression (L1, C=0.1, liblinear)": lambda: LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced", C=0.1, random_state=seed),
        "Linear SVM (Balanced, C=0.1)": lambda: LinearSVC(class_weight="balanced", C=0.1, max_iter=2000, random_state=seed),
        "Random Forest (100 trees, Balanced, max_depth=8)": lambda: RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=seed, n_jobs=-1),
        "HistGradientBoosting (Balanced, max_iter=100)": lambda: HistGradientBoostingClassifier(class_weight="balanced", max_iter=100, random_state=seed)
    }

    for d_name, d_data in X_dict.items():
        X = d_data["X"]
        y = d_data["y"]
        groups = d_data["groups"]
        cv_strat = d_data["cv_strategy"]

        for m_name, m_fact in models_to_test.items():
            LOGGER.info("Running [%s] on [%s]...", m_name, d_name)
            res = evaluate_participant_pipeline(X, y, groups, m_fact, cv_strategy=cv_strat, random_state=seed)
            results.append({
                "dataset": d_name,
                "model": m_name,
                "mean_balanced_acc": round(res["mean_balanced_accuracy"] * 100, 2),
                "std_balanced_acc": round(res["std_balanced_accuracy"] * 100, 2),
                "pooled_balanced_acc": round(res["pooled_balanced_accuracy"] * 100, 2),
                "mean_macro_f1": round(res["mean_macro_f1"] * 100, 2),
                "sensitivity": round(res["pooled_sensitivity"] * 100, 2),
                "specificity": round(res["pooled_specificity"] * 100, 2),
                "precision_rest_or_ctrl": round(res["precision_class_0"] * 100, 2),
                "precision_stress_or_anx": round(res["precision_class_1"] * 100, 2),
                "tn": res["confusion_matrix"]["tn"],
                "fp": res["confusion_matrix"]["fp"],
                "fn": res["confusion_matrix"]["fn"],
                "tp": res["confusion_matrix"]["tp"]
            })

    return results


def run_phase3_feature_investigation(df_target: pd.DataFrame, feature_cols: List[str], seed: int = 42) -> List[Dict[str, Any]]:
    """Compare isolated feature subdomains on EPIStress dataset."""
    LOGGER.info("--- Phase 3: Feature Domain Investigation ---")
    results = []

    y = df_target["target_binary"].values.astype(int)
    groups = df_target["participant_id"].values

    # Categorize features by physiological domain
    time_feats = [c for c in feature_cols if any(k in c for k in ["mean", "std", "var", "rms", "ptp", "skew", "kurt", "zero_crossing", "hjorth"])]
    freq_feats = [c for c in feature_cols if any(k in c for k in ["abs_power", "rel_power", "ratio", "total_power"]) and "asymmetry" not in c]
    nonlinear_feats = [c for c in feature_cols if any(k in c for k in ["entropy", "pfd", "fractal"])]
    asym_feats = [c for c in feature_cols if "asymmetry" in c]

    domain_subsets = {
        "All Combined Features (107 features)": feature_cols,
        "Time-Domain Features Only (44 features)": time_feats,
        "Frequency Band Powers & Ratios Only (48 features)": freq_feats,
        "Non-linear Entropy & Complexity Only (8 features)": nonlinear_feats,
        "Hemispheric Asymmetries Only (3 features: FAA, TAA, FBA)": asym_feats,
        "Asymmetry + Relative Band Powers (23 features)": asym_feats + [c for c in freq_feats if "rel_power" in c],
        "In-Fold SelectKBest (Top 25 features via ANOVA F-value)": "select_25",
        "In-Fold SelectKBest (Top 10 features via ANOVA F-value)": "select_10"
    }

    for sub_name, sub_cols in domain_subsets.items():
        LOGGER.info("Testing feature domain: [%s]...", sub_name)
        k_val = None
        if isinstance(sub_cols, str) and sub_cols.startswith("select_"):
            k_val = int(sub_cols.split("_")[1])
            X_sub = df_target[feature_cols].values
        else:
            X_sub = df_target[sub_cols].values

        res = evaluate_participant_pipeline(
            X_sub, y, groups,
            model_factory=lambda: LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
            cv_strategy="LOSO",
            feature_selector_k=k_val,
            random_state=seed
        )

        n_f = k_val if k_val else len(sub_cols)
        results.append({
            "feature_subset": sub_name,
            "feature_count": n_f,
            "mean_balanced_acc": round(res["mean_balanced_accuracy"] * 100, 2),
            "std_balanced_acc": round(res["std_balanced_accuracy"] * 100, 2),
            "pooled_balanced_acc": round(res["pooled_balanced_accuracy"] * 100, 2),
            "mean_macro_f1": round(res["mean_macro_f1"] * 100, 2),
            "sensitivity": round(res["pooled_sensitivity"] * 100, 2),
            "specificity": round(res["pooled_specificity"] * 100, 2),
            "tn": res["confusion_matrix"]["tn"],
            "fp": res["confusion_matrix"]["fp"],
            "fn": res["confusion_matrix"]["fn"],
            "tp": res["confusion_matrix"]["tp"]
        })

    return results


def run_phase4_imbalance_and_threshold_analysis(
    X_dict: Dict[str, Any],
    seed: int = 42
) -> List[Dict[str, Any]]:
    """Compare class-weighting and training-calibrated thresholding."""
    LOGGER.info("--- Phase 4: Imbalance & Threshold Analysis ---")
    results = []

    strategies = [
        {"name": "Standard (Unweighted, Threshold = 0.50)", "weighted": None, "tune_thresh": False},
        {"name": "Balanced Class Weights (Threshold = 0.50)", "weighted": "balanced", "tune_thresh": False},
        {"name": "In-Fold Calibrated Threshold (Youden's J on Training Data)", "weighted": "balanced", "tune_thresh": True}
    ]

    for d_name, d_data in X_dict.items():
        X = d_data["X"]
        y = d_data["y"]
        groups = d_data["groups"]
        cv_strat = d_data["cv_strategy"]

        for strat in strategies:
            LOGGER.info("Testing [%s] on [%s]...", strat["name"], d_name)
            res = evaluate_participant_pipeline(
                X, y, groups,
                model_factory=lambda w=strat["weighted"]: LogisticRegression(class_weight=w, max_iter=1000, random_state=seed),
                cv_strategy=cv_strat,
                tune_threshold=strat["tune_thresh"],
                random_state=seed
            )
            results.append({
                "dataset": d_name,
                "strategy": strat["name"],
                "mean_balanced_acc": round(res["mean_balanced_accuracy"] * 100, 2),
                "std_balanced_acc": round(res["std_balanced_accuracy"] * 100, 2),
                "pooled_balanced_acc": round(res["pooled_balanced_accuracy"] * 100, 2),
                "sensitivity": round(res["pooled_sensitivity"] * 100, 2),
                "specificity": round(res["pooled_specificity"] * 100, 2),
                "mean_macro_f1": round(res["mean_macro_f1"] * 100, 2),
                "tn": res["confusion_matrix"]["tn"],
                "fp": res["confusion_matrix"]["fp"],
                "fn": res["confusion_matrix"]["fn"],
                "tp": res["confusion_matrix"]["tp"]
            })

    return results


def main():
    set_seed(42)
    LOGGER.info("=" * 70)
    LOGGER.info("COMPREHENSIVE SCIENTIFIC INVESTIGATION: PHASES 2, 3, AND 4")
    LOGGER.info("=" * 70)

    # 1. Load Data
    feat_s = PROJECT_ROOT / "data" / "features" / "epistress_features.parquet"
    df_s = pd.read_parquet(feat_s)
    df_s_target = df_s[df_s["target_binary"].isin([0, 1])].copy()

    meta_s = [
        "participant_id", "session_id", "task_name", "condition_category", "target_binary",
        "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
        "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
        "valence_score", "arousal_score"
    ]
    feats_s = sorted([c for c in df_s_target.columns if c not in meta_s])

    feat_a = PROJECT_ROOT / "data" / "features" / "anxiety_gad7_features.parquet"
    df_a = pd.read_parquet(feat_a)
    meta_a = ["participant_id", "gad7_group", "target_binary", "epoch_id", "start_time_sec", "end_time_sec"]
    feats_a = sorted([c for c in df_a.columns if c not in meta_a])

    X_dict = {
        "EPIStress (Cognitive Stress, 18 LOSO)": {
            "X": df_s_target[feats_s].values,
            "y": df_s_target["target_binary"].values.astype(int),
            "groups": df_s_target["participant_id"].values,
            "cv_strategy": "LOSO"
        },
        "Mendeley GAD-7 (Anxiety, 5 GroupKFold)": {
            "X": df_a[feats_a].values,
            "y": df_a["target_binary"].values.astype(int),
            "groups": df_a["participant_id"].values,
            "cv_strategy": "GroupKFold"
        }
    }

    # 2. Execute Experiments
    p2_results = run_phase2_model_comparison(X_dict, seed=42)
    p3_results = run_phase3_feature_investigation(df_s_target, feats_s, seed=42)
    p4_results = run_phase4_imbalance_and_threshold_analysis(X_dict, seed=42)

    # 3. Export Tables & JSON
    reports_dir = PROJECT_ROOT / "reports"
    tables_dir = reports_dir / "tables"
    reports_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    df_p2 = pd.DataFrame(p2_results)
    df_p3 = pd.DataFrame(p3_results)
    df_p4 = pd.DataFrame(p4_results)

    df_p2.to_csv(tables_dir / "investigation_model_comparison.csv", index=False)
    df_p3.to_csv(tables_dir / "investigation_feature_domains.csv", index=False)
    df_p4.to_csv(tables_dir / "investigation_threshold_analysis.csv", index=False)

    full_export = {
        "phase2_model_comparison": p2_results,
        "phase3_feature_domains": p3_results,
        "phase4_threshold_analysis": p4_results
    }
    with open(reports_dir / "investigation_results.json", "w", encoding="utf-8") as f:
        json.dump(full_export, f, indent=2)

    LOGGER.info("=" * 70)
    LOGGER.info("Investigation Complete! Results saved to:")
    LOGGER.info(" - %s", tables_dir / "investigation_model_comparison.csv")
    LOGGER.info(" - %s", tables_dir / "investigation_feature_domains.csv")
    LOGGER.info(" - %s", tables_dir / "investigation_threshold_analysis.csv")
    LOGGER.info(" - %s", reports_dir / "investigation_results.json")
    LOGGER.info("=" * 70)


if __name__ == "__main__":
    main()
