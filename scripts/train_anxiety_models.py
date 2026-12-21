#!/usr/bin/env python
"""
Participant-Independent Anxiety Screening Machine Learning Pipeline.
Evaluates baseline Dummy classifiers, Logistic Regression, Support Vector Machine (SVM),
and Random Forest on Mendeley GAD-7 dataset using participant-grouped cross-validation
(5-Fold GroupKFold or 38-Fold LOSO) with zero test-participant leakage.
"""

from __future__ import annotations
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import setup_logger
from src.utils.seed import set_seed
from src.validation.evaluator import assert_no_participant_leakage


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate anxiety models on GAD-7 features.")
    parser.add_argument(
        "--features-path",
        type=str,
        default="data/features/anxiety_gad7_features.parquet",
        help="Path to anxiety feature parquet table"
    )
    parser.add_argument(
        "--cv-strategy",
        type=str,
        default="GroupKFold",
        choices=["GroupKFold", "LOSO"],
        help="Cross-validation strategy (GroupKFold=5 folds, LOSO=38 folds)"
    )
    parser.add_argument(
        "--models",
        type=str,
        default="dummy_stratified,dummy_most_frequent,logistic_regression,svm,random_forest",
        help="Comma-separated model names"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    return parser.parse_args()


def create_anxiety_model(model_name: str, random_state: int = 42) -> Any:
    name = model_name.lower().strip()
    if name in ["dummy_stratified", "dummy"]:
        return DummyClassifier(strategy="stratified", random_state=random_state)
    elif name == "dummy_most_frequent":
        return DummyClassifier(strategy="most_frequent")
    elif name in ["logistic_regression", "lr"]:
        return LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state)
    elif name in ["svm", "rbf_svm", "svc"]:
        return SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=random_state)
    elif name in ["linear_svm", "svm_linear"]:
        return SVC(kernel="linear", class_weight="balanced", probability=True, random_state=random_state)
    elif name in ["random_forest", "rf"]:
        return RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=random_state, n_jobs=-1)
    else:
        raise ValueError(f"Unknown model name: '{model_name}'")


def main():
    args = parse_args()
    set_seed(args.seed)
    logger = setup_logger("train_anxiety_models")
    logger.info("=" * 70)
    logger.info("Mendeley GAD-7 Anxiety Model Evaluation Pipeline")
    logger.info("=" * 70)

    feat_path = PROJECT_ROOT / args.features_path
    if not feat_path.exists():
        logger.error("Features file not found at: %s", feat_path)
        return 1

    df = pd.read_parquet(feat_path)
    meta_cols = ["participant_id", "gad7_group", "target_binary", "epoch_id", "start_time_sec", "end_time_sec"]
    feature_cols = [c for c in df.columns if c not in meta_cols]

    X = df[feature_cols].values
    y = df["target_binary"].values.astype(int)
    groups = df["participant_id"].values

    unique_participants = np.unique(groups)
    counts = pd.Series(y).value_counts().to_dict()
    logger.info("Loaded %d epochs across %d participants", len(df), len(unique_participants))
    logger.info("Class distribution: Control (0) = %d epochs | Anxiety (1) = %d epochs", counts.get(0, 0), counts.get(1, 0))
    logger.info("Feature count: %d", len(feature_cols))

    if args.cv_strategy == "LOSO":
        splitter = LeaveOneGroupOut()
        splits = list(splitter.split(X, y, groups=groups))
        n_folds = len(splits)
    else:
        splitter = GroupKFold(n_splits=5)
        splits = list(splitter.split(X, y, groups=groups))
        n_folds = 5

    logger.info("Executing participant-grouped evaluation with %d folds...", n_folds)

    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    results_summary = []
    per_fold_records = []

    for m_name in model_names:
        logger.info("Evaluating [%s] via %s...", m_name, args.cv_strategy)
        fold_bal_accs = []
        fold_macro_f1s = []
        all_y_true = []
        all_y_pred = []

        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            train_groups = groups[train_idx]
            test_groups = groups[test_idx]

            # 1. Leakage Guard
            assert_no_participant_leakage(train_groups, test_groups)

            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # 2. Scaler fitted ONLY on training data
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # 3. Fit model
            clf = create_anxiety_model(m_name, random_state=args.seed)
            clf.fit(X_train_scaled, y_train)

            # 4. Predict unseen test subject(s)
            y_pred = clf.predict(X_test_scaled)

            bal_acc = balanced_accuracy_score(y_test, y_pred)
            mf1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
            acc = accuracy_score(y_test, y_pred)
            f_cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
            f_tn, f_fp, f_fn, f_tp = f_cm.ravel()
            f_sens = float(f_tp / (f_tp + f_fn)) if (f_tp + f_fn) > 0 else 0.0
            f_spec = float(f_tn / (f_tn + f_fp)) if (f_tn + f_fp) > 0 else 0.0

            fold_bal_accs.append(bal_acc)
            fold_macro_f1s.append(mf1)
            all_y_true.extend(y_test.tolist())
            all_y_pred.extend(y_pred.tolist())

            test_subj_id = ", ".join(np.unique(test_groups))
            per_fold_records.append({
                "model": m_name,
                "fold_index": fold_idx + 1,
                "test_participants": test_subj_id,
                "n_test_participants": len(np.unique(test_groups)),
                "sample_count": len(y_test),
                "balanced_accuracy": round(float(bal_acc), 4),
                "macro_f1": round(float(mf1), 4),
                "accuracy": round(float(acc), 4),
                "sensitivity_anxiety": round(f_sens, 4),
                "specificity_control": round(f_spec, 4),
                "true_negatives": int(f_tn),
                "false_positives": int(f_fp),
                "false_negatives": int(f_fn),
                "true_positives": int(f_tp)
            })

        overall_cm = confusion_matrix(all_y_true, all_y_pred, labels=[0, 1])
        tn, fp, fn, tp = overall_cm.ravel()
        pooled_sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        pooled_spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        pooled_bal_acc = float((pooled_sens + pooled_spec) / 2.0)

        model_summary = {
            "model": m_name,
            "cv_strategy": args.cv_strategy,
            "n_folds": n_folds,
            "mean_balanced_accuracy": round(float(np.mean(fold_bal_accs)), 4),
            "std_balanced_accuracy": round(float(np.std(fold_bal_accs)), 4),
            "mean_macro_f1": round(float(np.mean(fold_macro_f1s)), 4),
            "std_macro_f1": round(float(np.std(fold_macro_f1s)), 4),
            "pooled_balanced_accuracy": round(pooled_bal_acc, 4),
            "pooled_sensitivity_anxiety": round(pooled_sens, 4),
            "pooled_specificity_control": round(pooled_spec, 4),
            "confusion_matrix": {
                "true_negative_control": int(tn),
                "false_positive_anxiety": int(fp),
                "false_negative_control": int(fn),
                "true_positive_anxiety": int(tp)
            }
        }
        results_summary.append(model_summary)

    # Export results
    reports_dir = PROJECT_ROOT / "reports"
    tables_dir = reports_dir / "tables"
    reports_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    json_path = reports_dir / "anxiety_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "models_summary": results_summary,
            "per_fold_records": per_fold_records
        }, f, indent=2)
    logger.info("Saved anxiety benchmark results to: %s", json_path)

    csv_path = tables_dir / "anxiety_per_participant_metrics.csv"
    pd.DataFrame(per_fold_records).to_csv(csv_path, index=False)
    logger.info("Saved per-fold metrics to: %s", csv_path)

    # Print summary table
    df_disp = pd.DataFrame([{
        "Model": r["model"],
        "CV Protocol": f"{r['cv_strategy']} ({r['n_folds']} folds)",
        "Mean Bal Acc": f"{r['mean_balanced_accuracy']*100:.2f}% ± {r['std_balanced_accuracy']*100:.2f}%",
        "Pooled Bal Acc": f"{r['pooled_balanced_accuracy']*100:.2f}%",
        "Mean Macro-F1": f"{r['mean_macro_f1']*100:.2f}% ± {r['std_macro_f1']*100:.2f}%",
        "Sensitivity (Anxiety)": f"{r['pooled_sensitivity_anxiety']*100:.2f}%",
        "Specificity (Control)": f"{r['pooled_specificity_control']*100:.2f}%"
    } for r in results_summary])

    print("\n" + "=" * 80)
    print(" PARTICIPANT-INDEPENDENT ANXIETY SCREENING BENCHMARK RESULTS (GAD-7)")
    print("=" * 80)
    print(df_disp.to_string(index=False))
    print("=" * 80 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
