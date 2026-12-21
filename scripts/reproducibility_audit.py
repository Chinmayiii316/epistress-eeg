#!/usr/bin/env python
"""
Phase 1 Reproducibility Audit Script.
Performs an exhaustive audit of cross-validation grouping, data leakage guards,
label mappings, preprocessing scoping, and metric reproduction for both
EPIStress (stress) and Mendeley (anxiety) pipelines.
"""

from __future__ import annotations
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix, accuracy_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import setup_logger
from src.validation.evaluator import assert_no_participant_leakage

LOGGER = setup_logger("reproducibility_audit")


def audit_epistress_pipeline() -> Dict[str, Any]:
    """Audit the EPIStress cognitive stress classification pipeline."""
    LOGGER.info("Auditing EPIStress Pipeline...")
    feat_path = PROJECT_ROOT / "data" / "features" / "epistress_features.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(f"Missing {feat_path}")

    df = pd.read_parquet(feat_path)
    df_target = df[df["target_binary"].isin([0, 1])].copy()

    meta_cols = [
        "participant_id", "session_id", "task_name", "condition_category", "target_binary",
        "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
        "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
        "valence_score", "arousal_score"
    ]
    feature_cols = [c for c in df_target.columns if c not in meta_cols]
    feature_cols.sort()

    X = df_target[feature_cols].values
    y = df_target["target_binary"].values.astype(int)
    groups = df_target["participant_id"].values

    unique_participants = np.unique(groups)
    n_participants = len(unique_participants)
    n_samples = len(df_target)

    # 1. Grouping verification
    splitter = LeaveOneGroupOut()
    splits = list(splitter.split(X, y, groups=groups))
    n_splits = len(splits)

    # 2. Leakage check across all splits
    leakage_detected = False
    for train_idx, test_idx in splits:
        train_p = set(groups[train_idx])
        test_p = set(groups[test_idx])
        if train_p.intersection(test_p):
            leakage_detected = True

    # 3. Class distribution per participant
    part_breakdown = {}
    for p in unique_participants:
        p_mask = groups == p
        p_y = y[p_mask]
        c0 = int(np.sum(p_y == 0))
        c1 = int(np.sum(p_y == 1))
        part_breakdown[p] = {"rest_0": c0, "stress_1": c1, "total": len(p_y), "ratio": round(c1 / max(1, c0), 2)}

    # 4. Check reproduction of Logistic Regression baseline
    fold_bal_accs = []
    all_y_true = []
    all_y_pred = []
    for train_idx, test_idx in splits:
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Scaler fitted strictly on training fold
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)

        b_acc = balanced_accuracy_score(y_test, y_pred)
        fold_bal_accs.append(b_acc)
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

    cm = confusion_matrix(all_y_true, all_y_pred)
    tn, fp, fn, tp = cm.ravel()
    pooled_sens = float(tp / (tp + fn))
    pooled_spec = float(tn / (tn + fp))
    pooled_bal_acc = float((pooled_sens + pooled_spec) / 2.0)
    mean_bal_acc = float(np.mean(fold_bal_accs))
    std_bal_acc = float(np.std(fold_bal_accs))

    return {
        "dataset": "EPIStress",
        "n_participants": n_participants,
        "n_samples": n_samples,
        "n_features": len(feature_cols),
        "cv_protocol": "LeaveOneGroupOut (18 Folds)",
        "leakage_detected": leakage_detected,
        "participant_breakdown": part_breakdown,
        "reproduced_metrics": {
            "mean_balanced_accuracy": round(mean_bal_acc, 4),
            "std_balanced_accuracy": round(std_bal_acc, 4),
            "pooled_balanced_accuracy": round(pooled_bal_acc, 4),
            "pooled_sensitivity": round(pooled_sens, 4),
            "pooled_specificity": round(pooled_spec, 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
        }
    }


def audit_anxiety_pipeline() -> Dict[str, Any]:
    """Audit the Mendeley GAD-7 anxiety screening pipeline."""
    LOGGER.info("Auditing Mendeley GAD-7 Pipeline...")
    feat_path = PROJECT_ROOT / "data" / "features" / "anxiety_gad7_features.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(f"Missing {feat_path}")

    df = pd.read_parquet(feat_path)
    meta_cols = ["participant_id", "gad7_group", "target_binary", "epoch_id", "start_time_sec", "end_time_sec"]
    feature_cols = [c for c in df.columns if c not in meta_cols]
    feature_cols.sort()

    X = df[feature_cols].values
    y = df["target_binary"].values.astype(int)
    groups = df["participant_id"].values

    unique_participants = np.unique(groups)
    n_participants = len(unique_participants)
    n_samples = len(df)

    splitter = GroupKFold(n_splits=5)
    splits = list(splitter.split(X, y, groups=groups))

    leakage_detected = False
    for train_idx, test_idx in splits:
        train_p = set(groups[train_idx])
        test_p = set(groups[test_idx])
        if train_p.intersection(test_p):
            leakage_detected = True

    # Check reproduction of Random Forest baseline
    fold_bal_accs = []
    all_y_true = []
    all_y_pred = []
    for train_idx, test_idx in splits:
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        clf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)

        b_acc = balanced_accuracy_score(y_test, y_pred)
        fold_bal_accs.append(b_acc)
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

    cm = confusion_matrix(all_y_true, all_y_pred)
    tn, fp, fn, tp = cm.ravel()
    pooled_sens = float(tp / (tp + fn))
    pooled_spec = float(tn / (tn + fp))
    pooled_bal_acc = float((pooled_sens + pooled_spec) / 2.0)
    mean_bal_acc = float(np.mean(fold_bal_accs))
    std_bal_acc = float(np.std(fold_bal_accs))

    return {
        "dataset": "Mendeley GAD-7",
        "n_participants": n_participants,
        "n_samples": n_samples,
        "n_features": len(feature_cols),
        "cv_protocol": "GroupKFold (5 Folds)",
        "leakage_detected": leakage_detected,
        "reproduced_metrics": {
            "mean_balanced_accuracy": round(mean_bal_acc, 4),
            "std_balanced_accuracy": round(std_bal_acc, 4),
            "pooled_balanced_accuracy": round(pooled_bal_acc, 4),
            "pooled_sensitivity": round(pooled_sens, 4),
            "pooled_specificity": round(pooled_spec, 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
        }
    }


def main():
    LOGGER.info("=" * 70)
    LOGGER.info("PHASE 1: SCIENTIFIC REPRODUCIBILITY AUDIT")
    LOGGER.info("=" * 70)

    epistress_audit = audit_epistress_pipeline()
    anxiety_audit = audit_anxiety_pipeline()

    # Compare with existing reports
    with open(PROJECT_ROOT / "reports" / "baseline_results.json", "r", encoding="utf-8") as f:
        reported_base = json.load(f)
    with open(PROJECT_ROOT / "reports" / "anxiety_results.json", "r", encoding="utf-8") as f:
        reported_anx = json.load(f)

    # Print summary
    LOGGER.info("\n--- EPIStress Audit Results ---")
    LOGGER.info("Leakage detected: %s", epistress_audit["leakage_detected"])
    LOGGER.info("Reproduced Logistic Regression Mean Bal Acc: %s (Reported: 0.5732)",
                epistress_audit["reproduced_metrics"]["mean_balanced_accuracy"])
    LOGGER.info("Reproduced Pooled Bal Acc: %s (Reported: 0.5825)",
                epistress_audit["reproduced_metrics"]["pooled_balanced_accuracy"])

    LOGGER.info("\n--- Mendeley Anxiety Audit Results ---")
    LOGGER.info("Leakage detected: %s", anxiety_audit["leakage_detected"])
    LOGGER.info("Reproduced Random Forest Mean Bal Acc: %s (Reported: 0.5252)",
                anxiety_audit["reproduced_metrics"]["mean_balanced_accuracy"])
    LOGGER.info("Reproduced Pooled Bal Acc: %s (Reported: 0.5231)",
                anxiety_audit["reproduced_metrics"]["pooled_balanced_accuracy"])

    # Export audit results
    audit_report_data = {
        "epistress_pipeline": epistress_audit,
        "anxiety_pipeline": anxiety_audit,
        "reported_baselines": {
            "epistress": reported_base["models_summary"],
            "anxiety": reported_anx["models_summary"]
        }
    }

    out_json = PROJECT_ROOT / "reports" / "reproducibility_audit_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(audit_report_data, f, indent=2)
    LOGGER.info("Saved audit JSON to: %s", out_json)


if __name__ == "__main__":
    main()
