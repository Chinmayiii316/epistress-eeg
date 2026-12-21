#!/usr/bin/env python
"""
Participant-Independent Permutation Feature Importance & Model Coefficients.
Computes genuine out-of-fold feature importance across all 18 LOSO folds
using scikit-learn's built-in permutation_importance with zero test leakage.
"""

from __future__ import annotations
import sys
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import setup_logger
from src.utils.seed import set_seed
from src.models.baselines import create_model


def main():
    set_seed(42)
    logger = setup_logger("compute_feature_importance")
    logger.info("=" * 70)
    logger.info("Computing Participant-Independent Permutation Feature Importance")
    logger.info("=" * 70)

    feat_path = PROJECT_ROOT / "data" / "features" / "epistress_features.parquet"
    if not feat_path.exists():
        logger.error("Features file not found at: %s", feat_path)
        return 1

    df = pd.read_parquet(feat_path)
    df_target = df[df["target_binary"].isin([0, 1])].copy()

    meta_cols = [
        "participant_id", "session_id", "task_name", "condition_category", "target_binary",
        "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
        "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
        "valence_score", "arousal_score"
    ]
    feature_cols = [c for c in df_target.columns if c not in meta_cols]

    X = df_target[feature_cols].values
    y = df_target["target_binary"].values.astype(int)
    groups = df_target["participant_id"].values

    logger.info("Features: %d | Samples: %d | Participants: %d", len(feature_cols), len(y), len(np.unique(groups)))

    logo = LeaveOneGroupOut()
    splits = list(logo.split(X, y, groups=groups))

    fold_importances = []
    fold_coefficients = []

    logger.info("Running 18-Fold LOSO Permutation Importance (Logistic Regression)...")
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        p_id = groups[test_idx][0]
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        clf = create_model("logistic_regression", random_state=42)
        clf.fit(X_train_scaled, y_train)

        # Record standardized linear coefficients (beta weights)
        fold_coefficients.append(clf.coef_[0])

        # Compute permutation importance on unseen test participant
        perm_res = permutation_importance(
            clf, X_test_scaled, y_test,
            scoring="balanced_accuracy",
            n_repeats=5,
            random_state=42 + fold_idx,
            n_jobs=-1
        )
        fold_importances.append(perm_res.importances_mean)
        logger.info("Completed Fold %02d / 18 (Held-out Participant: %s)", fold_idx + 1, p_id)

    # Aggregate across folds
    arr_imp = np.array(fold_importances)       # Shape: (18, 107)
    arr_coef = np.array(fold_coefficients)     # Shape: (18, 107)

    mean_imp = arr_imp.mean(axis=0)
    std_imp = arr_imp.std(axis=0)
    mean_coef = arr_coef.mean(axis=0)
    std_coef = arr_coef.std(axis=0)

    df_results = pd.DataFrame({
        "feature": feature_cols,
        "mean_permutation_importance": mean_imp,
        "std_permutation_importance": std_imp,
        "mean_standardized_coef": mean_coef,
        "std_standardized_coef": std_coef
    }).sort_values(by="mean_permutation_importance", ascending=False).reset_index(drop=True)

    # Export to reports
    reports_dir = PROJECT_ROOT / "reports"
    tables_dir = reports_dir / "tables"
    reports_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    csv_path = tables_dir / "permutation_feature_importance.csv"
    df_results.to_csv(csv_path, index=False)
    logger.info("Saved permutation importance table to: %s", csv_path)

    json_path = reports_dir / "feature_importance.json"
    top_20 = df_results.head(20).to_dict(orient="records")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": "logistic_regression",
            "cv_strategy": "LOSO",
            "scoring": "balanced_accuracy",
            "n_repeats": 5,
            "top_features": top_20
        }, f, indent=2)
    logger.info("Saved top features JSON to: %s", json_path)

    print("\n" + "=" * 80)
    print(" TOP 15 FEATURES RANKED BY OUT-OF-FOLD PERMUTATION IMPORTANCE (LOSO)")
    print("=" * 80)
    for idx, row in df_results.head(15).iterrows():
        direction = "Stress (+)" if row["mean_standardized_coef"] > 0 else "Rest (-)"
        print(f" {idx+1:2d}. {row['feature']:<40s} | Imp: {row['mean_permutation_importance']*100:+.2f}% ± {row['std_permutation_importance']*100:.2f}% | Coef: {row['mean_standardized_coef']:+.3f} ({direction})")
    print("=" * 80 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
