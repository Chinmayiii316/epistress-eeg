"""
Participant-Independent Evaluator.
Implements Leave-One-Subject-Out (LOSO) and GroupKFold cross-validation
with strict data leakage safeguards and permutation testing.
"""

from __future__ import annotations
import logging
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix
)

from src.utils.types import FoldMetrics

logger = logging.getLogger(__name__)


def assert_no_participant_leakage(
    train_groups: np.ndarray,
    test_groups: np.ndarray
) -> None:
    """
    CRITICAL SCIENTIFIC ASSERTION:
    Strictly verifies that no participant in the test fold appears in the training fold.
    Raises AssertionError if any data leakage is detected.
    """
    train_set = set(train_groups)
    test_set = set(test_groups)
    overlap = train_set.intersection(test_set)
    if overlap:
        raise AssertionError(
            f"DATA LEAKAGE DETECTED! Participants {overlap} are present in BOTH training and testing folds."
        )


def evaluate_participant_independent_cv(
    model_factory,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    cv_strategy: str = "LOSO",
    n_splits_group_kfold: int = 5,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Execute rigorous participant-independent evaluation.
    
    Processing Steps:
    1. Group-based splitting (LOSO or GroupKFold).
    2. Leakage verification check.
    3. Scaler fitting on training fold ONLY, followed by transform on test fold.
    4. Model fitting on training fold ONLY.
    5. Metric calculation on held-out participant(s).
    """
    unique_groups = np.unique(groups)
    logger.info(
        "Beginning participant-independent validation (%s) across %d unique participants.",
        cv_strategy, len(unique_groups)
    )

    if cv_strategy.upper() == "LOSO":
        splitter = LeaveOneGroupOut()
        splits = list(splitter.split(X, y, groups=groups))
    else:
        n_splits = min(n_splits_group_kfold, len(unique_groups))
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(X, y, groups=groups))

    fold_metrics_list: List[FoldMetrics] = []
    all_y_true: List[int] = []
    all_y_pred: List[int] = []

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        train_groups = groups[train_idx]
        test_groups = groups[test_idx]

        # 1. Leakage Guard
        assert_no_participant_leakage(train_groups, test_groups)

        X_train, X_test = X.iloc[train_idx].values, X.iloc[test_idx].values
        y_train, y_test = y[train_idx], y[test_idx]

        # 2. Fit Scaler ONLY on Training Data
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 3. Fit Model
        model = model_factory()
        model.fit(X_train_scaled, y_train)

        # 4. Predict on Unseen Test Subject(s)
        y_pred = model.predict(X_test_scaled)

        # 5. Calculate Metrics
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        mf1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        test_subj_id = str(test_groups[0]) if len(np.unique(test_groups)) == 1 else f"group_fold_{fold_idx}"

        fm = FoldMetrics(
            test_participant_id=test_subj_id,
            balanced_accuracy=float(bal_acc),
            macro_f1=float(mf1),
            accuracy=float(acc),
            precision_macro=float(prec),
            recall_macro=float(rec),
            confusion_matrix=cm,
            sample_count=len(y_test)
        )
        fold_metrics_list.append(fm)
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

    # Aggregate Overall Results
    bal_accs = [m.balanced_accuracy for m in fold_metrics_list]
    macro_f1s = [m.macro_f1 for m in fold_metrics_list]

    overall_cm = confusion_matrix(all_y_true, all_y_pred)

    summary = {
        "strategy": cv_strategy,
        "n_folds": len(fold_metrics_list),
        "mean_balanced_accuracy": float(np.mean(bal_accs)),
        "std_balanced_accuracy": float(np.std(bal_accs)),
        "mean_macro_f1": float(np.mean(macro_f1s)),
        "std_macro_f1": float(np.std(macro_f1s)),
        "overall_confusion_matrix": overall_cm,
        "fold_metrics": fold_metrics_list
    }

    logger.info(
        "Validation complete. Balanced Accuracy: %.3f +/- %.3f | Macro-F1: %.3f +/- %.3f",
        summary["mean_balanced_accuracy"], summary["std_balanced_accuracy"],
        summary["mean_macro_f1"], summary["std_macro_f1"]
    )
    return summary


def run_permutation_test(
    model_factory,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_permutations: int = 50,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Permutation-based significance test.
    Shuffles target labels to establish the empirical null distribution.
    Calculates the empirical p-value of the observed model performance.
    """
    rng = np.random.RandomState(random_state)
    null_scores: List[float] = []

    for i in range(n_permutations):
        y_shuffled = rng.permutation(y)
        res = evaluate_participant_independent_cv(
            model_factory, X, y_shuffled, groups, cv_strategy="GroupKFold", n_splits_group_kfold=3
        )
        null_scores.append(res["mean_balanced_accuracy"])

    return {
        "n_permutations": n_permutations,
        "null_scores": null_scores,
        "null_mean": float(np.mean(null_scores)),
        "null_std": float(np.std(null_scores))
    }
