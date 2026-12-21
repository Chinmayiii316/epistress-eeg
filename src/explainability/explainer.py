"""
Feature importance and attribution explainers for classical machine learning models.
"""

from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

logger = logging.getLogger(__name__)


def compute_model_permutation_importance(
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: List[str],
    n_repeats: int = 10,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Compute permutation feature importance on held-out validation data.
    """
    result = permutation_importance(
        model, X_val, y_val,
        scoring="balanced_accuracy",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1
    )

    df_importance = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std
    }).sort_values(by="importance_mean", ascending=False).reset_index(drop=True)

    return df_importance
