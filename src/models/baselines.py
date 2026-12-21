"""
Baseline and classical machine learning model definitions for EEG stress classification.
"""

from __future__ import annotations
from typing import Any, Dict
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


def create_model(model_name: str, random_state: int = 42, **kwargs) -> Any:
    """
    Factory function for reproducible model instantiation.
    """
    name = model_name.lower().strip()

    if name in ["dummy_stratified", "dummy"]:
        return DummyClassifier(strategy="stratified", random_state=random_state)
    elif name == "dummy_most_frequent":
        return DummyClassifier(strategy="most_frequent")
    elif name in ["logistic_regression", "lr"]:
        return LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
            **kwargs
        )
    elif name in ["linear_svm", "svm_linear"]:
        return SVC(
            kernel="linear",
            class_weight="balanced",
            probability=True,
            random_state=random_state,
            **kwargs
        )
    elif name in ["rbf_svm", "svm_rbf", "svm"]:
        return SVC(
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=random_state,
            **kwargs
        )
    elif name in ["random_forest", "rf"]:
        return RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown model name: '{model_name}'. Supported: dummy, logistic_regression, linear_svm, rbf_svm, random_forest.")
