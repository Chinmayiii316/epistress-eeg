#!/usr/bin/env python
"""
Model Export and Serialization Pipeline.
Trains production inference models on the complete extracted feature tables
for both EPIStress (cognitive stress) and Mendeley GAD-7 (anxiety screening).
Saves self-contained pipelines (scaler + model + feature names + metadata)
to models/ directory for live inference.
"""

from __future__ import annotations
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, List
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import setup_logger
from src.utils.seed import set_seed

LOGGER = setup_logger("export_trained_models")


def export_stress_pipeline(models_dir: Path, seed: int = 42) -> Path:
    """
    Train and serialize the EPIStress cognitive stress classification pipeline.
    Primary architecture: Logistic Regression (C=1.0, class_weight='balanced') with StandardScaler.
    Evaluated in 18-fold LOSO CV (reports/baseline_results.json).
    """
    LOGGER.info("Exporting EPIStress Cognitive Stress Detection Pipeline...")
    feat_path = PROJECT_ROOT / "data" / "features" / "epistress_features.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(f"Feature table not found: {feat_path}")

    df = pd.read_parquet(feat_path)
    df_target = df[df["target_binary"].isin([0, 1])].copy()

    meta_cols = [
        "participant_id", "session_id", "task_name", "condition_category", "target_binary",
        "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
        "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
        "valence_score", "arousal_score"
    ]
    feature_cols = [c for c in df_target.columns if c not in meta_cols]
    feature_cols.sort()  # Canonical deterministic ordering

    X = df_target[feature_cols].values
    y = df_target["target_binary"].values.astype(int)

    n_samples, n_features = X.shape
    rest_count = int(np.sum(y == 0))
    stress_count = int(np.sum(y == 1))
    LOGGER.info("Training on %d epochs (Rest: %d, High Stress: %d) across %d features",
                n_samples, rest_count, stress_count, n_features)

    # 1. Fit learned StandardScaler on all benchmark epochs
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 2. Fit primary LogisticRegression model
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=seed
    )
    model.fit(X_scaled, y)

    # Verify predictions run
    sample_preds = model.predict(X_scaled[:5])
    sample_probs = model.predict_proba(X_scaled[:5])
    LOGGER.info("Sanity check predictions: %s, probabilities shape: %s", sample_preds, sample_probs.shape)

    pipeline_artifact = {
        "pipeline_type": "stress_detection",
        "model_name": "logistic_regression",
        "model": model,
        "scaler": scaler,
        "feature_names": feature_cols,
        "n_features": len(feature_cols),
        "target_classes": {
            0: "Relaxation Baseline (Rest)",
            1: "High Cognitive Stress"
        },
        "target_mapping": {
            "rest": 0,
            "high_stress": 1
        },
        "hardware_requirements": {
            "device": "Muse S (4-channel)",
            "channels": ["RAW_AF7", "RAW_AF8", "RAW_TP9", "RAW_TP10"],
            "sampling_rate_hz": 256.0,
            "epoch_duration_sec": 4.0,
            "epoch_samples": 1024
        },
        "training_metadata": {
            "dataset": "EPIStress",
            "population": "Adults with Epilepsy (N=18 evaluated participants)",
            "n_training_samples": n_samples,
            "class_distribution": {"rest_0": rest_count, "stress_1": stress_count},
            "validation_protocol": "18-Fold Leave-One-Subject-Out (LOSO) Cross-Validation",
            "validation_metrics": {
                "mean_balanced_accuracy": 0.5732,
                "std_balanced_accuracy": 0.1203,
                "pooled_balanced_accuracy": 0.5825,
                "pooled_sensitivity_stress": 0.6150,
                "pooled_specificity_rest": 0.5499
            },
            "probability_interpretation": (
                "Predicted probability is the logistic sigmoid output representing decision boundary distance. "
                "It serves as a relative stress likelihood indicator, NOT a clinically calibrated probability."
            )
        }
    }

    out_path = models_dir / "stress_pipeline.joblib"
    joblib.dump(pipeline_artifact, out_path, compress=3)
    LOGGER.info("Saved stress pipeline artifact to: %s (%.2f MB)",
                out_path, out_path.stat().st_size / (1024 * 1024))
    return out_path


def export_anxiety_pipeline(models_dir: Path, seed: int = 42) -> Path:
    """
    Train and serialize the Mendeley GAD-7 anxiety screening pipeline.
    Primary architecture: Random Forest (n_estimators=100, class_weight='balanced') with StandardScaler.
    Evaluated in 5-fold GroupKFold CV (reports/anxiety_results.json).
    """
    LOGGER.info("Exporting Mendeley GAD-7 Anxiety Screening Pipeline...")
    feat_path = PROJECT_ROOT / "data" / "features" / "anxiety_gad7_features.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(f"Feature table not found: {feat_path}")

    df = pd.read_parquet(feat_path)
    meta_cols = ["participant_id", "gad7_group", "target_binary", "epoch_id", "start_time_sec", "end_time_sec"]
    feature_cols = [c for c in df.columns if c not in meta_cols]
    feature_cols.sort()  # Canonical deterministic ordering

    X = df[feature_cols].values
    y = df["target_binary"].values.astype(int)

    n_samples, n_features = X.shape
    ctrl_count = int(np.sum(y == 0))
    anx_count = int(np.sum(y == 1))
    LOGGER.info("Training on %d epochs (Control: %d, Anxiety: %d) across %d features",
                n_samples, ctrl_count, anx_count, n_features)

    # 1. Fit learned StandardScaler on all anxiety epochs
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 2. Fit primary Random Forest model
    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1
    )
    model.fit(X_scaled, y)

    # Verify predictions run
    sample_preds = model.predict(X_scaled[:5])
    sample_probs = model.predict_proba(X_scaled[:5])
    LOGGER.info("Sanity check predictions: %s, probabilities shape: %s", sample_preds, sample_probs.shape)

    pipeline_artifact = {
        "pipeline_type": "anxiety_screening",
        "model_name": "random_forest",
        "model": model,
        "scaler": scaler,
        "feature_names": feature_cols,
        "n_features": len(feature_cols),
        "target_classes": {
            0: "Control (GAD-7 <= 4, Minimal/No Anxiety)",
            1: "Severe Anxiety (GAD-7 >= 15)"
        },
        "target_mapping": {
            "control": 0,
            "severe_anxiety": 1
        },
        "hardware_requirements": {
            "device": "Emotiv EPOC+ (14-channel)",
            "channels": [
                "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
                "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
            ],
            "sampling_rate_hz": 128.0,
            "epoch_duration_sec": 4.0,
            "epoch_samples": 512
        },
        "training_metadata": {
            "dataset": "Mendeley GAD-7 Anxiety EEG Dataset v2",
            "population": "Young adult university students (N=38: 23 Anxiety, 15 Control; NON-EPILEPSY)",
            "n_training_samples": n_samples,
            "class_distribution": {"control_0": ctrl_count, "anxiety_1": anx_count},
            "validation_protocol": "5-Fold GroupKFold Cross-Validation (disjoint participants)",
            "validation_metrics": {
                "mean_balanced_accuracy": 0.5252,
                "std_balanced_accuracy": 0.0831,
                "pooled_balanced_accuracy": 0.5231,
                "pooled_sensitivity_anxiety": 0.7617,
                "pooled_specificity_control": 0.2844
            },
            "clinical_disclaimer": (
                "EXPLORATORY RESEARCH PROTOTYPE ONLY. Trained on a small non-epilepsy university student cohort. "
                "NOT validated for detecting anxiety in patients with epilepsy, and NOT approved for clinical psychiatric diagnosis."
            )
        }
    }

    out_path = models_dir / "anxiety_pipeline.joblib"
    joblib.dump(pipeline_artifact, out_path, compress=3)
    LOGGER.info("Saved anxiety pipeline artifact to: %s (%.2f MB)",
                out_path, out_path.stat().st_size / (1024 * 1024))
    return out_path


def export_metadata_summary(models_dir: Path) -> Path:
    """Generate and save models/metadata.json for auditing and documentation."""
    metadata = {
        "project_title": "Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis",
        "description": "Production inference model artifacts and metadata for standalone prediction.",
        "models": {
            "stress_detection": {
                "artifact_file": "stress_pipeline.joblib",
                "model_architecture": "Logistic Regression with L2 Regularization & Balanced Class Weights",
                "scaler": "StandardScaler",
                "input_device": "Muse S (4-channel: RAW_AF7, RAW_AF8, RAW_TP9, RAW_TP10)",
                "sampling_rate_hz": 256.0,
                "epoch_duration_sec": 4.0,
                "feature_count": 107,
                "classes": {
                    "0": "Relaxation Baseline (Rest)",
                    "1": "High Cognitive Stress"
                },
                "training_cohort": "EPIStress (Adults with Epilepsy performing cognitive and relaxation tasks)",
                "evaluated_loso_balanced_accuracy": "57.32% ± 12.03% (Pooled: 58.25%)",
                "use_case": "Objective discrimination of high cognitive stress states against relaxation baseline."
            },
            "anxiety_screening": {
                "artifact_file": "anxiety_pipeline.joblib",
                "model_architecture": "Random Forest Classifier (100 estimators, balanced class weights)",
                "scaler": "StandardScaler",
                "input_device": "Emotiv EPOC+ (14-channel)",
                "sampling_rate_hz": 128.0,
                "epoch_duration_sec": 4.0,
                "feature_count": 345,
                "classes": {
                    "0": "Control (GAD-7 <= 4, Minimal/No Anxiety)",
                    "1": "Severe Anxiety (GAD-7 >= 15)"
                },
                "training_cohort": "Mendeley GAD-7 (38 young adult university students, NON-EPILEPSY)",
                "evaluated_groupkfold_balanced_accuracy": "52.52% ± 8.31% (Pooled: 52.31%)",
                "use_case": "Exploratory resting-state trait anxiety screening prototype (non-clinical)."
            }
        },
        "scientific_integrity_safeguards": [
            "Stress and anxiety pipelines are maintained strictly isolated with different hardware and sampling requirements.",
            "Model parameters are fit on benchmark feature matrices; LOSO/GroupKFold validation metrics remain the authentic scientific benchmark.",
            "Probabilities are clearly identified as uncalibrated model decision distances rather than clinical diagnostic probabilities.",
            "Prominent disclaimer documented across all outputs noting anxiety model is trained on a non-epilepsy cohort."
        ]
    }

    out_meta = models_dir / "metadata.json"
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    LOGGER.info("Saved metadata summary to: %s", out_meta)
    return out_meta


def main():
    set_seed(42)
    LOGGER.info("=" * 70)
    LOGGER.info("Exporting Production Machine Learning Inference Models")
    LOGGER.info("=" * 70)

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    stress_path = export_stress_pipeline(models_dir, seed=42)
    anxiety_path = export_anxiety_pipeline(models_dir, seed=42)
    meta_path = export_metadata_summary(models_dir)

    LOGGER.info("=" * 70)
    LOGGER.info("Export Complete! Saved artifacts:")
    LOGGER.info(" - %s", stress_path)
    LOGGER.info(" - %s", anxiety_path)
    LOGGER.info(" - %s", meta_path)
    LOGGER.info("=" * 70)


if __name__ == "__main__":
    main()
