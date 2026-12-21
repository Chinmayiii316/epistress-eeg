#!/usr/bin/env python
"""
Train and Export Separate Calibrated Stress Detection Pipeline Artifact.
Project: Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis.

Strictly preserves existing models/stress_pipeline.joblib and models/anxiety_pipeline.joblib.
Saves calibrated pipeline to models/calibrated_stress_pipeline.joblib.
"""

from __future__ import annotations
import sys
import json
import logging
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import setup_logger
from src.utils.seed import set_seed
from scripts.experiment_baseline_calibration import (
    compute_participant_baseline_medians,
    apply_decibel_calibration
)

LOGGER = setup_logger("export_calibrated_model")


def export_calibrated_stress_model(seed: int = 42) -> Path:
    set_seed(seed)
    feat_path = PROJECT_ROOT / "data" / "features" / "epistress_features.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(f"Feature table not found: {feat_path}")

    LOGGER.info("Loading EPIStress features from %s", feat_path)
    df = pd.read_parquet(feat_path)
    df_target = df[df["target_binary"].isin([0, 1])].copy()

    meta_cols = [
        "participant_id", "session_id", "task_name", "condition_category", "target_binary",
        "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
        "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
        "valence_score", "arousal_score"
    ]
    feature_cols = sorted([c for c in df_target.columns if c not in meta_cols])
    power_cols = sorted([c for c in feature_cols if "abs_power" in c or "total_power" in c])

    LOGGER.info("Calibrating %d power features across %d total features for %d epochs...",
                len(power_cols), len(feature_cols), len(df_target))

    # 1. Compute participant baseline medians
    baseline_medians = compute_participant_baseline_medians(
        df_target, power_cols, baseline_task="relaxation_video"
    )

    # 2. Apply decibel calibration
    epsilon = 1e-6
    df_calib = apply_decibel_calibration(df_target, power_cols, baseline_medians, epsilon=epsilon)

    X_calib = df_calib[feature_cols].values
    y = df_calib["target_binary"].values.astype(int)

    # 3. Fit StandardScaler on calibrated features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_calib)

    # 4. Fit Random Forest model (matching evaluated experiment)
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1
    )
    model.fit(X_scaled, y)
    LOGGER.info("Fitted RandomForestClassifier(n_estimators=100, max_depth=8, class_weight='balanced')")

    # Verify sanity predictions
    sample_preds = model.predict(X_scaled[:5])
    sample_probs = model.predict_proba(X_scaled[:5])
    LOGGER.info("Sanity check predictions: %s, probs: %s", sample_preds, sample_probs.shape)

    # 5. Build Artifact
    artifact = {
        "pipeline_type": "calibrated_stress_detection",
        "model_name": "calibrated_random_forest",
        "model": model,
        "scaler": scaler,
        "feature_names": feature_cols,
        "power_features": power_cols,
        "n_features": len(feature_cols),
        "epsilon": epsilon,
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
            "requires_baseline": True,
            "recommended_baseline_duration_sec": "60.0 - 300.0s (minimum 4.0s)"
        },
        "provenance": {
            "training_dataset": "EPIStress Laboratory Cohort (18 epilepsy participants, 11,154 epochs)",
            "evaluated_strict_split_loso_bal_acc": "66.89% ± 11.36% (Control: 57.41% ± 9.58%, Net Gain: +9.49%)",
            "statistical_significance": "p = 0.0050 (paired t-test), p = 0.0077 (Wilcoxon signed-rank)",
            "benchmark_evaluation_protocol": "18-fold Leave-One-Subject-Out Cross-Validation"
        }
    }

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / "calibrated_stress_pipeline.joblib"
    joblib.dump(artifact, out_path, compress=3)
    LOGGER.info("Serialized calibrated pipeline to %s (size: %.1f KB)", out_path, out_path.stat().st_size / 1024)

    # 6. Update metadata.json cleanly
    meta_path = models_dir / "metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["models"]["calibrated_stress_detection"] = {
            "artifact_file": "calibrated_stress_pipeline.joblib",
            "model_architecture": "Calibrated Random Forest (100 estimators, max_depth=8, balanced class weights)",
            "scaler": "StandardScaler",
            "input_device": "Muse S (4-channel: RAW_AF7, RAW_AF8, RAW_TP9, RAW_TP10)",
            "sampling_rate_hz": 256.0,
            "epoch_duration_sec": 4.0,
            "feature_count": 107,
            "requires_baseline": True,
            "calibration_formula": "Delta_Power = 10 * log10((Task + eps) / (Baseline_Median + eps))",
            "classes": {
                "0": "Relaxation Baseline (Rest)",
                "1": "High Cognitive Stress"
            },
            "training_cohort": "EPIStress (18 adults with epilepsy, paired relaxation & stress tasks)",
            "evaluated_loso_balanced_accuracy": "66.89% ± 11.36% (Strict Split Pre-Task Baseline)",
            "use_case": "Personalized stress detection using participant-specific resting baseline calibration."
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        LOGGER.info("Updated %s with calibrated_stress_detection entry.", meta_path)

    return out_path


if __name__ == "__main__":
    export_calibrated_stress_model()
