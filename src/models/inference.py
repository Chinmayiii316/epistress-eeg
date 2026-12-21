"""
Standalone EEG Prediction and Inference Engine.
Implements independent, scientifically defensible prediction workflows for:
1. EPIStress Cognitive Stress Detection (4-channel Muse S @ 256 Hz)
2. Mendeley GAD-7 Trait Anxiety Screening (14-channel Emotiv EPOC+ @ 128 Hz)

Applies exact training-stage preprocessing, segmentation, multi-domain feature extraction,
scaling, model prediction, and local feature attribution.
"""

from __future__ import annotations
import sys
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
import scipy.io

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.filters import (
    butter_bandpass_filter,
    apply_notch_filter,
    assess_signal_quality
)
from src.features.extractor import extract_epoch_features as extract_muse_features
from src.anxiety.loader import preprocess_anxiety_signal
from src.anxiety.features import extract_epoch_features as extract_anxiety_epoch_features
from src.security.integrity import safe_joblib_load, safe_numpy_load, safe_mat_load
from src.security.pseudonymizer import reject_direct_identifiers_in_df

logger = logging.getLogger(__name__)

# Expected hardware specifications
MUSE_S_CHANNELS = ["RAW_AF7", "RAW_AF8", "RAW_TP9", "RAW_TP10"]
MUSE_S_FS = 256.0
MUSE_S_EPOCH_SEC = 4.0
MUSE_S_EPOCH_SAMPLES = 1024  # 4.0s * 256 Hz

EMOTIV_CHANNELS = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
]
EMOTIV_FS = 128.0
EMOTIV_EPOCH_SEC = 4.0
EMOTIV_EPOCH_SAMPLES = 512  # 4.0s * 128 Hz


def load_stress_pipeline(model_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the trained EPIStress cognitive stress classification pipeline artifact."""
    target_path = model_path or (PROJECT_ROOT / "models" / "stress_pipeline.joblib")
    if not target_path.exists():
        raise FileNotFoundError(
            f"Stress pipeline artifact not found at {target_path}. "
            "Please run scripts/export_trained_models.py first."
        )
    artifact = safe_joblib_load(target_path)
    required_keys = ["model", "scaler", "feature_names", "hardware_requirements"]
    for k in required_keys:
        if k not in artifact:
            raise KeyError(f"Corrupt stress pipeline artifact: missing '{k}'")
    return artifact


def load_anxiety_pipeline(model_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the trained Mendeley GAD-7 anxiety screening pipeline artifact."""
    target_path = model_path or (PROJECT_ROOT / "models" / "anxiety_pipeline.joblib")
    if not target_path.exists():
        raise FileNotFoundError(
            f"Anxiety pipeline artifact not found at {target_path}. "
            "Please run scripts/export_trained_models.py first."
        )
    artifact = safe_joblib_load(target_path)
    required_keys = ["model", "scaler", "feature_names", "hardware_requirements"]
    for k in required_keys:
        if k not in artifact:
            raise KeyError(f"Corrupt anxiety pipeline artifact: missing '{k}'")
    return artifact


def _parse_and_validate_muse_input(
    data: Union[pd.DataFrame, np.ndarray, Path, str],
    fs: float,
    channel_names: Optional[List[str]] = None
) -> Tuple[np.ndarray, List[str]]:
    """Parse, validate shape, and extract 4-channel Muse S EEG array (4, n_samples)."""
    # 1. Reject incompatible sampling frequency
    if abs(fs - MUSE_S_FS) > 1.0:
        raise ValueError(
            f"Incompatible sampling rate: {fs:.1f} Hz. The Muse S stress model strictly requires {MUSE_S_FS:.1f} Hz. "
            f"(If you are using 128 Hz Emotiv data, please use predict_anxiety instead)."
        )

    # 2. Parse from file path if necessary
    if isinstance(data, (str, Path)):
        p = Path(data)
        if not p.exists():
            raise FileNotFoundError(f"Input EEG file not found: {p}")
        if p.suffix.lower() == ".csv":
            df = pd.read_csv(p)
            data = df
        elif p.suffix.lower() in [".npy"]:
            data = safe_numpy_load(p)
        elif p.suffix.lower() in [".mat"]:
            raise ValueError(
                "Provided .mat file is typically an Emotiv anxiety recording. "
                "The EPIStress stress model expects Muse S 4-channel CSV or array format."
            )
        else:
            raise ValueError(f"Unsupported file format for stress inference: {p.suffix}")

    # 3. Handle DataFrame
    if isinstance(data, pd.DataFrame):
        reject_direct_identifiers_in_df(data)
        cols = list(data.columns)
        # Check if 14 Emotiv channels were mistakenly passed
        if any(c in EMOTIV_CHANNELS for c in cols) and len([c for c in cols if c in EMOTIV_CHANNELS]) >= 7:
            raise ValueError(
                "Input DataFrame contains Emotiv EPOC+ 14-channel layout. "
                "The stress model requires 4-channel Muse S data. Use predict_anxiety instead."
            )

        # Look for standard Muse S channel names
        matched_channels = []
        for expected in MUSE_S_CHANNELS:
            clean_expected = expected.replace("RAW_", "")
            if expected in cols:
                matched_channels.append(expected)
            elif clean_expected in cols:
                matched_channels.append(clean_expected)
            else:
                break

        if len(matched_channels) == 4:
            arr = data[matched_channels].values.T.astype(np.float64)  # (4, n_samples)
            return arr, MUSE_S_CHANNELS
        elif len(cols) == 4:
            arr = data.values.T.astype(np.float64)
            return arr, MUSE_S_CHANNELS
        else:
            raise ValueError(
                f"DataFrame has {len(cols)} columns ({cols[:6]}...). Expected 4 Muse S channels: {MUSE_S_CHANNELS}."
            )

    # 4. Handle numpy array
    if isinstance(data, np.ndarray):
        arr = data.astype(np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D EEG array, received shape {arr.shape} with {arr.ndim} dimensions.")

        # Check for 14 channels passed to 4-channel model
        if 14 in arr.shape:
            raise ValueError(
                f"Input array has 14 channels (shape {arr.shape}). "
                "The stress model requires 4 Muse S channels at 256 Hz. Use predict_anxiety for 14-channel data."
            )

        if arr.shape[0] == 4:
            return arr, MUSE_S_CHANNELS
        elif arr.shape[1] == 4:
            return arr.T, MUSE_S_CHANNELS
        else:
            raise ValueError(
                f"Input array shape {arr.shape} does not have 4 channels. "
                f"Expected shape (4, n_samples) or (n_samples, 4) for Muse S montage."
            )

    raise TypeError(f"Unsupported data type for stress inference: {type(data)}")


def _parse_and_validate_emotiv_input(
    data: Union[pd.DataFrame, np.ndarray, Path, str, Dict[str, Any]],
    fs: float,
    channel_names: Optional[List[str]] = None
) -> Tuple[np.ndarray, List[str]]:
    """Parse, validate shape, and extract 14-channel Emotiv EEG array (n_samples, 14)."""
    # 1. Reject incompatible sampling frequency
    if abs(fs - EMOTIV_FS) > 1.0:
        raise ValueError(
            f"Incompatible sampling rate: {fs:.1f} Hz. The Emotiv anxiety model strictly requires {EMOTIV_FS:.1f} Hz. "
            f"(If you are using 256 Hz Muse S data, please use predict_stress instead)."
        )

    # 2. Parse from file path if necessary
    if isinstance(data, (str, Path)):
        p = Path(data)
        if not p.exists():
            raise FileNotFoundError(f"Input EEG file not found: {p}")
        if p.suffix.lower() == ".mat":
            mat = safe_mat_load(p)
            data = mat
        elif p.suffix.lower() == ".csv":
            df = pd.read_csv(p)
            data = df
        elif p.suffix.lower() == ".npy":
            data = safe_numpy_load(p)
        else:
            raise ValueError(f"Unsupported file format for anxiety inference: {p.suffix}")

    # 3. Handle dictionary (e.g. from scipy.io.loadmat)
    if isinstance(data, dict):
        if "EEGData" in data:
            arr = data["EEGData"].astype(np.float64)
        elif "raw_signal" in data:
            arr = data["raw_signal"].astype(np.float64)
        else:
            # Look for 2D array inside dict
            candidate = None
            for k, v in data.items():
                if isinstance(v, np.ndarray) and v.ndim == 2 and 14 in v.shape:
                    candidate = v.astype(np.float64)
                    break
            if candidate is None:
                raise KeyError(
                    f"MAT dictionary does not contain 'EEGData' or compatible 14-channel array. Keys: {list(data.keys())}"
                )
            arr = candidate

        if arr.shape[1] == 14:
            return arr, EMOTIV_CHANNELS
        elif arr.shape[0] == 14:
            return arr.T, EMOTIV_CHANNELS
        else:
            raise ValueError(f"MAT array shape {arr.shape} does not have 14 channels.")

    # 4. Handle DataFrame
    if isinstance(data, pd.DataFrame):
        reject_direct_identifiers_in_df(data)
        cols = list(data.columns)
        # Check if 4 Muse S channels were mistakenly passed
        if any(c in MUSE_S_CHANNELS for c in cols) and len(cols) == 4:
            raise ValueError(
                "Input DataFrame contains Muse S 4-channel layout. "
                "The anxiety model requires 14-channel Emotiv EPOC+ data at 128 Hz. Use predict_stress instead."
            )

        matched = [c for c in EMOTIV_CHANNELS if c in cols]
        if len(matched) == 14:
            arr = data[EMOTIV_CHANNELS].values.astype(np.float64)
            return arr, EMOTIV_CHANNELS
        elif len(cols) == 14:
            arr = data.values.astype(np.float64)
            return arr, EMOTIV_CHANNELS
        else:
            raise ValueError(
                f"DataFrame has {len(cols)} columns. Expected 14 Emotiv channels: {EMOTIV_CHANNELS}."
            )

    # 5. Handle numpy array
    if isinstance(data, np.ndarray):
        arr = data.astype(np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D EEG array, received shape {arr.shape} with {arr.ndim} dimensions.")

        # Check for 4 channels passed to 14-channel model
        if 4 in arr.shape:
            raise ValueError(
                f"Input array has 4 channels (shape {arr.shape}). "
                "The anxiety model requires 14 Emotiv channels at 128 Hz. Use predict_stress for 4-channel data."
            )

        if arr.shape[1] == 14:
            return arr, EMOTIV_CHANNELS
        elif arr.shape[0] == 14:
            return arr.T, EMOTIV_CHANNELS
        else:
            raise ValueError(
                f"Input array shape {arr.shape} does not have 14 channels. "
                f"Expected shape (n_samples, 14) or (14, n_samples) for Emotiv EPOC+ montage."
            )

    raise TypeError(f"Unsupported data type for anxiety inference: {type(data)}")


def predict_stress(
    eeg_data: Union[pd.DataFrame, np.ndarray, Path, str],
    fs: float = MUSE_S_FS,
    channel_names: Optional[List[str]] = None,
    pipeline_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Run end-to-end cognitive stress prediction on compatible Muse S EEG data.

    Workflow:
    1. Validates 4-channel layout (RAW_AF7, RAW_AF8, RAW_TP9, RAW_TP10) and 256 Hz sampling rate.
    2. Runs signal quality assessment (flatline, clipping, NaN/Inf detection).
    3. Applies zero-phase Butterworth bandpass (0.5 - 45 Hz) and 50 Hz notch filter.
    4. Segments recording into contiguous 4.0s (1024-sample) epochs.
    5. Extracts 107 multi-domain features (time-domain, Hjorth, Welch PSD, FAA, entropy).
    6. Loads production pipeline, scales features, and generates predictions & stress probabilities.
    7. Computes mathematically grounded local feature contributions (standardized beta * z-score).

    Returns
    -------
    dict with keys:
        - predictions_df: DataFrame with epoch predictions, timestamps, probabilities
        - features_df: DataFrame of extracted 107 features
        - summary: Summary statistics across the recording
        - top_features: DataFrame of top contributing features for this recording
        - sqi_report: Channel-wise signal quality assessment
        - metadata: Model provenance and evaluation context
        - disclaimer: Clear scope and scientific limitations
    """
    # Step 1: Input parsing & validation
    raw_arr, channels = _parse_and_validate_muse_input(eeg_data, fs, channel_names)
    n_channels, n_samples = raw_arr.shape
    duration_sec = float(n_samples / fs)

    if n_samples < MUSE_S_EPOCH_SAMPLES:
        raise ValueError(
            f"Recording duration ({duration_sec:.2f}s, {n_samples} samples) is too short. "
            f"At least one 4.0s epoch ({MUSE_S_EPOCH_SAMPLES} samples at {fs} Hz) is required."
        )

    # Step 2: Signal Quality Inspection
    sqi_per_channel = {}
    for ch_idx, ch_name in enumerate(channels):
        ch_sig = raw_arr[ch_idx, :]
        sqi = assess_signal_quality(ch_sig)
        sqi_per_channel[ch_name] = sqi
        if not sqi["is_valid"] and sqi["flatline"]:
            logger.warning("Channel %s appears flatlined: %s", ch_name, sqi["reason"])

    # Step 3: Exact Preprocessing (Zero-Phase Bandpass + Notch)
    filtered_arr = np.zeros_like(raw_arr)
    for ch_idx in range(n_channels):
        sig = raw_arr[ch_idx, :]
        if np.isnan(sig).any():
            sig = np.nan_to_num(sig, nan=0.0)
        # 0.5 - 45 Hz zero-phase Butterworth SOS
        bp_sig = butter_bandpass_filter(sig, lowcut=0.5, highcut=45.0, fs=fs, order=4)
        # 50 Hz notch filter
        notch_sig = apply_notch_filter(bp_sig, freq=50.0, fs=fs, quality_factor=30.0)
        filtered_arr[ch_idx, :] = notch_sig

    # Step 4: Segmentation into 4.0s non-overlapping epochs
    n_epochs = int(n_samples // MUSE_S_EPOCH_SAMPLES)
    epoch_feature_rows = []
    epoch_time_ranges = []

    for i in range(n_epochs):
        start_idx = i * MUSE_S_EPOCH_SAMPLES
        end_idx = start_idx + MUSE_S_EPOCH_SAMPLES
        epoch_slice = filtered_arr[:, start_idx:end_idx]

        feats = extract_muse_features(epoch_slice, channel_names=channels, fs=fs)
        epoch_feature_rows.append(feats)
        epoch_time_ranges.append({
            "epoch_id": i + 1,
            "start_time_sec": round(float(start_idx / fs), 2),
            "end_time_sec": round(float(end_idx / fs), 2)
        })

    features_df = pd.DataFrame(epoch_feature_rows)

    # Step 5: Load Pipeline and Align Features
    pipeline = load_stress_pipeline(pipeline_path)
    expected_features = pipeline["feature_names"]
    scaler = pipeline["scaler"]
    model = pipeline["model"]

    # Verify all expected columns exist
    missing_feats = [f for f in expected_features if f not in features_df.columns]
    if missing_feats:
        raise KeyError(f"Feature extraction missing {len(missing_feats)} expected features: {missing_feats[:5]}")

    X = features_df[expected_features].values
    X_scaled = scaler.transform(X)

    # Step 6: Generate Predictions and Calibrated Probability Scores
    preds = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)  # [P(Class 0: Rest), P(Class 1: Stress)]

    # Step 7: Local Feature Attribution (Additive Linear Log-Odds Contributions)
    # c_ij = w_j * z_ij represents the exact contribution of feature j to epoch i log-odds
    coefs = model.coef_[0]  # shape (n_features,)
    feature_contributions = X_scaled * coefs  # shape (n_epochs, n_features)
    mean_contributions = np.mean(feature_contributions, axis=0)

    top_indices = np.argsort(np.abs(mean_contributions))[::-1][:10]
    top_features_list = []
    for idx in top_indices:
        feat_name = expected_features[idx]
        contr = float(mean_contributions[idx])
        direction = "Toward High Stress" if contr > 0 else "Toward Rest Baseline"
        top_features_list.append({
            "feature": feat_name,
            "mean_contribution_score": round(contr, 4),
            "influence_direction": direction,
            "raw_mean": round(float(np.mean(X[:, idx])), 4),
            "scaled_mean_z": round(float(np.mean(X_scaled[:, idx])), 4)
        })
    top_features_df = pd.DataFrame(top_features_list)

    # Step 8: Build Predictions DataFrame
    pred_rows = []
    for i in range(n_epochs):
        c_pred = int(preds[i])
        p_stress = float(probs[i, 1])
        c_label = "High Cognitive Stress" if c_pred == 1 else "Relaxation Baseline (Rest)"

        pred_rows.append({
            "epoch_id": epoch_time_ranges[i]["epoch_id"],
            "start_time_sec": epoch_time_ranges[i]["start_time_sec"],
            "end_time_sec": epoch_time_ranges[i]["end_time_sec"],
            "predicted_class": c_pred,
            "predicted_label": c_label,
            "stress_probability": round(p_stress, 4),
            "decision_confidence": round(abs(p_stress - 0.5) * 2.0, 4)  # Distance from 0.5 boundary
        })
    predictions_df = pd.DataFrame(pred_rows)

    stress_epochs = int(np.sum(preds == 1))
    rest_epochs = int(np.sum(preds == 0))
    stress_pct = float(stress_epochs / n_epochs * 100.0) if n_epochs > 0 else 0.0
    mean_stress_p = float(np.mean(probs[:, 1]))

    summary = {
        "analysis_type": "EPIStress Cognitive Stress Detection",
        "total_duration_sec": round(duration_sec, 2),
        "total_epochs": n_epochs,
        "stress_epochs": stress_epochs,
        "rest_epochs": rest_epochs,
        "stress_epoch_percentage": round(stress_pct, 1),
        "mean_stress_probability": round(mean_stress_p, 4),
        "overall_dominant_state": "High Cognitive Stress" if stress_pct >= 50.0 else "Relaxation Baseline (Rest)"
    }

    metadata = {
        "model_architecture": "Logistic Regression (L2, class_weight='balanced')",
        "training_dataset": "EPIStress (Adults with Epilepsy performing cognitive and relaxation tasks)",
        "evaluated_loso_balanced_acc": "57.32% ± 12.03% (Pooled: 58.25%)",
        "channels_used": channels,
        "sampling_rate_hz": fs,
        "feature_count": len(expected_features)
    }

    disclaimer = (
        "SCIENTIFIC NOTICE: This cognitive stress model was trained on the EPIStress dataset (adults with epilepsy). "
        "It distinguishes periods of intense cognitive workload from baseline relaxation. "
        "It does NOT evaluate psychiatric anxiety, does not predict epileptic seizures, "
        "and is intended strictly as a research tool, not a clinical diagnostic system."
    )

    return {
        "prediction_mode": "task_only",
        "calibration_applied": False,
        "predictions_df": predictions_df,
        "features_df": features_df,
        "summary": summary,
        "top_features": top_features_df,
        "sqi_report": sqi_per_channel,
        "metadata": metadata,
        "disclaimer": disclaimer
    }


def predict_anxiety(
    eeg_data: Union[pd.DataFrame, np.ndarray, Path, str, Dict[str, Any]],
    fs: float = EMOTIV_FS,
    channel_names: Optional[List[str]] = None,
    pipeline_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Run end-to-end trait anxiety screening prediction on compatible Emotiv EPOC+ EEG data.

    Workflow:
    1. Validates 14-channel layout and 128 Hz sampling rate.
    2. Runs signal quality assessment (flatline, clipping, NaN/Inf detection).
    3. Applies exact training preprocessing (DC offset removal, 0.5 - 45 Hz bandpass, 50 Hz notch).
    4. Segments recording into contiguous 4.0s (512-sample) epochs.
    5. Extracts 345 multi-domain features across 14 channels and 9 asymmetry pairs.
    6. Loads production Random Forest pipeline, scales features, and generates predictions & risk scores.
    7. Computes feature attribution ranking based on Random Forest tree importance & feature deviations.

    Returns
    -------
    dict with keys:
        - predictions_df: DataFrame with epoch predictions, timestamps, probabilities
        - features_df: DataFrame of extracted 345 features
        - summary: Summary statistics across the recording
        - top_features: DataFrame of top contributing features for this recording
        - sqi_report: Channel-wise signal quality assessment
        - metadata: Model provenance and evaluation context
        - disclaimer: Prominent population and non-clinical disclaimer
    """
    # Step 1: Input parsing & validation
    raw_arr, channels = _parse_and_validate_emotiv_input(eeg_data, fs, channel_names)
    n_samples, n_channels = raw_arr.shape
    duration_sec = float(n_samples / fs)

    if n_samples < EMOTIV_EPOCH_SAMPLES:
        raise ValueError(
            f"Recording duration ({duration_sec:.2f}s, {n_samples} samples) is too short. "
            f"At least one 4.0s epoch ({EMOTIV_EPOCH_SAMPLES} samples at {fs} Hz) is required."
        )

    # Step 2: Signal Quality Inspection
    sqi_per_channel = {}
    for ch_idx, ch_name in enumerate(channels):
        ch_sig = raw_arr[:, ch_idx]
        sqi = assess_signal_quality(ch_sig)
        sqi_per_channel[ch_name] = sqi
        if not sqi["is_valid"] and sqi["flatline"]:
            logger.warning("Channel %s appears flatlined: %s", ch_name, sqi["reason"])

    # Step 3: Exact Preprocessing (DC offset removal + Bandpass + Notch)
    if np.isnan(raw_arr).any():
        raw_arr = np.nan_to_num(raw_arr, nan=0.0)
    filtered_arr = preprocess_anxiety_signal(raw_arr, fs=fs)

    # Step 4: Segmentation into 4.0s non-overlapping epochs
    n_epochs = int(n_samples // EMOTIV_EPOCH_SAMPLES)
    epoch_feature_rows = []
    epoch_time_ranges = []

    for i in range(n_epochs):
        start_idx = i * EMOTIV_EPOCH_SAMPLES
        end_idx = start_idx + EMOTIV_EPOCH_SAMPLES
        epoch_slice = filtered_arr[start_idx:end_idx, :]

        feats = extract_anxiety_epoch_features(epoch_slice, channels=channels, fs=fs)
        epoch_feature_rows.append(feats)
        epoch_time_ranges.append({
            "epoch_id": i + 1,
            "start_time_sec": round(float(start_idx / fs), 2),
            "end_time_sec": round(float(end_idx / fs), 2)
        })

    features_df = pd.DataFrame(epoch_feature_rows)

    # Step 5: Load Pipeline and Align Features
    pipeline = load_anxiety_pipeline(pipeline_path)
    expected_features = pipeline["feature_names"]
    scaler = pipeline["scaler"]
    model = pipeline["model"]

    missing_feats = [f for f in expected_features if f not in features_df.columns]
    if missing_feats:
        raise KeyError(f"Feature extraction missing {len(missing_feats)} expected features: {missing_feats[:5]}")

    X = features_df[expected_features].values
    X_scaled = scaler.transform(X)

    # Step 6: Generate Predictions and Probability Scores
    preds = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)  # [P(Class 0: Control), P(Class 1: Anxiety)]

    # Step 7: Feature Attribution
    # In Random Forest, we combine global tree feature importance with this recording's standardized deviations |z|
    rf_importances = model.feature_importances_
    mean_recording_z = np.mean(np.abs(X_scaled), axis=0)
    combined_relevance = rf_importances * (1.0 + mean_recording_z)

    top_indices = np.argsort(combined_relevance)[::-1][:10]
    top_features_list = []
    for idx in top_indices:
        feat_name = expected_features[idx]
        top_features_list.append({
            "feature": feat_name,
            "rf_importance": round(float(rf_importances[idx]), 4),
            "recording_mean_z": round(float(np.mean(X_scaled[:, idx])), 4),
            "raw_mean": round(float(np.mean(X[:, idx])), 4)
        })
    top_features_df = pd.DataFrame(top_features_list)

    # Step 8: Build Predictions DataFrame
    pred_rows = []
    for i in range(n_epochs):
        c_pred = int(preds[i])
        p_anx = float(probs[i, 1])
        c_label = "Severe Anxiety Indication" if c_pred == 1 else "Control (Minimal/No Anxiety)"

        pred_rows.append({
            "epoch_id": epoch_time_ranges[i]["epoch_id"],
            "start_time_sec": epoch_time_ranges[i]["start_time_sec"],
            "end_time_sec": epoch_time_ranges[i]["end_time_sec"],
            "predicted_class": c_pred,
            "predicted_label": c_label,
            "anxiety_probability": round(p_anx, 4),
            "decision_confidence": round(abs(p_anx - 0.5) * 2.0, 4)
        })
    predictions_df = pd.DataFrame(pred_rows)

    anx_epochs = int(np.sum(preds == 1))
    ctrl_epochs = int(np.sum(preds == 0))
    anx_pct = float(anx_epochs / n_epochs * 100.0) if n_epochs > 0 else 0.0
    mean_anx_p = float(np.mean(probs[:, 1]))

    summary = {
        "analysis_type": "Mendeley GAD-7 Trait Anxiety Screening (Exploratory Prototype)",
        "total_duration_sec": round(duration_sec, 2),
        "total_epochs": n_epochs,
        "anxiety_indication_epochs": anx_epochs,
        "control_epochs": ctrl_epochs,
        "anxiety_epoch_percentage": round(anx_pct, 1),
        "mean_anxiety_probability": round(mean_anx_p, 4),
        "overall_dominant_state": "Severe Anxiety Indication" if anx_pct >= 50.0 else "Control (Minimal/No Anxiety)"
    }

    metadata = {
        "model_architecture": "Random Forest Classifier (100 estimators, balanced class weights)",
        "training_dataset": "Mendeley GAD-7 Anxiety EEG Dataset v2 (38 university students, non-epilepsy)",
        "evaluated_groupkfold_balanced_acc": "52.52% ± 8.31% (Pooled: 52.31%)",
        "channels_used": channels,
        "sampling_rate_hz": fs,
        "feature_count": len(expected_features)
    }

    disclaimer = (
        "⚠️ CRITICAL CLINICAL DISCLAIMER: This is a research prototype, not a clinically validated diagnostic system. "
        "The anxiety model was trained on a non-epilepsy-specific population (young adult university students, N=38) "
        "and has NOT been validated for detecting anxiety in epilepsy patients. "
        "It must not be used for psychiatric diagnosis, medical triage, or treatment selection."
    )

    return {
        "prediction_mode": "anxiety_screening",
        "calibration_applied": False,
        "predictions_df": predictions_df,
        "features_df": features_df,
        "summary": summary,
        "top_features": top_features_df,
        "sqi_report": sqi_per_channel,
        "metadata": metadata,
        "disclaimer": disclaimer
    }


def load_calibrated_stress_pipeline(model_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the trained participant-specific calibrated Random Forest stress pipeline artifact."""
    target_path = model_path or (PROJECT_ROOT / "models" / "calibrated_stress_pipeline.joblib")
    if not target_path.exists():
        raise FileNotFoundError(
            f"Calibrated stress pipeline artifact not found at {target_path}. "
            "Please run scripts/export_calibrated_model.py first."
        )
    artifact = safe_joblib_load(target_path)
    required_keys = ["model", "scaler", "feature_names", "power_features", "hardware_requirements"]
    for k in required_keys:
        if k not in artifact:
            raise KeyError(f"Corrupt calibrated stress pipeline artifact: missing '{k}'")
    return artifact


def extract_muse_epoch_features_from_array(
    raw_arr: np.ndarray,
    fs: float = MUSE_S_FS,
    channels: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], np.ndarray]:
    """
    Apply zero-phase Butterworth bandpass (0.5-45 Hz) and 50 Hz notch filter,
    segment into 4.0s (1024-sample) epochs, and extract 107 multi-domain features.
    """
    ch_names = channels or MUSE_S_CHANNELS
    n_channels, n_samples = raw_arr.shape
    if n_samples < MUSE_S_EPOCH_SAMPLES:
        raise ValueError(
            f"Recording duration ({n_samples/fs:.2f}s, {n_samples} samples) is too short. "
            f"At least one 4.0s epoch ({MUSE_S_EPOCH_SAMPLES} samples at {fs} Hz) is required."
        )

    # Filter
    filtered_arr = np.zeros_like(raw_arr)
    for ch_idx in range(n_channels):
        sig = raw_arr[ch_idx, :]
        if np.isnan(sig).any():
            sig = np.nan_to_num(sig, nan=0.0)
        bp_sig = butter_bandpass_filter(sig, lowcut=0.5, highcut=45.0, fs=fs, order=4)
        notch_sig = apply_notch_filter(bp_sig, freq=50.0, fs=fs, quality_factor=30.0)
        filtered_arr[ch_idx, :] = notch_sig

    # Segment
    n_epochs = int(n_samples // MUSE_S_EPOCH_SAMPLES)
    epoch_feature_rows = []
    epoch_time_ranges = []

    for i in range(n_epochs):
        start_idx = i * MUSE_S_EPOCH_SAMPLES
        end_idx = start_idx + MUSE_S_EPOCH_SAMPLES
        epoch_slice = filtered_arr[:, start_idx:end_idx]

        feats = extract_muse_features(epoch_slice, channel_names=ch_names, fs=fs)
        epoch_feature_rows.append(feats)
        epoch_time_ranges.append({
            "epoch_id": i + 1,
            "start_time_sec": round(float(start_idx / fs), 2),
            "end_time_sec": round(float(end_idx / fs), 2)
        })

    features_df = pd.DataFrame(epoch_feature_rows)
    return features_df, epoch_time_ranges, filtered_arr


def calibrate_features_with_baseline(
    task_features_df: pd.DataFrame,
    baseline_features_df: pd.DataFrame,
    power_cols: List[str],
    epsilon: float = 1e-6
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Normalizes task absolute and total power features using participant resting baseline medians:
        Delta_Power = 10 * log10((P_task + eps) / (P_baseline_median + eps))
    Operates strictly within-participant. Epsilon ensures numerical stability.
    """
    baseline_medians = baseline_features_df[power_cols].median()
    calib_task_df = task_features_df.copy()

    for col in power_cols:
        med_val = baseline_medians[col]
        denom = med_val + epsilon
        numer = calib_task_df[col].values + epsilon
        numer = np.maximum(numer, 1e-12)
        denom = max(denom, 1e-12)
        calib_task_df[col] = 10.0 * np.log10(numer / denom)

    return calib_task_df, baseline_medians


def predict_calibrated_stress(
    task_eeg: Union[pd.DataFrame, np.ndarray, Path, str],
    baseline_eeg: Union[pd.DataFrame, np.ndarray, Path, str],
    fs: float = MUSE_S_FS,
    channel_names: Optional[List[str]] = None,
    pipeline_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Run end-to-end participant-specific baseline-calibrated cognitive stress prediction.

    Dual-input workflow:
    1. Validates both resting baseline EEG and task EEG for 4-channel Muse S layout and 256 Hz fs.
    2. Enforces minimum duration (>= 4.0s for baseline and task).
    3. Assesses electrode signal quality (SQI) for both recordings.
    4. Applies zero-phase bandpass (0.5 - 45 Hz) and 50 Hz notch filter to both recordings.
    5. Extracts 107 multi-domain features from baseline and task epochs.
    6. Calculates resting baseline power medians (24 band & total power features).
    7. Applies decibel log-ratio normalization (Delta_Power = 10 * log10((Task + eps) / (Base + eps))).
    8. Scales calibrated task features and executes the validated Calibrated Random Forest model.
    9. Ranks top contributing features by Random Forest Gini importance with baseline shift values.
    """
    if baseline_eeg is None:
        raise ValueError(
            "Baseline EEG recording is required for calibrated stress prediction. "
            "To analyze task EEG without a baseline, please switch to 'Task EEG Only' mode."
        )

    # 1. Parse and validate inputs
    raw_task, task_channels = _parse_and_validate_muse_input(task_eeg, fs, channel_names)
    raw_base, base_channels = _parse_and_validate_muse_input(baseline_eeg, fs, channel_names)

    if task_channels != base_channels:
        raise ValueError(
            f"Channel layout mismatch between baseline ({base_channels}) and task ({task_channels})."
        )

    n_samples_task = raw_task.shape[1]
    n_samples_base = raw_base.shape[1]
    dur_task = float(n_samples_task / fs)
    dur_base = float(n_samples_base / fs)

    if n_samples_base < MUSE_S_EPOCH_SAMPLES:
        raise ValueError(
            f"Baseline recording duration ({dur_base:.2f}s) is too short. "
            f"At least one 4.0s resting epoch ({MUSE_S_EPOCH_SAMPLES} samples at {fs} Hz) is required for calibration."
        )
    if n_samples_task < MUSE_S_EPOCH_SAMPLES:
        raise ValueError(
            f"Task recording duration ({dur_task:.2f}s) is too short. "
            f"At least one 4.0s epoch ({MUSE_S_EPOCH_SAMPLES} samples at {fs} Hz) is required."
        )

    # 2. Signal Quality Inspection for baseline and task
    sqi_task = {}
    sqi_base = {}
    for ch_idx, ch_name in enumerate(task_channels):
        sqi_task[ch_name] = assess_signal_quality(raw_task[ch_idx, :])
        sqi_base[ch_name] = assess_signal_quality(raw_base[ch_idx, :])

    # 3. Extract features from baseline and task
    base_features_df, base_time_ranges, _ = extract_muse_epoch_features_from_array(
        raw_base, fs=fs, channels=task_channels
    )
    task_features_df, task_time_ranges, _ = extract_muse_epoch_features_from_array(
        raw_task, fs=fs, channels=task_channels
    )

    # 4. Load Calibrated Pipeline Artifact
    pipeline = load_calibrated_stress_pipeline(pipeline_path)
    expected_features = pipeline["feature_names"]
    power_features = pipeline["power_features"]
    scaler = pipeline["scaler"]
    model = pipeline["model"]
    epsilon = pipeline.get("epsilon", 1e-6)

    # 5. Apply Participant Baseline Calibration
    calib_task_df, baseline_medians = calibrate_features_with_baseline(
        task_features_df, base_features_df, power_features, epsilon=epsilon
    )

    # Verify feature alignment
    missing_feats = [f for f in expected_features if f not in calib_task_df.columns]
    if missing_feats:
        raise KeyError(f"Feature table missing {len(missing_feats)} expected features: {missing_feats[:5]}")

    X_calib = calib_task_df[expected_features].values
    X_scaled = scaler.transform(X_calib)

    # 6. Generate Predictions & Probabilities
    preds = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)

    # 7. Feature Importance Ranking (Random Forest Gini Importance)
    importances = model.feature_importances_
    top_indices = np.argsort(importances)[::-1][:10]
    top_features_list = []
    for idx in top_indices:
        feat_name = expected_features[idx]
        imp = float(importances[idx])
        raw_val = float(np.mean(task_features_df[feat_name]))
        calib_val = float(np.mean(calib_task_df[feat_name]))
        base_val = float(baseline_medians.get(feat_name, np.median(base_features_df[feat_name])))
        is_power = feat_name in power_features
        top_features_list.append({
            "feature": feat_name,
            "rf_importance": round(imp, 4),
            "task_mean": round(raw_val, 4),
            "baseline_median": round(base_val, 4),
            "calibrated_delta_db": round(calib_val, 2) if is_power else round(calib_val - base_val, 4),
            "is_spectral_calibrated": is_power
        })
    top_features_df = pd.DataFrame(top_features_list)

    # 8. Build Predictions DataFrame
    n_epochs = len(task_time_ranges)
    pred_rows = []
    for i in range(n_epochs):
        c_pred = int(preds[i])
        p_stress = float(probs[i, 1])
        c_label = "High Cognitive Stress" if c_pred == 1 else "Relaxation Baseline (Rest)"
        pred_rows.append({
            "epoch_id": task_time_ranges[i]["epoch_id"],
            "start_time_sec": task_time_ranges[i]["start_time_sec"],
            "end_time_sec": task_time_ranges[i]["end_time_sec"],
            "predicted_class": c_pred,
            "predicted_label": c_label,
            "stress_probability": round(p_stress, 4),
            "decision_confidence": round(abs(p_stress - 0.5) * 2.0, 4)
        })
    predictions_df = pd.DataFrame(pred_rows)

    stress_epochs = int(np.sum(preds == 1))
    rest_epochs = int(np.sum(preds == 0))
    stress_pct = float(stress_epochs / n_epochs * 100.0) if n_epochs > 0 else 0.0
    mean_stress_p = float(np.mean(probs[:, 1]))

    summary = {
        "analysis_type": "Participant-Calibrated Cognitive Stress Detection",
        "prediction_mode": "baseline_calibrated",
        "calibration_applied": True,
        "baseline_duration_sec": round(dur_base, 2),
        "baseline_epochs": len(base_time_ranges),
        "task_duration_sec": round(dur_task, 2),
        "total_task_epochs": n_epochs,
        "stress_epochs": stress_epochs,
        "rest_epochs": rest_epochs,
        "stress_epoch_percentage": round(stress_pct, 1),
        "mean_stress_probability": round(mean_stress_p, 4),
        "overall_dominant_state": "High Cognitive Stress" if stress_pct >= 50.0 else "Relaxation Baseline (Rest)"
    }

    metadata = {
        "model_architecture": "Calibrated Random Forest (100 estimators, max_depth=8, balanced class weights)",
        "training_dataset": "EPIStress Laboratory Cohort (18 adults with epilepsy)",
        "evaluated_strict_split_loso_bal_acc": "66.89% ± 11.36% (Control: 57.41% ± 9.58%, Net Gain: +9.49%)",
        "statistical_significance": "p = 0.0050 (paired t-test), p = 0.0077 (Wilcoxon signed-rank)",
        "channels_used": task_channels,
        "sampling_rate_hz": fs,
        "feature_count": len(expected_features),
        "calibrated_power_features": len(power_features)
    }

    disclaimer = (
        "SCIENTIFIC NOTICE: This calibrated stress model applies participant-specific resting baseline normalization "
        "to remove static skull impedance and electrophysiological offsets. It distinguishes periods of intense cognitive "
        "workload from baseline relaxation. It does NOT evaluate psychiatric anxiety, does not predict epileptic seizures, "
        "and is intended strictly as a research tool, not a clinical diagnostic system."
    )

    return {
        "prediction_mode": "baseline_calibrated",
        "predictions_df": predictions_df,
        "features_df": calib_task_df,
        "raw_task_features_df": task_features_df,
        "baseline_features_df": base_features_df,
        "baseline_medians": baseline_medians.to_dict(),
        "summary": summary,
        "top_features": top_features_df,
        "sqi_report": {
            "task": sqi_task,
            "baseline": sqi_base
        },
        "metadata": metadata,
        "disclaimer": disclaimer,
        "calibration_applied": True
    }


def load_spectral_calibrated_stress_pipeline(model_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the trained participant-specific 55-feature spectral-only calibrated Random Forest stress pipeline artifact."""
    target_path = model_path or (PROJECT_ROOT / "models" / "spectral_calibrated_stress_pipeline.joblib")
    if not target_path.exists():
        raise FileNotFoundError(
            f"Spectral calibrated stress pipeline artifact not found at {target_path}. "
            "Please run scripts/export_spectral_calibrated_model.py first."
        )
    artifact = safe_joblib_load(target_path)
    required_keys = [
        "model", "scaler", "feature_names", "power_features", "rel_features",
        "ratio_features", "asym_features", "hardware_requirements"
    ]
    for k in required_keys:
        if k not in artifact:
            raise KeyError(f"Corrupt spectral calibrated stress pipeline artifact: missing '{k}'")

    if len(artifact["feature_names"]) != 55:
        raise ValueError(f"Corrupt spectral calibrated artifact: expected 55 features, found {len(artifact['feature_names'])}")

    return artifact


def calibrate_spectral_features_with_baseline(
    task_features_df: pd.DataFrame,
    baseline_features_df: pd.DataFrame,
    power_cols: List[str],
    rel_cols: List[str],
    ratio_cols: List[str],
    epsilon: float = 1e-6
) -> Tuple[pd.DataFrame, Dict[str, pd.Series]]:
    """
    Normalizes task oscillatory spectral features using participant resting baseline medians:
        1. Band Powers: 10 * log10((P_task + eps) / (P_baseline + eps))  [decibels]
        2. Relative Powers: Rel_task - Rel_baseline                      [difference]
        3. Power Ratios: 10 * log10((R_task + eps) / (R_baseline + eps)) [decibels]
    Operates strictly within-participant. Epsilon ensures numerical stability.
    """
    power_medians = baseline_features_df[power_cols].median()
    rel_medians = baseline_features_df[rel_cols].median()
    ratio_medians = baseline_features_df[ratio_cols].median()

    calib_task_df = task_features_df.copy()

    # 1. Band powers in dB
    for col in power_cols:
        med_val = power_medians[col]
        denom = max(med_val + epsilon, 1e-12)
        numer = np.maximum(calib_task_df[col].values + epsilon, 1e-12)
        calib_task_df[col] = 10.0 * np.log10(numer / denom)

    # 2. Relative powers by difference
    for col in rel_cols:
        calib_task_df[col] = calib_task_df[col].values - rel_medians[col]

    # 3. Power ratios in dB
    for col in ratio_cols:
        med_val = ratio_medians[col]
        denom = max(med_val + epsilon, 1e-12)
        numer = np.maximum(calib_task_df[col].values + epsilon, 1e-12)
        calib_task_df[col] = 10.0 * np.log10(numer / denom)

    baseline_medians_dict = {
        "power": power_medians,
        "rel": rel_medians,
        "ratio": ratio_medians
    }
    return calib_task_df, baseline_medians_dict


def predict_spectral_calibrated_stress(
    task_eeg: Union[pd.DataFrame, np.ndarray, Path, str],
    baseline_eeg: Union[pd.DataFrame, np.ndarray, Path, str],
    fs: float = MUSE_S_FS,
    channel_names: Optional[List[str]] = None,
    pipeline_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Run end-to-end participant-specific spectral-only baseline-calibrated cognitive stress prediction.
    Evaluated at 69.25% ± 10.96% balanced accuracy under 18-fold LOSO strict temporal split.

    Workflow:
    1. Validates both resting baseline EEG and task EEG for 4-channel Muse S layout and 256 Hz fs.
    2. Enforces minimum duration (>= 4.0s for baseline and task).
    3. Assesses electrode signal quality (SQI) for both recordings.
    4. Applies zero-phase bandpass (0.5 - 45 Hz) and 50 Hz notch filter to both recordings.
    5. Extracts 107 multi-domain features from baseline and task epochs.
    6. Loads the 55-feature spectral-calibrated pipeline artifact.
    7. Calibrates oscillatory spectral features:
       - 24 band powers in dB relative to rest median
       - 20 relative band powers by rest median subtraction
       - 8 engagement & TBR ratios in dB relative to rest median
       - 3 hemispheric asymmetries passed through
    8. Strictly slices feature matrix to the exact 55 spectral features in canonical order.
       Guarantees that 107 features are never passed into the 55-feature scaler / model.
    9. Scales with the 55-feature StandardScaler and executes the depth=6 Random Forest model.
    10. Ranks top contributing spectral features by Gini importance with baseline shift values.
    """
    if baseline_eeg is None:
        raise ValueError(
            "Baseline EEG recording is required for spectral-calibrated stress prediction. "
            "To analyze task EEG without a baseline, please switch to 'Task EEG Only' mode."
        )

    # 1. Parse and validate inputs
    raw_task, task_channels = _parse_and_validate_muse_input(task_eeg, fs, channel_names)
    raw_base, base_channels = _parse_and_validate_muse_input(baseline_eeg, fs, channel_names)

    if task_channels != base_channels:
        raise ValueError(
            f"Channel layout mismatch between baseline ({base_channels}) and task ({task_channels})."
        )

    n_samples_task = raw_task.shape[1]
    n_samples_base = raw_base.shape[1]
    dur_task = float(n_samples_task / fs)
    dur_base = float(n_samples_base / fs)

    if n_samples_base < MUSE_S_EPOCH_SAMPLES:
        raise ValueError(
            f"Baseline recording duration ({dur_base:.2f}s) is too short. "
            f"At least one 4.0s resting epoch ({MUSE_S_EPOCH_SAMPLES} samples at {fs} Hz) is required for calibration."
        )
    if n_samples_task < MUSE_S_EPOCH_SAMPLES:
        raise ValueError(
            f"Task recording duration ({dur_task:.2f}s) is too short. "
            f"At least one 4.0s epoch ({MUSE_S_EPOCH_SAMPLES} samples at {fs} Hz) is required."
        )

    # 2. Signal Quality Inspection for baseline and task
    sqi_task = {}
    sqi_base = {}
    for ch_idx, ch_name in enumerate(task_channels):
        sqi_task[ch_name] = assess_signal_quality(raw_task[ch_idx, :])
        sqi_base[ch_name] = assess_signal_quality(raw_base[ch_idx, :])

    # 3. Extract features from baseline and task
    base_features_df, base_time_ranges, _ = extract_muse_epoch_features_from_array(
        raw_base, fs=fs, channels=task_channels
    )
    task_features_df, task_time_ranges, _ = extract_muse_epoch_features_from_array(
        raw_task, fs=fs, channels=task_channels
    )

    # 4. Load Spectral Calibrated Pipeline Artifact
    pipeline = load_spectral_calibrated_stress_pipeline(pipeline_path)
    expected_features = pipeline["feature_names"]
    power_features = pipeline["power_features"]
    rel_features = pipeline["rel_features"]
    ratio_features = pipeline["ratio_features"]
    asym_features = pipeline["asym_features"]
    scaler = pipeline["scaler"]
    model = pipeline["model"]
    epsilon = pipeline.get("epsilon", 1e-6)

    # Verify artifact integrity
    if len(expected_features) != 55:
        raise ValueError(f"Expected 55 features in spectral calibrated pipeline, got {len(expected_features)}")

    # 5. Apply Participant Spectral Calibration
    calib_task_df, baseline_medians_dict = calibrate_spectral_features_with_baseline(
        task_features_df, base_features_df, power_features, rel_features, ratio_features, epsilon=epsilon
    )

    # Verify feature alignment
    missing_feats = [f for f in expected_features if f not in calib_task_df.columns]
    if missing_feats:
        raise KeyError(f"Feature table missing {len(missing_feats)} expected features: {missing_feats[:5]}")

    # Strictly slice to the 55 canonical spectral features (dropping all 44 time-domain and non-spectral columns)
    X_calib = calib_task_df[expected_features].values
    if X_calib.shape[1] != 55:
        raise ValueError(f"Input feature matrix dimension mismatch: got {X_calib.shape[1]} features, expected strictly 55 spectral features.")

    X_scaled = scaler.transform(X_calib)

    # 6. Generate Predictions & Probabilities
    preds = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)

    # 7. Feature Importance Ranking (Random Forest Gini Importance across the 55 features)
    importances = model.feature_importances_
    top_indices = np.argsort(importances)[::-1][:10]
    top_features_list = []
    for idx in top_indices:
        feat_name = expected_features[idx]
        imp = float(importances[idx])
        raw_val = float(np.mean(task_features_df[feat_name]))
        calib_val = float(np.mean(calib_task_df[feat_name]))

        if feat_name in power_features:
            base_val = float(baseline_medians_dict["power"][feat_name])
            delta_label = round(calib_val, 2)  # already in dB
            domain_tag = "Band Power (dB)"
        elif feat_name in rel_features:
            base_val = float(baseline_medians_dict["rel"][feat_name])
            delta_label = round(calib_val, 4)  # diff
            domain_tag = "Relative Power (Diff)"
        elif feat_name in ratio_features:
            base_val = float(baseline_medians_dict["ratio"][feat_name])
            delta_label = round(calib_val, 2)  # in dB
            domain_tag = "Engagement Ratio (dB)"
        else:
            base_val = float(np.median(base_features_df[feat_name]))
            delta_label = round(calib_val - base_val, 4)
            domain_tag = "Hemispheric Asymmetry"

        top_features_list.append({
            "feature": feat_name,
            "rf_importance": round(imp, 4),
            "domain": domain_tag,
            "task_mean": round(raw_val, 4),
            "baseline_median": round(base_val, 4),
            "calibrated_delta": delta_label
        })
    top_features_df = pd.DataFrame(top_features_list)

    # 8. Build Predictions DataFrame
    n_epochs = len(task_time_ranges)
    pred_rows = []
    for i in range(n_epochs):
        c_pred = int(preds[i])
        p_stress = float(probs[i, 1])
        c_label = "High Cognitive Stress" if c_pred == 1 else "Relaxation Baseline (Rest)"
        pred_rows.append({
            "epoch_id": task_time_ranges[i]["epoch_id"],
            "start_time_sec": task_time_ranges[i]["start_time_sec"],
            "end_time_sec": task_time_ranges[i]["end_time_sec"],
            "predicted_class": c_pred,
            "predicted_label": c_label,
            "stress_probability": round(p_stress, 4),
            "decision_confidence": round(abs(p_stress - 0.5) * 2.0, 4)
        })
    predictions_df = pd.DataFrame(pred_rows)

    stress_epochs = int(np.sum(preds == 1))
    rest_epochs = int(np.sum(preds == 0))
    stress_pct = float(stress_epochs / n_epochs * 100.0) if n_epochs > 0 else 0.0
    mean_stress_p = float(np.mean(probs[:, 1]))

    summary = {
        "analysis_type": "Spectral-Only Participant-Calibrated Cognitive Stress Detection",
        "prediction_mode": "spectral_calibrated",
        "calibration_applied": True,
        "feature_count": 55,
        "tree_depth": 6,
        "baseline_duration_sec": round(dur_base, 2),
        "baseline_epochs": len(base_time_ranges),
        "task_duration_sec": round(dur_task, 2),
        "total_task_epochs": n_epochs,
        "stress_epochs": stress_epochs,
        "rest_epochs": rest_epochs,
        "stress_epoch_percentage": round(stress_pct, 1),
        "mean_stress_probability": round(mean_stress_p, 4),
        "overall_dominant_state": "High Cognitive Stress" if stress_pct >= 50.0 else "Relaxation Baseline (Rest)"
    }

    metadata = {
        "model_architecture": "Spectral-Only Calibrated Random Forest (100 estimators, max_depth=6, balanced class weights)",
        "training_dataset": "EPIStress Laboratory Cohort (18 adults with epilepsy)",
        "evaluated_strict_split_loso_bal_acc": "69.25% ± 10.96%",
        "reference_benchmark_comparison": "66.89% ± 11.36% (Net Improvement: +2.36 percentage points)",
        "statistical_significance": "p = 0.0425 (paired t-test vs. 66.89% reference), p = 0.0599 (Wilcoxon)",
        "channels_used": task_channels,
        "sampling_rate_hz": fs,
        "feature_count": 55,
        "power_features": len(power_features),
        "relative_features": len(rel_features),
        "ratio_features": len(ratio_features),
        "asymmetry_features": len(asym_features)
    }

    disclaimer = (
        "SCIENTIFIC NOTICE: This optimized 55-feature spectral-calibrated model isolates oscillatory neural dynamics "
        "(band powers in dB, relative powers, engagement ratios, and frontal alpha asymmetry) and prunes tree depth to 6 "
        "to eliminate DC baseline drift and reduce overfitting across epilepsy participants. It distinguishes periods of intense "
        "cognitive workload from baseline relaxation. It does NOT diagnose clinical anxiety, does NOT predict epileptic seizures, "
        "and is intended strictly as a research tool, not a clinical diagnostic system."
    )

    # Combine baseline medians for introspection
    all_base_medians = {}
    all_base_medians.update(baseline_medians_dict["power"].to_dict())
    all_base_medians.update(baseline_medians_dict["rel"].to_dict())
    all_base_medians.update(baseline_medians_dict["ratio"].to_dict())
    for af in asym_features:
        all_base_medians[af] = float(np.median(base_features_df[af]))

    return {
        "prediction_mode": "spectral_calibrated",
        "predictions_df": predictions_df,
        "features_df": calib_task_df[expected_features],
        "full_calibrated_features_df": calib_task_df,
        "raw_task_features_df": task_features_df,
        "baseline_features_df": base_features_df,
        "baseline_medians": all_base_medians,
        "summary": summary,
        "top_features": top_features_df,
        "sqi_report": {
            "task": sqi_task,
            "baseline": sqi_base
        },
        "metadata": metadata,
        "disclaimer": disclaimer,
        "calibration_applied": True
    }


def predict_stress_mode(
    task_eeg: Union[pd.DataFrame, np.ndarray, Path, str],
    baseline_eeg: Optional[Union[pd.DataFrame, np.ndarray, Path, str]] = None,
    mode: str = "auto",
    fs: float = MUSE_S_FS,
    channel_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Unified stress prediction entry point supporting Task-Only, 107-feature Baseline-Calibrated,
    and 55-feature Spectral-Calibrated modes.

    Parameters
    ----------
    task_eeg : input task recording
    baseline_eeg : optional resting baseline recording
    mode : 'auto', 'task_only', 'baseline_calibrated', or 'spectral_calibrated'
    """
    if mode == "spectral_calibrated":
        if baseline_eeg is None:
            raise ValueError(
                "Mode 'spectral_calibrated' was selected, but no baseline EEG recording was provided. "
                "Please provide a baseline recording (minimum 4.0s) or switch mode to 'task_only'."
            )
        return predict_spectral_calibrated_stress(task_eeg, baseline_eeg, fs=fs, channel_names=channel_names)
    elif mode == "baseline_calibrated":
        if baseline_eeg is None:
            raise ValueError(
                "Mode 'baseline_calibrated' was selected, but no baseline EEG recording was provided. "
                "Please provide a baseline recording (minimum 4.0s) or switch mode to 'task_only'."
            )
        return predict_calibrated_stress(task_eeg, baseline_eeg, fs=fs, channel_names=channel_names)
    elif mode == "task_only":
        res = predict_stress(task_eeg, fs=fs, channel_names=channel_names)
        res["prediction_mode"] = "task_only"
        res["calibration_applied"] = False
        return res
    elif mode == "auto":
        if baseline_eeg is not None:
            return predict_calibrated_stress(task_eeg, baseline_eeg, fs=fs, channel_names=channel_names)
        else:
            res = predict_stress(task_eeg, fs=fs, channel_names=channel_names)
            res["prediction_mode"] = "task_only"
            res["calibration_applied"] = False
            return res
    else:
        raise ValueError(
            f"Unknown prediction mode: '{mode}'. Expected 'auto', 'task_only', 'baseline_calibrated', or 'spectral_calibrated'."
        )

