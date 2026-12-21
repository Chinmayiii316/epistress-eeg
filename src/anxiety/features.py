"""
Multi-domain EEG feature extraction for Mendeley GAD-7 Anxiety EEG Dataset.
Extracts time-domain, Hjorth, Welch PSD band powers, hemispheric asymmetry,
spectral entropy, and fractal dimension across the 14-channel Emotiv montage.
"""

from __future__ import annotations
import logging
from typing import Dict, List, Any
import numpy as np
import pandas as pd
from scipy.signal import welch

logger = logging.getLogger(__name__)

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0)
}


def compute_hjorth_parameters(x: np.ndarray) -> Dict[str, float]:
    """Hjorth activity, mobility, and complexity."""
    activity = float(np.var(x))
    if activity < 1e-12:
        return {"activity": 1e-12, "mobility": 1e-12, "complexity": 1.0}

    dx = np.diff(x)
    var_dx = float(np.var(dx))
    mobility = float(np.sqrt(max(var_dx / activity, 1e-12)))

    ddx = np.diff(dx)
    var_ddx = float(np.var(ddx))
    mobility_dx = float(np.sqrt(max(var_ddx / max(var_dx, 1e-12), 1e-12)))
    complexity = float(max(mobility_dx / max(mobility, 1e-12), 1e-12))

    return {
        "activity": activity,
        "mobility": mobility,
        "complexity": complexity
    }


def compute_spectral_entropy(psd: np.ndarray) -> float:
    """Normalized Shannon spectral entropy."""
    psd_sum = np.sum(psd)
    if psd_sum <= 1e-15:
        return 0.0
    p = psd / psd_sum
    p = p[p > 0]
    h = -np.sum(p * np.log2(p))
    max_h = np.log2(len(psd))
    return float(h / max_h) if max_h > 0 else 0.0


def compute_petrosian_fd(x: np.ndarray) -> float:
    """Petrosian Fractal Dimension."""
    n = len(x)
    if n < 4:
        return 1.0
    diff = np.diff(x)
    n_delta = np.sum(diff[1:] * diff[:-1] < 0)
    denom = np.log10(n) + np.log10(n / (n + 0.4 * n_delta + 1e-12))
    return float(np.log10(n) / denom) if denom > 0 else 1.0


def extract_epoch_features(
    epoch: np.ndarray,
    channels: List[str],
    fs: float = 128.0
) -> Dict[str, float]:
    """
    Extract multi-domain features from a single epoch (n_samples, n_channels).
    """
    features: Dict[str, float] = {}
    channel_band_powers: Dict[str, Dict[str, float]] = {}

    for ch_idx, ch in enumerate(channels):
        sig = epoch[:, ch_idx]

        # 1. Time-Domain
        mean_val = float(np.mean(sig))
        std_val = float(np.std(sig))
        rms_val = float(np.sqrt(np.mean(sig ** 2)))
        ptp_val = float(np.ptp(sig))
        zero_cross = float(np.sum(np.diff(sig > 0) != 0) / len(sig))

        features[f"{ch}_mean"] = mean_val
        features[f"{ch}_std"] = std_val
        features[f"{ch}_rms"] = rms_val
        features[f"{ch}_peak_to_peak"] = ptp_val
        features[f"{ch}_zero_crossing_rate"] = zero_cross

        # 2. Hjorth
        hjorth = compute_hjorth_parameters(sig)
        features[f"{ch}_hjorth_activity"] = hjorth["activity"]
        features[f"{ch}_hjorth_mobility"] = hjorth["mobility"]
        features[f"{ch}_hjorth_complexity"] = hjorth["complexity"]

        # 3. Welch PSD (2.0s window, 50% overlap -> nperseg = int(2.0 * fs) = 256)
        nperseg = min(int(2.0 * fs), len(sig))
        freqs, psd = welch(sig, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)

        band_powers = {}
        for b_name, (f_low, f_high) in BANDS.items():
            mask = (freqs >= f_low) & (freqs <= f_high)
            power = float(np.trapezoid(psd[mask], freqs[mask])) if mask.any() else 1e-12
            band_powers[b_name] = max(power, 1e-12)

        channel_band_powers[ch] = band_powers
        total_p = sum(band_powers.values())

        for b_name, p_val in band_powers.items():
            features[f"{ch}_abs_power_{b_name}"] = float(np.log(p_val + 1e-12))
            features[f"{ch}_rel_power_{b_name}"] = float(p_val / total_p) if total_p > 0 else 0.0

        features[f"{ch}_ratio_theta_beta"] = float(band_powers["theta"] / (band_powers["beta"] + 1e-12))
        features[f"{ch}_ratio_theta_alpha"] = float(band_powers["theta"] / (band_powers["alpha"] + 1e-12))
        features[f"{ch}_ratio_beta_over_alpha_theta"] = float(
            band_powers["beta"] / (band_powers["alpha"] + band_powers["theta"] + 1e-12)
        )
        features[f"{ch}_total_power"] = float(total_p)

        # 4. Nonlinear
        features[f"{ch}_spectral_entropy"] = compute_spectral_entropy(psd)
        features[f"{ch}_petrosian_fractal_dimension"] = compute_petrosian_fd(sig)

    # 5. Hemispheric Asymmetries (Frontal, Temporal, Parietal, Occipital)
    asymmetry_pairs = [
        ("FAA_AF4_AF3", "AF4", "AF3", "alpha"),
        ("FAA_F4_F3", "F4", "F3", "alpha"),
        ("FAA_F8_F7", "F8", "F7", "alpha"),
        ("FBA_AF4_AF3", "AF4", "AF3", "beta"),
        ("FBA_F4_F3", "F4", "F3", "beta"),
        ("FBA_F8_F7", "F8", "F7", "beta"),
        ("TAA_T8_T7", "T8", "T7", "alpha"),
        ("PAA_P8_P7", "P8", "P7", "alpha"),
        ("OAA_O2_O1", "O2", "O1", "alpha")
    ]
    for asym_name, right_ch, left_ch, band in asymmetry_pairs:
        if right_ch in channel_band_powers and left_ch in channel_band_powers:
            p_right = channel_band_powers[right_ch][band]
            p_left = channel_band_powers[left_ch][band]
            features[f"asymmetry_{asym_name}"] = float(np.log(p_right + 1e-12) - np.log(p_left + 1e-12))

    return features


def segment_and_extract_features(
    filtered_signal: np.ndarray,
    participant_id: str,
    gad7_group: str,
    target_binary: int,
    channels: List[str],
    fs: float = 128.0,
    epoch_duration_sec: float = 4.0
) -> pd.DataFrame:
    """
    Segment filtered signal into non-overlapping epochs and extract features.
    """
    epoch_samples = int(epoch_duration_sec * fs)  # 4.0 * 128 = 512 samples
    n_samples = filtered_signal.shape[0]
    n_epochs = n_samples // epoch_samples

    rows = []
    for i in range(n_epochs):
        start_idx = i * epoch_samples
        end_idx = start_idx + epoch_samples
        epoch_data = filtered_signal[start_idx:end_idx, :]

        feat_dict = extract_epoch_features(epoch_data, channels, fs=fs)
        row = {
            "participant_id": participant_id,
            "gad7_group": gad7_group,
            "target_binary": target_binary,
            "epoch_id": i,
            "start_time_sec": float(start_idx / fs),
            "end_time_sec": float(end_idx / fs)
        }
        row.update(feat_dict)
        rows.append(row)

    return pd.DataFrame(rows)
