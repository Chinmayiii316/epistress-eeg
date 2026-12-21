"""
Multi-domain Feature Engineering for Wearable EEG Signals.
Implements time-domain statistics, Hjorth parameters, Welch PSD band powers,
Frontal Alpha Asymmetry (FAA), and nonlinear entropy measures.
"""

from __future__ import annotations
import math
import logging
from typing import Dict, List, Tuple
import numpy as np
from scipy import stats
from scipy.signal import welch

logger = logging.getLogger(__name__)

# Standard EEG frequency bands (Hz)
EEG_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0)
}


def compute_time_domain_features(signal: np.ndarray, prefix: str = "") -> Dict[str, float]:
    """Extract time-domain statistical moments and morphological descriptors."""
    n = len(signal)
    if n == 0:
        return {}

    mean_val = float(np.mean(signal))
    std_val = float(np.std(signal))
    var_val = float(np.var(signal))
    rms_val = float(np.sqrt(np.mean(signal ** 2)))
    ptp_val = float(np.ptp(signal))

    if std_val > 1e-8:
        skew_val = float(stats.skew(signal))
        kurt_val = float(stats.kurtosis(signal))
    else:
        skew_val = 0.0
        kurt_val = 0.0

    zero_crossings = int(np.sum(np.diff(np.signbit(signal)) != 0))
    zcr = float(zero_crossings / (n - 1)) if n > 1 else 0.0

    p = f"{prefix}_" if prefix else ""
    return {
        f"{p}mean": mean_val,
        f"{p}std": std_val,
        f"{p}var": var_val,
        f"{p}rms": rms_val,
        f"{p}ptp": ptp_val,
        f"{p}skewness": skew_val,
        f"{p}kurtosis": kurt_val,
        f"{p}zero_crossing_rate": zcr
    }


def compute_hjorth_parameters(signal: np.ndarray, prefix: str = "") -> Dict[str, float]:
    """
    Compute Hjorth Activity, Mobility, and Complexity parameters.
    - Activity: Var(y(t)) = sigma_0^2 (Signal power)
    - Mobility: sqrt(Var(dy/dt) / Var(y(t))) (Mean frequency proxy)
    - Complexity: Mobility(dy/dt) / Mobility(y(t)) (Bandwidth/frequency change proxy)
    """
    p = f"{prefix}_" if prefix else ""
    var_0 = float(np.var(signal))

    if var_0 < 1e-12:
        return {
            f"{p}hjorth_activity": 0.0,
            f"{p}hjorth_mobility": 0.0,
            f"{p}hjorth_complexity": 0.0
        }

    d1 = np.diff(signal)
    var_d1 = float(np.var(d1))
    mobility = math.sqrt(var_d1 / var_0)

    d2 = np.diff(d1)
    var_d2 = float(np.var(d2))

    if var_d1 > 1e-12:
        mobility_d1 = math.sqrt(var_d2 / var_d1)
        complexity = mobility_d1 / mobility
    else:
        complexity = 0.0

    return {
        f"{p}hjorth_activity": var_0,
        f"{p}hjorth_mobility": mobility,
        f"{p}hjorth_complexity": complexity
    }


def compute_band_powers(
    signal: np.ndarray,
    fs: float = 256.0,
    bands: Dict[str, Tuple[float, float]] | None = None,
    prefix: str = ""
) -> Dict[str, float]:
    """Compute Welch Power Spectral Density (PSD), absolute and relative band powers."""
    if bands is None:
        bands = EEG_BANDS

    p = f"{prefix}_" if prefix else ""
    nperseg = min(len(signal), int(2.0 * fs))
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg, window="hann", scaling="density")

    total_power = float(np.trapezoid(psd, freqs))
    if total_power < 1e-12:
        total_power = 1e-12

    features = {f"{p}total_power": total_power}
    abs_powers = {}

    for band_name, (low, high) in bands.items():
        idx_band = np.logical_and(freqs >= low, freqs <= high)
        if np.any(idx_band):
            band_power = float(np.trapezoid(psd[idx_band], freqs[idx_band]))
        else:
            band_power = 0.0

        abs_powers[band_name] = band_power
        features[f"{p}abs_power_{band_name}"] = band_power
        features[f"{p}rel_power_{band_name}"] = band_power / total_power

    theta = abs_powers.get("theta", 0.0)
    alpha = abs_powers.get("alpha", 0.0)
    beta = abs_powers.get("beta", 0.0)

    denom_workload = alpha + theta
    features[f"{p}ratio_beta_over_alpha_theta"] = beta / denom_workload if denom_workload > 1e-12 else 0.0
    features[f"{p}ratio_theta_over_beta"] = theta / beta if beta > 1e-12 else 0.0

    return features


def compute_spectral_entropy(signal: np.ndarray, fs: float = 256.0, prefix: str = "") -> Dict[str, float]:
    """Compute normalized Spectral Entropy from Welch PSD."""
    p = f"{prefix}_" if prefix else ""
    nperseg = min(len(signal), int(2.0 * fs))
    _, psd = welch(signal, fs=fs, nperseg=nperseg, window="hann", scaling="density")

    psd_sum = np.sum(psd)
    if psd_sum < 1e-12:
        return {f"{p}spectral_entropy": 0.0}

    prob = psd / psd_sum
    prob = prob[prob > 0]
    entropy = -np.sum(prob * np.log2(prob))
    norm_entropy = float(entropy / np.log2(len(psd)))

    return {f"{p}spectral_entropy": norm_entropy}


def compute_petrosian_fractal_dimension(signal: np.ndarray, prefix: str = "") -> Dict[str, float]:
    """Compute Petrosian Fractal Dimension (PFD)."""
    p = f"{prefix}_" if prefix else ""
    n = len(signal)
    if n < 3:
        return {f"{p}pfd": 1.0}

    diff = np.diff(signal)
    n_delta = int(np.sum(diff[1:] * diff[:-1] < 0))

    denom = math.log10(n) + math.log10(n / (n + 0.4 * n_delta))
    pfd = 1.0 if denom == 0 else float(math.log10(n) / denom)

    return {f"{p}pfd": pfd}


def extract_epoch_features(
    epoch_data: np.ndarray,
    channel_names: List[str],
    fs: float = 256.0
) -> Dict[str, float]:
    """
    Extract multi-domain features across all EEG channels of an epoch.
    Calculates Frontal Alpha Asymmetry (FAA) and Temporoparietal Alpha Asymmetry (TAA).
    
    Robust to channel naming conventions ('AF8' or 'RAW_AF8').
    """
    n_channels, n_samples = epoch_data.shape
    features: Dict[str, float] = {}

    channel_alpha_powers: Dict[str, float] = {}
    channel_beta_powers: Dict[str, float] = {}

    for ch_idx, ch_name in enumerate(channel_names):
        ch_sig = epoch_data[ch_idx, :]

        # 1. Time-Domain
        t_feats = compute_time_domain_features(ch_sig, prefix=ch_name)
        features.update(t_feats)

        # 2. Hjorth Parameters
        h_feats = compute_hjorth_parameters(ch_sig, prefix=ch_name)
        features.update(h_feats)

        # 3. Welch Band Powers
        b_feats = compute_band_powers(ch_sig, fs=fs, prefix=ch_name)
        features.update(b_feats)
        
        alpha_p = b_feats.get(f"{ch_name}_abs_power_alpha", 1e-12)
        beta_p = b_feats.get(f"{ch_name}_abs_power_beta", 1e-12)
        channel_alpha_powers[ch_name] = alpha_p
        channel_beta_powers[ch_name] = beta_p

        # 4. Nonlinear & Entropy
        se_feats = compute_spectral_entropy(ch_sig, fs=fs, prefix=ch_name)
        features.update(se_feats)

        pfd_feats = compute_petrosian_fractal_dimension(ch_sig, prefix=ch_name)
        features.update(pfd_feats)

    # 5. Hemispheric Asymmetry Features
    # Normalizing channel names so both 'AF8' and 'RAW_AF8' resolve properly
    clean_alpha: Dict[str, float] = {}
    clean_beta: Dict[str, float] = {}
    for ch, val in channel_alpha_powers.items():
        clean_name = ch.replace("RAW_", "").strip()
        clean_alpha[clean_name] = val
        clean_alpha[ch] = val

    for ch, val in channel_beta_powers.items():
        clean_name = ch.replace("RAW_", "").strip()
        clean_beta[clean_name] = val
        clean_beta[ch] = val

    # Frontal Alpha Asymmetry: ln(P_AF8) - ln(P_AF7)
    if "AF8" in clean_alpha and "AF7" in clean_alpha:
        p_right = max(1e-12, clean_alpha["AF8"])
        p_left = max(1e-12, clean_alpha["AF7"])
        features["asymmetry_FAA_AF8_AF7"] = float(math.log(p_right) - math.log(p_left))

    # Temporoparietal Alpha Asymmetry: ln(P_TP10) - ln(P_TP9)
    if "TP10" in clean_alpha and "TP9" in clean_alpha:
        p_right = max(1e-12, clean_alpha["TP10"])
        p_left = max(1e-12, clean_alpha["TP9"])
        features["asymmetry_TAA_TP10_TP9"] = float(math.log(p_right) - math.log(p_left))

    # Frontal Beta Asymmetry: ln(P_AF8_beta) - ln(P_AF7_beta)
    if "AF8" in clean_beta and "AF7" in clean_beta:
        p_right = max(1e-12, clean_beta["AF8"])
        p_left = max(1e-12, clean_beta["AF7"])
        features["asymmetry_FBA_AF8_AF7"] = float(math.log(p_right) - math.log(p_left))

    return features
