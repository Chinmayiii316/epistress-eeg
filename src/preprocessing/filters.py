"""
Zero-phase Butterworth filtering and artifact detection for EEG signals.
Uses Second-Order Sections (SOS) for high numerical stability and zero phase distortion.
"""

from __future__ import annotations
import logging
from typing import Dict, Tuple
import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt

logger = logging.getLogger(__name__)


def butter_bandpass_filter(
    data: np.ndarray,
    lowcut: float = 0.5,
    highcut: float = 45.0,
    fs: float = 256.0,
    order: int = 4
) -> np.ndarray:
    """
    Apply zero-phase Butterworth bandpass filter using Second-Order Sections (SOS).
    
    Zero-phase filtering (forward-backward filtering via sosfiltfilt) prevents phase distortion
    and maintains absolute temporal alignment of EEG oscillations.
    
    Parameters
    ----------
    data : np.ndarray
        Signal array of shape (n_channels, n_samples) or (n_samples,).
    lowcut : float
        Highpass cutoff frequency in Hz (typically 0.5 Hz to attenuate DC offset/drift).
    highcut : float
        Lowpass cutoff frequency in Hz (typically 45 Hz to suppress high-frequency noise).
    fs : float
        Sampling frequency in Hz.
    order : int
        Filter order (effective order is 2*order due to two-pass filtering).
        
    Returns
    -------
    np.ndarray
        Zero-phase filtered signal matching the input shape.
    """
    nyq = 0.5 * fs
    low = max(0.01, lowcut) / nyq
    high = min(0.99, highcut / nyq)

    if low >= high:
        raise ValueError(f"Invalid cutoff frequencies: low ({lowcut} Hz) must be less than high ({highcut} Hz).")

    sos = butter(order, [low, high], btype="bandpass", output="sos")

    # Handle multi-channel or single-channel arrays
    if data.ndim == 1:
        return sosfiltfilt(sos, data)
    elif data.ndim == 2:
        return sosfiltfilt(sos, data, axis=-1)
    else:
        raise ValueError(f"Expected 1D or 2D array, received ndim={data.ndim}")


def apply_notch_filter(
    data: np.ndarray,
    freq: float = 50.0,
    fs: float = 256.0,
    quality_factor: float = 30.0
) -> np.ndarray:
    """
    Apply zero-phase IIR notch filter to remove mains power line interference (50 Hz or 60 Hz).
    """
    nyq = 0.5 * fs
    w0 = freq / nyq
    if w0 >= 1.0 or w0 <= 0.0:
        logger.warning("Notch frequency %.1f Hz is outside Nyquist band (%.1f Hz). Skipping.", freq, nyq)
        return data

    b, a = iirnotch(w0, quality_factor)

    if data.ndim == 1:
        return filtfilt(b, a, data)
    elif data.ndim == 2:
        return filtfilt(b, a, data, axis=-1)
    else:
        raise ValueError(f"Expected 1D or 2D array, received ndim={data.ndim}")


def assess_signal_quality(
    signal: np.ndarray,
    min_amplitude_uv: float = -150.0,
    max_amplitude_uv: float = 150.0,
    flatline_std_threshold_uv: float = 0.2
) -> Dict[str, Any]:
    """
    Assess physiological signal plausibility and artifact presence.
    
    Checks:
    1. NaN or Infinite values.
    2. Flatline detection (electrode detachment or loss of contact).
    3. Extreme voltage amplitude saturation (motion or ocular artifacts exceeding threshold).
    """
    if np.isnan(signal).any() or np.isinf(signal).any():
        return {
            "is_valid": False,
            "reason": "Contains NaN or Inf values",
            "flatline": False,
            "saturation_ratio": 1.0,
            "std_uv": 0.0
        }

    std_val = float(np.std(signal))
    if std_val < flatline_std_threshold_uv:
        return {
            "is_valid": False,
            "reason": f"Signal flatlined (std {std_val:.3f} uV < {flatline_std_threshold_uv:.3f} uV)",
            "flatline": True,
            "saturation_ratio": 0.0,
            "std_uv": std_val
        }

    # Saturation / extreme amplitude artifact check
    out_of_bounds = (signal < min_amplitude_uv) | (signal > max_amplitude_uv)
    saturation_ratio = float(np.mean(out_of_bounds))

    # Reject if more than 5% of samples in the window exceed physical boundaries
    if saturation_ratio > 0.05:
        return {
            "is_valid": False,
            "reason": f"High saturation artifact ratio ({saturation_ratio:.1%})",
            "flatline": False,
            "saturation_ratio": saturation_ratio,
            "std_uv": std_val
        }

    return {
        "is_valid": True,
        "reason": "Signal passed quality checks",
        "flatline": False,
        "saturation_ratio": saturation_ratio,
        "std_uv": std_val
    }
