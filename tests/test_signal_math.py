"""
Mathematical unit tests for EEG digital filtering, Hjorth parameters,
Welch PSD band power calculations, and Frontal Alpha Asymmetry (FAA).
"""

import unittest
import math
import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.filters import butter_bandpass_filter, apply_notch_filter, assess_signal_quality
from src.features.extractor import (
    compute_time_domain_features,
    compute_hjorth_parameters,
    compute_band_powers,
    compute_spectral_entropy,
    compute_petrosian_fractal_dimension,
    extract_epoch_features
)


class TestSignalMath(unittest.TestCase):
    """Verify digital signal processing mathematics and feature extractions."""

    def setUp(self):
        self.fs = 256.0
        self.duration = 4.0
        self.n_samples = int(self.fs * self.duration)
        self.t = np.linspace(0, self.duration, self.n_samples, endpoint=False)

    def test_butterworth_bandpass_attenuation(self):
        """Zero-phase Butterworth filter should attenuate 0.1 Hz drift and 55 Hz noise."""
        alpha_freq = 10.0  # Passband
        drift_freq = 0.1   # Stopband (low)
        noise_freq = 55.0  # Stopband (high)

        sig_alpha = 10.0 * np.sin(2 * np.pi * alpha_freq * self.t)
        sig_drift = 20.0 * np.sin(2 * np.pi * drift_freq * self.t)
        sig_noise = 15.0 * np.sin(2 * np.pi * noise_freq * self.t)
        combined = sig_alpha + sig_drift + sig_noise

        filtered = butter_bandpass_filter(combined, lowcut=0.5, highcut=45.0, fs=self.fs, order=4)

        # Output shape must match input shape exactly
        self.assertEqual(filtered.shape, combined.shape)

        # Passband alpha signal variance should be preserved, while overall amplitude is reduced
        alpha_var = np.var(sig_alpha)
        filt_var = np.var(filtered)
        self.assertAlmostEqual(filt_var, alpha_var, delta=0.25 * alpha_var)

    def test_notch_filter_attenuation(self):
        """Notch filter should substantially attenuate 50 Hz power line harmonic."""
        noise_50hz = 10.0 * np.sin(2 * np.pi * 50.0 * self.t)
        filtered_notch = apply_notch_filter(noise_50hz, freq=50.0, fs=self.fs, quality_factor=30.0)
        self.assertLess(np.var(filtered_notch), 0.1 * np.var(noise_50hz))

    def test_signal_quality_checks(self):
        """Verify detection of flatlines, saturation, and valid signals."""
        flat_signal = np.zeros(self.n_samples)
        qa_flat = assess_signal_quality(flat_signal)
        self.assertFalse(qa_flat["is_valid"])
        self.assertTrue(qa_flat["flatline"])

        saturated_signal = np.full(self.n_samples, 250.0)  # > 150 uV
        qa_sat = assess_signal_quality(saturated_signal)
        self.assertFalse(qa_sat["is_valid"])

        normal_eeg = 15.0 * np.sin(2 * np.pi * 10.0 * self.t)
        qa_norm = assess_signal_quality(normal_eeg)
        self.assertTrue(qa_norm["is_valid"])

    def test_hjorth_parameters_mathematical_properties(self):
        """Hjorth parameters on a pure sinusoidal wave y(t) = A*sin(omega*t)."""
        omega = 2 * np.pi * 10.0  # 10 Hz
        sin_wave = 10.0 * np.sin(omega * self.t)

        h_params = compute_hjorth_parameters(sin_wave)
        # For a pure sinusoid: Mobility is equal to omega (in discrete approx: ~ 2*pi*f/fs or in radians)
        self.assertGreater(h_params["hjorth_activity"], 0.0)
        self.assertGreater(h_params["hjorth_mobility"], 0.0)
        # For a pure single sinusoid, Complexity is mathematically equal to 1.0 (minimal spectral spread)
        self.assertAlmostEqual(h_params["hjorth_complexity"], 1.0, delta=0.08)

    def test_frontal_alpha_asymmetry_calculation(self):
        """FAA must be positive when right frontal alpha power exceeds left frontal alpha power."""
        # 4 channels: AF7 (idx 0), AF8 (idx 1), TP9 (idx 2), TP10 (idx 3)
        # Simulate stronger alpha in AF8 (channel 1) than AF7 (channel 0)
        epoch_data = np.zeros((4, self.n_samples))
        epoch_data[0, :] = 5.0 * np.sin(2 * np.pi * 10.0 * self.t)   # AF7 (lower alpha)
        epoch_data[1, :] = 15.0 * np.sin(2 * np.pi * 10.0 * self.t)  # AF8 (higher alpha)
        epoch_data[2, :] = 10.0 * np.sin(2 * np.pi * 10.0 * self.t)  # TP9
        epoch_data[3, :] = 10.0 * np.sin(2 * np.pi * 10.0 * self.t)  # TP10

        channels = ["AF7", "AF8", "TP9", "TP10"]
        features = extract_epoch_features(epoch_data, channels, fs=self.fs)

        self.assertIn("asymmetry_FAA_AF8_AF7", features)
        # Since AF8 power > AF7 power: ln(P_AF8) - ln(P_AF7) must be positive!
        self.assertGreater(features["asymmetry_FAA_AF8_AF7"], 0.0)


if __name__ == "__main__":
    unittest.main()
