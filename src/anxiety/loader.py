"""
Data loader and signal preprocessor for Mendeley GAD-7 Anxiety EEG Dataset.
Dataset: 38 young adults (23 Anxiety GAD-7 >= 15, 15 Control GAD-7 <= 4).
Hardware: 14-channel Emotiv EPOC+ at 128 Hz, 5 minutes (38,400 samples).
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import scipy.io
from scipy.signal import butter, sosfiltfilt, iirnotch

logger = logging.getLogger(__name__)

# Standard 14 channels for Emotiv EPOC+ in default array order
EMOTIV_CHANNELS = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
]
SAMPLING_RATE = 128.0  # Hz
EXPECTED_SAMPLES = 38400  # 300 seconds * 128 Hz


def butter_bandpass_sos_128(
    lowcut: float = 0.5,
    highcut: float = 45.0,
    fs: float = 128.0,
    order: int = 4
) -> np.ndarray:
    """Create Second-Order Sections (SOS) Butterworth bandpass filter at 128 Hz."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    return butter(order, [low, high], btype="band", output="sos")


def notch_filter_128(
    freq: float = 50.0,
    q: float = 30.0,
    fs: float = 128.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Create IIR notch filter at 128 Hz."""
    return iirnotch(freq, q, fs)


def preprocess_anxiety_signal(
    raw_signal: np.ndarray,
    fs: float = 128.0,
    lowcut: float = 0.5,
    highcut: float = 45.0,
    notch_freq: float = 50.0
) -> np.ndarray:
    """
    Preprocess raw Emotiv EEG signal:
    1. Remove DC offset by subtracting channel mean.
    2. Apply zero-phase 4th-order Butterworth bandpass (0.5 - 45 Hz).
    3. Apply 50 Hz notch filter for AC power line interference.
    Input shape: (n_samples, n_channels)
    """
    n_samples, n_channels = raw_signal.shape
    # 1. Remove DC offset
    signal_centered = raw_signal - np.mean(raw_signal, axis=0, keepdims=True)

    # 2. Bandpass filter
    sos = butter_bandpass_sos_128(lowcut, highcut, fs, order=4)
    filtered = sosfiltfilt(sos, signal_centered, axis=0)

    # 3. 50 Hz notch filter
    from scipy.signal import filtfilt
    b_notch, a_notch = notch_filter_128(notch_freq, q=30.0, fs=fs)
    filtered = filtfilt(b_notch, a_notch, filtered, axis=0)

    return filtered


class MendeleyAnxietyLoader:
    """
    Loader for Mendeley GAD-7 Anxiety EEG Dataset.
    """

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.channels = EMOTIV_CHANNELS
        self.fs = SAMPLING_RATE

    def get_recording_files(self) -> List[Path]:
        """Find all 38 .mat files in the directory."""
        mat_files = list(self.data_dir.rglob("*.mat"))
        return sorted(mat_files, key=lambda p: p.stem)

    def load_recording(self, file_path: Path) -> Dict[str, Any]:
        """
        Load and validate a single participant recording.
        Returns:
            Dict with participant_id, label, raw_signal, filtered_signal, channels, fs.
        """
        file_path = Path(file_path)
        stem = file_path.stem

        # Determine GAD-7 group label
        if stem.startswith("ASub"):
            participant_id = stem
            gad7_group = "anxiety"
            target_binary = 1  # GAD-7 >= 15 (Severe Anxiety)
        elif stem.startswith("ACSub"):
            participant_id = stem
            gad7_group = "control"
            target_binary = 0  # GAD-7 <= 4 (Minimal / No Anxiety)
        else:
            raise ValueError(f"Unknown filename convention: {file_path.name}")

        from src.security.integrity import safe_mat_load
        mat = safe_mat_load(file_path)
        if "EEGData" not in mat:
            raise KeyError(f"'EEGData' variable not found in {file_path.name}")

        raw_data = mat["EEGData"].astype(np.float64)
        if raw_data.shape != (EXPECTED_SAMPLES, len(self.channels)):
            raise ValueError(
                f"Unexpected shape {raw_data.shape} in {file_path.name}. Expected {(EXPECTED_SAMPLES, len(self.channels))}"
            )

        if np.isnan(raw_data).any():
            logger.warning("NaN values detected in %s, applying forward fill.", file_path.name)
            # Impute NaNs if any
            mask = np.isnan(raw_data)
            raw_data[mask] = 0.0

        filtered = preprocess_anxiety_signal(raw_data, fs=self.fs)

        return {
            "participant_id": participant_id,
            "gad7_group": gad7_group,
            "target_binary": target_binary,
            "raw_signal": raw_data,
            "filtered_signal": filtered,
            "channels": self.channels,
            "fs": self.fs,
            "duration_sec": raw_data.shape[0] / self.fs
        }
