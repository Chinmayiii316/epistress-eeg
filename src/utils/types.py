"""
Strongly typed data contracts for the EEG pipeline.
Ensures consistent representations of raw signals, epochs, features, and evaluation metrics.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np


@dataclass
class ParticipantMetadata:
    """Metadata describing a single participant recording session."""
    participant_id: str
    session_id: str
    sampling_rate_hz: float
    channel_names: List[str]
    duration_seconds: float
    total_samples: int
    task_conditions: List[str] = field(default_factory=list)
    nasa_tlx_scores: Dict[str, float] = field(default_factory=dict)
    has_valid_signals: bool = True
    artifact_ratio: float = 0.0


@dataclass
class RawEEGRecording:
    """Container for multi-channel continuous EEG recording."""
    participant_id: str
    signals: np.ndarray  # Shape: (n_channels, n_samples)
    channel_names: List[str]
    sampling_rate_hz: float
    timestamps: Optional[np.ndarray] = None
    task_labels: Optional[np.ndarray] = None  # Shape: (n_samples,)


@dataclass
class EEGEpoch:
    """A segmented EEG epoch with boundary and condition metadata."""
    epoch_id: int
    participant_id: str
    condition_label: str
    target_class: int
    data: np.ndarray  # Shape: (n_channels, n_time_points)
    sampling_rate_hz: float
    start_time_sec: float
    end_time_sec: float
    is_clean: bool = True
    rejection_reason: Optional[str] = None


@dataclass
class FeatureRecord:
    """Tabular feature row representing one epoch."""
    epoch_id: int
    participant_id: str
    condition_label: str
    target_class: int
    features: Dict[str, float]


@dataclass
class FoldMetrics:
    """Metrics for one participant fold in LOSO or GroupKFold."""
    test_participant_id: str
    balanced_accuracy: float
    macro_f1: float
    accuracy: float
    precision_macro: float
    recall_macro: float
    confusion_matrix: np.ndarray
    sample_count: int
