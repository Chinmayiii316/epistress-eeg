"""
EEG Epoch Segmentation with Participant Boundary Protection.
Guarantees that sliding windows never cross participant or recording boundaries.
"""

from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional
import numpy as np

from src.utils.types import EEGEpoch
from src.preprocessing.filters import assess_signal_quality
from src.ingestion.loader import TaskRecording

logger = logging.getLogger(__name__)


def segment_task_recording(
    recording: TaskRecording,
    window_duration_sec: float = 4.0,
    step_duration_sec: float = 4.0,  # Default: non-overlapping
    filter_artifacts: bool = True
) -> List[Dict[str, Any]]:
    """
    Segment a TaskRecording into non-overlapping epochs with complete metadata.
    
    Guarantees strict boundary isolation: no epoch ever crosses participant or task boundaries.
    """
    signals = recording.signals
    n_channels, n_samples = signals.shape
    fs = recording.sampling_rate_hz

    window_samples = int(round(window_duration_sec * fs))
    step_samples = int(round(step_duration_sec * fs))

    epochs: List[Dict[str, Any]] = []
    epoch_idx = 0

    for start_sample in range(0, n_samples - window_samples + 1, step_samples):
        end_sample = start_sample + window_samples
        epoch_data = signals[:, start_sample:end_sample]

        start_sec = start_sample / fs
        end_sec = end_sample / fs

        is_clean = True
        rejection_reason = None

        if filter_artifacts:
            for ch_idx in range(n_channels):
                ch_name = recording.channel_names[ch_idx]
                qa = assess_signal_quality(epoch_data[ch_idx, :])
                if not qa["is_valid"]:
                    is_clean = False
                    rejection_reason = f"{ch_name}: {qa['reason']}"
                    break

        epoch_dict = {
            "epoch_id": epoch_idx,
            "participant_id": recording.participant_id,
            "session_id": recording.session_id,
            "task_name": recording.task_name,
            "condition_category": recording.condition_category,
            "target_binary": recording.target_binary,
            "start_time_sec": round(start_sec, 3),
            "end_time_sec": round(end_sec, 3),
            "sampling_rate_hz": fs,
            "is_clean": is_clean,
            "rejection_reason": rejection_reason,
            "data": epoch_data,
            "channel_names": recording.channel_names
        }

        # Merge subjective metadata
        for k, v in recording.subjective_metadata.items():
            epoch_dict[k] = v

        epochs.append(epoch_dict)
        epoch_idx += 1

    return epochs
