"""
Real dataset loader for the EPIStress dataset.
Loads preprocessed 4-channel Muse S EEG signals and merges subjective
NASA-TLX, Likert mental stress/effort, valence, and arousal annotations.
"""

from __future__ import annotations
import os
import sys
import pickle
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

from src.ingestion.dataset_scanner import apply_pandas_compat_patch
from src.security.integrity import validate_path_within_root

apply_pandas_compat_patch()
logger = logging.getLogger(__name__)

# Standard channel order across all participants in EPIStress
EXPECTED_CHANNELS = ["RAW_TP9", "RAW_TP10", "RAW_AF7", "RAW_AF8"]

# Cognitive task categorization
HARD_TASKS = {"stroop_hard", "arithmetix_hard", "n_back_hard", "sudoku_hard"}
EASY_TASKS = {"stroop_easy", "arithmetix_easy", "n_back_easy", "sudoku_easy"}
BASELINE_TASKS = {"relaxation_video"}


class TaskRecording:
    """Encapsulates a single task recording for a participant."""

    def __init__(
        self,
        participant_id: str,
        session_id: str,
        task_name: str,
        condition_category: str,
        target_binary: Optional[int],
        signals: np.ndarray,
        channel_names: List[str],
        sampling_rate_hz: float,
        duration_sec: float,
        subjective_metadata: Dict[str, Any]
    ):
        self.participant_id = participant_id
        self.session_id = session_id
        self.task_name = task_name
        self.condition_category = condition_category
        self.target_binary = target_binary
        self.signals = signals  # Shape: (n_channels, n_samples)
        self.channel_names = channel_names
        self.sampling_rate_hz = sampling_rate_hz
        self.duration_sec = duration_sec
        self.subjective_metadata = subjective_metadata


class EPIStressLoader:
    """Ingests and organizes participant recordings from EPIStress."""

    def __init__(self, dataset_path: str | Path = r"C:\Users\epistress-eeg\EPIStress"):
        self.dataset_path = Path(dataset_path)
        self.exclusions_log: List[Dict[str, str]] = []

    def get_eligible_lab_participants(self) -> List[str]:
        """Return sorted list of participants with a valid Lab directory."""
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset path not found: {self.dataset_path}")

        eligible = []
        for p_dir in sorted(self.dataset_path.iterdir()):
            if p_dir.is_dir() and p_dir.name.startswith("ES"):
                if (p_dir / "Lab" / "Preprocessed").exists():
                    eligible.append(p_dir.name)
                else:
                    self.exclusions_log.append({
                        "participant": p_dir.name,
                        "session": "Lab",
                        "reason": "Missing Lab/Preprocessed directory (Situational-only participant)"
                    })
        return eligible

    def load_participant_lab_recordings(
        self,
        participant_id: str
    ) -> List[TaskRecording]:
        """
        Load all task recordings for a single laboratory participant.
        """
        apply_pandas_compat_patch()
        lab_dir = self.dataset_path / participant_id / "Lab"
        pre_dir = lab_dir / "Preprocessed"

        if not pre_dir.exists():
            logger.warning("No Preprocessed directory for participant %s", participant_id)
            return []

        # Load subjective labels if available
        task_labels_map: Dict[str, Dict[str, Any]] = {}
        tl_path = validate_path_within_root(lab_dir / "Task_Labels.csv", self.dataset_path)
        if tl_path.exists():
            try:
                df_tl = pd.read_csv(tl_path)
                for _, row in df_tl.iterrows():
                    t_name = str(row.get("Task", "")).strip()
                    task_labels_map[t_name] = {
                        "nasa_mental_demand": float(row.get("Mental Demand", np.nan)),
                        "nasa_physical_demand": float(row.get("Physical Demand", np.nan)),
                        "nasa_temporal_demand": float(row.get("Temporal Demand", np.nan)),
                        "nasa_performance": float(row.get("Performance", np.nan)),
                        "nasa_effort": float(row.get("Effort", np.nan)),
                        "nasa_frustration": float(row.get("Frustration", np.nan)),
                        "nasa_weighted_score": float(row.get("Weighted Nasa Score", np.nan)),
                        "likert_mental_stress": float(row.get("Mental stress level", np.nan)),
                        "likert_mental_effort": float(row.get("Mental effort level", np.nan)),
                        "valence_score": float(row.get("Valence Score", np.nan)),
                        "arousal_score": float(row.get("Arousal Score", np.nan))
                    }
            except Exception as e:
                logger.warning("Could not read Task_Labels.csv for %s: %s", participant_id, e)

        recordings: List[TaskRecording] = []

        for task_dir in sorted(pre_dir.iterdir()):
            if not task_dir.is_dir():
                continue

            task_name = task_dir.name
            eeg_path = task_dir / "EEG_filtered.pickle"

            if not eeg_path.exists():
                self.exclusions_log.append({
                    "participant": participant_id,
                    "task": task_name,
                    "reason": "Missing EEG_filtered.pickle"
                })
                continue

            try:
                safe_pickle = validate_path_within_root(eeg_path, self.dataset_path)
                # Legacy EPIStress dataset format uses pickled pandas DataFrames; strictly restricted
                # to files resolving inside self.dataset_path. NEVER load untrusted pickle files.
                with open(safe_pickle, "rb") as f:
                    df_eeg = pickle.load(f)

                if df_eeg.empty:
                    self.exclusions_log.append({
                        "participant": participant_id,
                        "task": task_name,
                        "reason": "Empty EEG_filtered.pickle DataFrame"
                    })
                    continue

                # Ensure expected channel order
                for ch in EXPECTED_CHANNELS:
                    if ch not in df_eeg.columns:
                        raise ValueError(f"Missing expected channel {ch} in {task_dir}")

                df_eeg = df_eeg[EXPECTED_CHANNELS]
                signals = df_eeg.values.T  # Shape: (4, n_samples)
                n_samples = signals.shape[1]
                fs = 256.0
                duration_sec = n_samples / fs

                # Determine condition category and binary stress target
                if task_name in BASELINE_TASKS:
                    condition_cat = "baseline"
                    target_bin = 0  # Rest / Low Cognitive Workload
                elif task_name in HARD_TASKS:
                    condition_cat = "hard_stress"
                    target_bin = 1  # Acute Cognitive Workload / Stress
                elif task_name in EASY_TASKS:
                    condition_cat = "easy_stress"
                    target_bin = 2  # Mild Cognitive Workload
                else:
                    condition_cat = "other"
                    target_bin = -1

                subj_meta = task_labels_map.get(task_name, {})

                rec = TaskRecording(
                    participant_id=participant_id,
                    session_id="Lab",
                    task_name=task_name,
                    condition_category=condition_cat,
                    target_binary=target_bin,
                    signals=signals,
                    channel_names=EXPECTED_CHANNELS,
                    sampling_rate_hz=fs,
                    duration_sec=duration_sec,
                    subjective_metadata=subj_meta
                )
                recordings.append(rec)

            except Exception as e:
                self.exclusions_log.append({
                    "participant": participant_id,
                    "task": task_name,
                    "reason": f"Read error: {str(e)}"
                })
                logger.error("Failed loading %s/%s: %s", participant_id, task_name, e)

        return recordings
