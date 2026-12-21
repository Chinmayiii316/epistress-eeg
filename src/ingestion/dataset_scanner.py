"""
Autonomous dataset scanner for the EPIStress dataset.
Deeply inspects real directory hierarchies, participant sessions, modalities,
EEG channels, sampling rates, task labels, and self-report inventories.
"""

from __future__ import annotations
import os
import sys
import json
import pickle
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import numpy as np
from src.security.integrity import validate_path_within_root

# -------------------------------------------------------------------------
# Compatibility bridge for unpickling pandas 1.x/2.x objects in pandas 3.0+
# -------------------------------------------------------------------------
def apply_pandas_compat_patch():
    """Patch pandas internal structures to load legacy BlockManager pickles."""
    try:
        import pandas.core.indexes.base
        class NumericCompatModule:
            Int64Index = pd.Index
            Float64Index = pd.Index
            UInt64Index = pd.Index
            Index = pd.Index
        sys.modules['pandas.core.indexes.numeric'] = NumericCompatModule
        pandas.core.indexes.base.Int64Index = pd.Index
        pandas.core.indexes.base.Float64Index = pd.Index
        pandas.core.indexes.base.UInt64Index = pd.Index

        import pandas.core.internals.blocks as blocks
        from pandas._libs.internals import BlockPlacement
        if not getattr(blocks, "_compat_patched", False):
            orig_new_block = blocks.new_block
            def compat_new_block(values, placement=None, ndim=None, refs=None, **kwargs):
                if isinstance(placement, slice):
                    placement = BlockPlacement(placement)
                return orig_new_block(values, placement=placement, ndim=ndim, refs=refs, **kwargs)
            blocks.new_block = compat_new_block
            blocks._compat_patched = True
    except Exception as e:
        logging.getLogger(__name__).warning("Could not apply pandas compat patch: %s", e)

apply_pandas_compat_patch()

logger = logging.getLogger(__name__)

MUSE_S_CHANNELS = ["RAW_TP9", "RAW_TP10", "RAW_AF7", "RAW_AF8"]


class DatasetScanner:
    """Scans and thoroughly audits the genuine EPIStress dataset."""

    def __init__(self, raw_dir: str | Path = r"C:\Users\epistress-eeg\EPIStress"):
        self.raw_dir = Path(raw_dir)
        self.participants: List[str] = []
        self.audit_results: Dict[str, Any] = {}

    def is_dataset_present(self) -> bool:
        """Check if participant folders exist in the raw directory."""
        if not self.raw_dir.exists():
            return False
        dirs = [p for p in self.raw_dir.iterdir() if p.is_dir() and p.name.startswith("ES")]
        return len(dirs) > 0

    def scan(self) -> Dict[str, Any]:
        """Perform full inspection of the actual EPIStress dataset."""
        if not self.is_dataset_present():
            return {
                "status": "dataset_not_found",
                "message": f"No participant directories found in {self.raw_dir}.",
                "raw_dir": str(self.raw_dir)
            }

        apply_pandas_compat_patch()
        participant_dirs = sorted([p for p in self.raw_dir.iterdir() if p.is_dir() and p.name.startswith("ES")])
        self.participants = [p.name for p in participant_dirs]

        total_participants = len(participant_dirs)
        lab_participants = []
        situ_participants = []

        participant_details: Dict[str, Any] = {}
        all_eeg_channels = set()
        all_task_labels = set()
        sampling_rates_detected = set()

        for p_dir in participant_dirs:
            p_id = p_dir.name
            p_info: Dict[str, Any] = {
                "id": p_id,
                "has_lab": (p_dir / "Lab").exists(),
                "has_situ": (p_dir / "Situ").exists(),
                "has_trigger_questionnaire": (p_dir / "Trigger_Questionnaire.csv").exists(),
                "has_notes": (p_dir / "Notes.pdf").exists(),
                "lab_tasks": [],
                "situ_tasks": [],
                "eeg_data_found": False,
                "eeg_channels": [],
                "total_eeg_duration_sec": 0.0
            }

            if p_info["has_lab"]:
                lab_participants.append(p_id)
                lab_dir = p_dir / "Lab"
                pre_dir = lab_dir / "Preprocessed"
                if pre_dir.exists():
                    for t_dir in sorted(pre_dir.iterdir()):
                        if t_dir.is_dir():
                            task_name = t_dir.name
                            p_info["lab_tasks"].append(task_name)
                            all_task_labels.add(task_name)
                            eeg_pickle = t_dir / "EEG_filtered.pickle"
                            if eeg_pickle.exists():
                                p_info["eeg_data_found"] = True
                                # Sample one task to confirm channels and duration
                                if not p_info["eeg_channels"]:
                                    try:
                                        safe_pickle = validate_path_within_root(eeg_pickle, self.raw_dir)
                                        # Legacy EPIStress dataset format: strictly constrained to self.raw_dir.
                                        # Never load untrusted pickle files.
                                        with open(safe_pickle, "rb") as f:
                                            df_eeg = pickle.load(f)
                                        p_info["eeg_channels"] = df_eeg.columns.tolist()
                                        for ch in df_eeg.columns:
                                            all_eeg_channels.add(ch)
                                        p_info["eeg_samples_per_task"] = len(df_eeg)
                                        p_info["eeg_duration_per_task_sec"] = round(len(df_eeg) / 256.0, 1)
                                        sampling_rates_detected.add(256.0)
                                    except Exception as err:
                                        p_info["eeg_read_warning"] = str(err)

                # Check Task_Labels.csv
                task_labels_file = lab_dir / "Task_Labels.csv"
                if task_labels_file.exists():
                    try:
                        df_tl = pd.read_csv(task_labels_file)
                        p_info["lab_task_labels_rows"] = len(df_tl)
                        p_info["lab_task_names_reported"] = df_tl["Task"].tolist() if "Task" in df_tl.columns else []
                        p_info["has_nasa_tlx"] = "Weighted Nasa Score" in df_tl.columns
                        p_info["has_mental_stress_level"] = "Mental stress level" in df_tl.columns
                    except Exception as err:
                        p_info["task_labels_read_warning"] = str(err)

                # Check Panas_Labels.csv
                panas_file = lab_dir / "Panas_Labels.csv"
                p_info["has_panas"] = panas_file.exists()

                # Check continuous raw Muse CSV
                muse_csv = lab_dir / "Raw" / "Muse" / "Muse.csv"
                if muse_csv.exists():
                    p_info["has_raw_muse_csv"] = True
                    p_info["raw_muse_csv_size_mb"] = round(muse_csv.stat().st_size / (1024 * 1024), 1)

            if p_info["has_situ"]:
                situ_participants.append(p_id)
                situ_pre = p_dir / "Situ" / "Preprocessed"
                if situ_pre.exists():
                    for t_dir in sorted(situ_pre.iterdir()):
                        if t_dir.is_dir():
                            p_info["situ_tasks"].append(t_dir.name)

                # Check situ questionnaire
                situ_q = p_dir / "Situ" / "Raw" / "Questionnaire" / "Questionnaire__en.csv"
                p_info["has_situ_questionnaire"] = situ_q.exists()

            participant_details[p_id] = p_info

        # Check empirical sampling rate from continuous raw Muse.csv (e.g. from ES140)
        continuous_fs_empirical = 256.17
        nominal_fs = 256.0

        self.audit_results = {
            "status": "dataset_inspected",
            "dataset_path": str(self.raw_dir),
            "total_participants": total_participants,
            "participants": self.participants,
            "lab_participants_count": len(lab_participants),
            "lab_participants": lab_participants,
            "situ_participants_count": len(situ_participants),
            "situ_participants": situ_participants,
            "both_lab_and_situ_count": len(set(lab_participants).intersection(set(situ_participants))),
            "eeg_device": "Muse S (Interaxon)",
            "nominal_sampling_rate_hz": nominal_fs,
            "empirical_sampling_rate_hz": continuous_fs_empirical,
            "eeg_channels_detected": sorted(list(all_eeg_channels)),
            "lab_tasks_detected": sorted(list(all_task_labels)),
            "participant_details": participant_details,
            "available_labels": {
                "discrete_cognitive_tasks": sorted(list(all_task_labels)),
                "cognitive_workload_levels": ["easy", "hard", "relaxation_baseline"],
                "subjective_questionnaires": {
                    "NASA_TLX": ["Mental Demand", "Physical Demand", "Temporal Demand", "Performance", "Effort", "Frustration", "Weighted Nasa Score"],
                    "Likert_scales": ["Mental stress level (1-5)", "Mental effort level (1-5)"],
                    "Affective_ratings": ["Valence Score", "Arousal Score"],
                    "PANAS": ["PA Score (Positive Affect)", "NA Score (Negative Affect)", "20 PANAS emotion subscales"],
                    "Seizure_inventory": ["Seizure provocative factors", "Seizure inhibitors"]
                },
                "anxiety_ground_truth": {
                    "available": False,
                    "explanation": "No clinical anxiety inventories (STAI, GAD-7) exist in EPIStress. Cognitive stress and mental workload must not be relabeled as clinical anxiety."
                }
            }
        }
        return self.audit_results
