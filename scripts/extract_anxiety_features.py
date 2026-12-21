#!/usr/bin/env python
"""
Extract multi-domain EEG features from Mendeley GAD-7 Anxiety EEG Dataset.
Processes all 38 participants (23 Anxiety, 15 Control), segments into 4.0s epochs,
and exports features to data/features/anxiety_gad7_features.parquet and .csv.
"""

from __future__ import annotations
import sys
import logging
from pathlib import Path
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import setup_logger
from src.anxiety.loader import MendeleyAnxietyLoader
from src.anxiety.features import segment_and_extract_features


def main():
    logger = setup_logger("extract_anxiety_features")
    logger.info("=" * 70)
    logger.info("Mendeley GAD-7 Anxiety EEG Feature Extraction Pipeline")
    logger.info("=" * 70)

    # Locate extracted data directory
    extract_base = PROJECT_ROOT / "data" / "raw" / "anxiety_gad7" / "extracted"
    subdirs = list(extract_base.glob("*Wireless*"))
    data_dir = subdirs[0] if subdirs else extract_base

    loader = MendeleyAnxietyLoader(data_dir=data_dir)
    recording_files = loader.get_recording_files()

    logger.info("Found %d recording files in %s", len(recording_files), data_dir)
    if len(recording_files) == 0:
        logger.error("No .mat files found. Run scripts/download_anxiety_dataset.py first.")
        return 1

    all_dfs: list[pd.DataFrame] = []
    total_files = len(recording_files)

    for idx, f_path in enumerate(recording_files, 1):
        rec = loader.load_recording(f_path)
        p_id = rec["participant_id"]
        group = rec["gad7_group"]
        target = rec["target_binary"]

        df_part = segment_and_extract_features(
            filtered_signal=rec["filtered_signal"],
            participant_id=p_id,
            gad7_group=group,
            target_binary=target,
            channels=rec["channels"],
            fs=rec["fs"],
            epoch_duration_sec=4.0
        )
        all_dfs.append(df_part)
        logger.info(
            "[%02d/%02d] Processed %s (%s, target=%d) -> %d epochs",
            idx, total_files, p_id, group, target, len(df_part)
        )

    df_all = pd.concat(all_dfs, ignore_index=True)
    out_dir = PROJECT_ROOT / "data" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = out_dir / "anxiety_gad7_features.parquet"
    csv_path = out_dir / "anxiety_gad7_features.csv"

    df_all.to_parquet(parquet_path, index=False)
    df_all.to_csv(csv_path, index=False)

    logger.info("Feature extraction complete!")
    logger.info("Total epochs: %d across %d participants", len(df_all), df_all["participant_id"].nunique())
    logger.info("Class distribution: %s", df_all["target_binary"].value_counts().to_dict())
    logger.info("Feature table dimensions: %s", df_all.shape)
    logger.info("Saved parquet: %s", parquet_path)
    logger.info("Saved csv: %s", csv_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
