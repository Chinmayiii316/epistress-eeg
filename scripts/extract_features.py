#!/usr/bin/env python
"""
EPIStress Feature Extraction Pipeline.
Ingests real preprocessed EEG recordings from EPIStress, segments into non-overlapping
4-second epochs, runs signal-quality checks, extracts multi-domain features, and exports
feature tables to Parquet and CSV.
"""

from __future__ import annotations
import sys
import os
import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd
import numpy as np

# Force UTF-8 on Windows stdout
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import PipelineConfig
from src.utils.logger import setup_logger
from src.ingestion.loader import EPIStressLoader, TaskRecording
from src.segmentation.windowing import segment_task_recording
from src.features.extractor import extract_epoch_features


def parse_args():
    parser = argparse.ArgumentParser(description="Extract features from EPIStress dataset.")
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=r"C:\Users\epistress-eeg\EPIStress",
        help="Path to EPIStress dataset root"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/features",
        help="Directory to save extracted feature tables"
    )
    parser.add_argument(
        "--subset",
        type=str,
        default=None,
        help="Comma-separated list of participant IDs to process (e.g. 'ES140,ES208')"
    )
    parser.add_argument(
        "--window-sec",
        type=float,
        default=4.0,
        help="Epoch duration in seconds (default: 4.0)"
    )
    parser.add_argument(
        "--step-sec",
        type=float,
        default=4.0,
        help="Epoch step size in seconds (default: 4.0 for non-overlapping)"
    )
    parser.add_argument(
        "--include-easy",
        action="store_true",
        help="Include easy cognitive tasks in the feature table"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    logger = setup_logger("extract_features")
    logger.info("=" * 70)
    logger.info("EPIStress Multi-Domain Feature Extraction Pipeline")
    logger.info("=" * 70)

    dataset_path = Path(args.dataset_path)
    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    loader = EPIStressLoader(dataset_path=dataset_path)
    all_eligible = loader.get_eligible_lab_participants()

    if args.subset:
        requested = [p.strip() for p in args.subset.split(",") if p.strip()]
        participants = [p for p in requested if p in all_eligible]
        logger.info("Running on requested SUBSET of %d participants: %s", len(participants), participants)
    else:
        participants = all_eligible
        logger.info("Running on FULL eligible cohort of %d participants: %s", len(participants), participants)

    total_recordings_loaded = 0
    total_epochs_generated = 0
    total_epochs_clean = 0
    total_epochs_rejected = 0
    rejection_reasons: Dict[str, int] = {}
    participant_epoch_counts: Dict[str, int] = {}

    all_rows: List[Dict[str, Any]] = []

    for p_idx, p_id in enumerate(participants, 1):
        logger.info("[%d/%d] Ingesting participant: %s", p_idx, len(participants), p_id)
        recordings = loader.load_participant_lab_recordings(p_id)
        total_recordings_loaded += len(recordings)

        p_clean_count = 0

        for rec in recordings:
            epochs = segment_task_recording(
                rec,
                window_duration_sec=args.window_sec,
                step_duration_sec=args.step_sec,
                filter_artifacts=True
            )
            total_epochs_generated += len(epochs)

            for ep in epochs:
                if not ep["is_clean"]:
                    total_epochs_rejected += 1
                    reason = ep.get("rejection_reason", "unknown")
                    rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
                    continue

                total_epochs_clean += 1
                p_clean_count += 1

                # Extract 99 multi-domain features
                feats = extract_epoch_features(
                    ep["data"],
                    channel_names=ep["channel_names"],
                    fs=ep["sampling_rate_hz"]
                )

                # Assemble complete row
                row: Dict[str, Any] = {
                    "participant_id": ep["participant_id"],
                    "session_id": ep["session_id"],
                    "task_name": ep["task_name"],
                    "condition_category": ep["condition_category"],
                    "target_binary": ep["target_binary"],
                    "epoch_id": ep["epoch_id"],
                    "start_time_sec": ep["start_time_sec"],
                    "end_time_sec": ep["end_time_sec"],
                    "nasa_weighted_score": ep.get("nasa_weighted_score", np.nan),
                    "nasa_mental_demand": ep.get("nasa_mental_demand", np.nan),
                    "nasa_temporal_demand": ep.get("nasa_temporal_demand", np.nan),
                    "nasa_frustration": ep.get("nasa_frustration", np.nan),
                    "likert_mental_stress": ep.get("likert_mental_stress", np.nan),
                    "likert_mental_effort": ep.get("likert_mental_effort", np.nan),
                    "valence_score": ep.get("valence_score", np.nan),
                    "arousal_score": ep.get("arousal_score", np.nan)
                }
                row.update(feats)
                all_rows.append(row)

        participant_epoch_counts[p_id] = p_clean_count
        logger.info("   -> %s complete: %d clean epochs extracted.", p_id, p_id_clean := p_clean_count)

    df_features = pd.DataFrame(all_rows)

    logger.info("=" * 70)
    logger.info("FEATURE EXTRACTION COMPLETE")
    logger.info("=" * 70)
    logger.info("Total recordings ingested: %d", total_recordings_loaded)
    logger.info("Total epochs segmented: %d", total_epochs_generated)
    logger.info("Clean epochs extracted: %d (%.1f%%)", total_epochs_clean, 100 * total_epochs_clean / max(1, total_epochs_generated))
    logger.info("Rejected epochs: %d (%.1f%%)", total_epochs_rejected, 100 * total_epochs_rejected / max(1, total_epochs_generated))
    logger.info("Extracted DataFrame shape: %s", df_features.shape)

    # Class distribution summary
    if "target_binary" in df_features.columns:
        counts = df_features["target_binary"].value_counts().to_dict()
        logger.info("Target distribution: 0 (Baseline Rest): %d | 1 (Hard Cognitive Stress): %d | 2 (Easy Cognitive Workload): %d",
                    counts.get(0, 0), counts.get(1, 0), counts.get(2, 0))

    # Check for NaNs in feature columns
    metadata_cols = [
        "participant_id", "session_id", "task_name", "condition_category", "target_binary",
        "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
        "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
        "valence_score", "arousal_score"
    ]
    feature_cols = [c for c in df_features.columns if c not in metadata_cols]
    nan_counts = df_features[feature_cols].isna().sum().sum()
    logger.info("Feature columns count: %d | Total feature NaNs: %d", len(feature_cols), nan_counts)

    # Export to Parquet and CSV
    parquet_path = output_dir / "epistress_features.parquet"
    csv_path = output_dir / "epistress_features.csv"

    df_features.to_parquet(parquet_path, index=False)
    df_features.to_csv(csv_path, index=False)
    logger.info("Saved features to: %s", parquet_path)
    logger.info("Saved features to: %s", csv_path)

    # Export summary report
    summary = {
        "dataset_path": str(dataset_path),
        "participants_processed": participants,
        "participant_count": len(participants),
        "total_recordings_loaded": total_recordings_loaded,
        "total_epochs_segmented": total_epochs_generated,
        "clean_epochs_extracted": total_epochs_clean,
        "rejected_epochs": total_epochs_rejected,
        "features_per_epoch": len(feature_cols),
        "total_columns": len(df_features.columns),
        "target_binary_distribution": {
            "0_relaxation_baseline": int(counts.get(0, 0)),
            "1_hard_cognitive_stress": int(counts.get(1, 0)),
            "2_easy_cognitive_stress": int(counts.get(2, 0))
        },
        "participant_epoch_counts": participant_epoch_counts,
        "rejection_reasons": rejection_reasons,
        "exclusions_logged": loader.exclusions_log,
        "parquet_path": str(parquet_path),
        "csv_path": str(csv_path)
    }

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = reports_dir / "feature_extraction_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Write markdown summary
    md_lines = [
        "# EPIStress Feature Extraction Summary Report\n",
        f"**Date**: 2026-10-25  ",
        f"**Participants Processed**: {len(participants)}  ",
        f"**Total Clean Epochs**: {total_epochs_clean}  ",
        f"**Feature Columns**: {len(feature_cols)} multi-domain features  \n",
        "## 1. Class Distribution (Target Binary: Cognitive Stress)",
        f"- **Class 0 (Relaxation Baseline)**: {counts.get(0, 0)} epochs",
        f"- **Class 1 (High Cognitive Stress - Hard Tasks)**: {counts.get(1, 0)} epochs",
        f"- **Class 2 (Mild Cognitive Workload - Easy Tasks)**: {counts.get(2, 0)} epochs\n",
        "## 2. Participant Epoch Yield",
        "| Participant | Clean Epochs Extracted |",
        "|---|---|"
    ]
    for p, c in participant_epoch_counts.items():
        md_lines.append(f"| `{p}` | {c} |")

    md_lines.extend([
        "\n## 3. Artifact Rejection Statistics",
        f"- **Total Epochs Generated**: {total_epochs_generated}",
        f"- **Clean Epochs Retained**: {total_epochs_clean} ({100 * total_epochs_clean / max(1, total_epochs_generated):.1f}%)",
        f"- **Rejected Artifact Epochs**: {total_epochs_rejected} ({100 * total_epochs_rejected / max(1, total_epochs_generated):.1f}%)\n",
        "## 4. Top Artifact Rejection Reasons:"
    ])
    for r, count in sorted(rejection_reasons.items(), key=lambda x: x[1], reverse=True)[:5]:
        md_lines.append(f"- `{r}`: {count} epochs")

    summary_md_path = reports_dir / "feature_extraction_summary.md"
    summary_md_path.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info("Summary report written to: %s", summary_md_path)

    print("\n" + "=" * 70)
    print(" >>> FEATURE EXTRACTION PIPELINE FINISHED SUCCESSFULLY <<<")
    print(f" Output Parquet: {parquet_path}")
    print(f" Clean Epochs: {total_epochs_clean} | Feature Dimensions: {len(feature_cols)}")
    print("=" * 70 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
