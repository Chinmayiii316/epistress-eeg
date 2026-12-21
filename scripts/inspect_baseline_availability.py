#!/usr/bin/env python
"""
Inspect baseline availability for EPIStress and Mendeley GAD-7 datasets.
Phase 1 verification script.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

def inspect_epistress():
    feat_path = PROJECT_ROOT / "data" / "features" / "epistress_features.parquet"
    if not feat_path.exists():
        print(f"EPIStress feature table missing: {feat_path}")
        return

    df = pd.read_parquet(feat_path)
    print("=== EPIStress Dataset Inspection ===")
    print(f"Total rows in feature table: {len(df)}")
    print(f"Unique participants ({df['participant_id'].nunique()}): {sorted(df['participant_id'].unique().tolist())}")
    print(f"Unique sessions ({df['session_id'].nunique()}): {sorted(df['session_id'].unique().tolist())}")
    print(f"Unique tasks ({df['task_name'].nunique()}): {sorted(df['task_name'].unique().tolist())}")
    print("\nTask distribution across all rows:")
    print(df["task_name"].value_counts())

    print("\nTarget binary distribution:")
    print(df["target_binary"].value_counts(dropna=False))

    # Check baseline (relaxation_video) availability per participant
    print("\nPer-participant task breakdown:")
    pivot = pd.crosstab(df["participant_id"], df["task_name"])
    print(pivot)

    # Check target_binary == 0 vs 1
    df_binary = df[df["target_binary"].isin([0, 1])].copy()
    print("\nIn target_binary subset (relaxation_video = 0, cognitive tasks = 1):")
    piv_target = pd.crosstab(df_binary["participant_id"], df_binary["target_binary"])
    piv_target.columns = ["Class 0 (Rest)", "Class 1 (Stress)"]
    print(piv_target)
    print(f"Total Class 0 epochs: {piv_target['Class 0 (Rest)'].sum()}")
    print(f"Total Class 1 epochs: {piv_target['Class 1 (Stress)'].sum()}")
    print(f"Total epochs in binary classification: {len(df_binary)}")

    # Check temporal ordering within participants
    print("\nTemporal / epoch properties for relaxation_video:")
    rest_df = df_binary[df_binary["task_name"] == "relaxation_video"]
    for pid in sorted(df_binary["participant_id"].unique()):
        p_rest = rest_df[rest_df["participant_id"] == pid]
        print(f"Participant {pid}: {len(p_rest)} rest epochs (epoch_id min={p_rest['epoch_id'].min()}, max={p_rest['epoch_id'].max()}, start_time_sec min={p_rest['start_time_sec'].min():.1f}, max={p_rest['start_time_sec'].max():.1f})")

    # List absolute power features available for baseline calibration
    meta_cols = [
        "participant_id", "session_id", "task_name", "condition_category", "target_binary",
        "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
        "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
        "valence_score", "arousal_score"
    ]
    feat_cols = sorted([c for c in df.columns if c not in meta_cols])
    abs_power_cols = [c for c in feat_cols if "abs_power" in c]
    rel_power_cols = [c for c in feat_cols if "rel_power" in c]
    total_power_cols = [c for c in feat_cols if "total_power" in c]
    ratio_cols = [c for c in feat_cols if "ratio" in c]
    print(f"\nFeature breakdown (total={len(feat_cols)}):")
    print(f"  Absolute power features ({len(abs_power_cols)}): {abs_power_cols}")
    print(f"  Total power features ({len(total_power_cols)}): {total_power_cols}")
    print(f"  Relative power features ({len(rel_power_cols)}): {rel_power_cols}")
    print(f"  Ratio features ({len(ratio_cols)}): {ratio_cols}")


def inspect_mendeley():
    feat_path = PROJECT_ROOT / "data" / "features" / "anxiety_gad7_features.parquet"
    print("\n=== Mendeley GAD-7 Anxiety Dataset Inspection ===")
    if not feat_path.exists():
        print(f"Anxiety feature table missing: {feat_path}")
        return

    df_anx = pd.read_parquet(feat_path)
    print(f"Total rows in anxiety feature table: {len(df_anx)}")
    print(f"Columns: {df_anx.columns.tolist()[:10]} ...")
    subj_col = "subject_id" if "subject_id" in df_anx.columns else "participant_id"
    print(f"Unique subjects ({df_anx[subj_col].nunique()}): {sorted(df_anx[subj_col].unique().tolist())}")
    if "condition" in df_anx.columns:
        print(f"Unique conditions: {df_anx['condition'].value_counts()}")
    if "task_name" in df_anx.columns:
        print(f"Unique task_name: {df_anx['task_name'].value_counts()}")
    if "target_binary" in df_anx.columns:
        print(f"Target binary distribution:\n{df_anx['target_binary'].value_counts()}")
        piv = pd.crosstab(df_anx[subj_col], df_anx["target_binary"])
        print(f"\nPer-subject epoch distribution across binary classes:")
        print(piv.head(10))
        c0_subjs = (df_anx.groupby(subj_col)['target_binary'].first() == 0).sum()
        c1_subjs = (df_anx.groupby(subj_col)['target_binary'].first() == 1).sum()
        print(f"Class 0 (Minimal/Mild, GAD-7 < 10): {(df_anx['target_binary'] == 0).sum()} epochs across {c0_subjs} subjects")
        print(f"Class 1 (Mod/Severe, GAD-7 >= 10): {(df_anx['target_binary'] == 1).sum()} epochs across {c1_subjs} subjects")
    print("\nAre there paired baseline resting vs. task recordings in Mendeley GAD-7 dataset?")
    print("Answer: NO. The Mendeley dataset consists exclusively of resting-state recordings (eyes closed/eyes open) of 38 participants, each classified into trait anxiety severity based on clinical GAD-7 survey score.")
    print("There are no stress or cognitive tasks in this dataset. Therefore, intra-participant task-vs-baseline calibration is mathematically and methodologically impossible on this dataset.")

if __name__ == "__main__":
    inspect_epistress()
    inspect_mendeley()
