import json
from pathlib import Path
import pandas as pd
import numpy as np

features_path = Path("data/features/epistress_features.parquet")
df = pd.read_parquet(features_path)

print("=== 1. DATASET EPOCH & CLASS BREAKDOWN ===")
print(f"Total extracted epochs in feature table: {len(df)}")
print(f"Total columns: {len(df.columns)}")
print("\nBreakdown by condition_category:")
print(df["condition_category"].value_counts())

print("\nBreakdown by task_name:")
print(df["task_name"].value_counts())

print("\nTarget binary distribution across all data:")
print(df["target_binary"].value_counts())

df_contrast = df[df["target_binary"].isin([0, 1])].copy()
print(f"\nFiltered evaluated subset (target_binary in [0, 1]): {len(df_contrast)} epochs")
counts_contrast = df_contrast["target_binary"].value_counts()
print(f"  Class 0 (Relaxation Baseline Rest): {counts_contrast.get(0, 0)} epochs")
print(f"  Class 1 (High Cognitive Stress):    {counts_contrast.get(1, 0)} epochs")

print(f"Number of participants in evaluated subset: {df_contrast['participant_id'].nunique()}")
participants = sorted(df_contrast["participant_id"].unique().tolist())
print(f"Participants: {participants}")

print("\n=== 2. FEATURE COLUMNS AUDIT (LEAKAGE CHECK) ===")
meta_cols = [
    "participant_id", "session_id", "task_name", "condition_category", "target_binary",
    "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
    "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
    "valence_score", "arousal_score"
]
feature_cols = [c for c in df_contrast.columns if c not in meta_cols]
print(f"Number of metadata / label columns excluded: {len(meta_cols)}")
print(f"Number of model feature columns: {len(feature_cols)}")

# Check if any sensitive words exist in feature_cols
suspicious_keywords = ["participant", "subj", "id", "session", "task", "condition", "target", "label",
                       "nasa", "tlx", "score", "likert", "valence", "arousal", "time", "epoch"]
leaked_cols = [col for col in feature_cols if any(k in col.lower() for k in suspicious_keywords)]
print(f"Potential leakage feature columns found: {leaked_cols}")

# Check data types and NaNs in feature_cols
non_float_cols = [col for col in feature_cols if not np.issubdtype(df_contrast[col].dtype, np.number)]
print(f"Non-numeric feature columns: {non_float_cols}")
nan_counts = df_contrast[feature_cols].isna().sum().sum()
inf_counts = np.isinf(df_contrast[feature_cols].values).sum()
print(f"Total NaNs in features: {nan_counts}")
print(f"Total Infs in features: {inf_counts}")

print("\n=== 3. VERIFY BASELINE_RESULTS.JSON & REPRODUCIBILITY ===")
results_path = Path("reports/baseline_results.json")
with open(results_path, "r", encoding="utf-8") as f:
    res = json.load(f)

print("Models present in results:")
for m in res["models_summary"]:
    print(f" - {m['model']}: Mean Bal Acc = {m['mean_balanced_accuracy']*100:.2f}%, Pooled Bal Acc = {m['pooled_balanced_accuracy']*100:.2f}%, Mean Macro-F1 = {m['mean_macro_f1']*100:.2f}%")
    print(f"   CM: TN={m['confusion_matrix']['true_negative_rest']}, FP={m['confusion_matrix']['false_positive_stress']}, FN={m['confusion_matrix']['false_negative_rest']}, TP={m['confusion_matrix']['true_positive_stress']}")
    tot_eval = sum(m['confusion_matrix'].values())
    print(f"   Total samples in CM: {tot_eval}")

print("\n=== 4. VERIFY PER-PARTICIPANT METRICS TABLE ===")
per_part_path = Path("reports/tables/baseline_per_participant_metrics.csv")
df_per = pd.read_csv(per_part_path)
print(f"Per-participant table rows: {len(df_per)}")
print(f"Models in per-participant table: {df_per['model'].unique().tolist()}")
print(f"Participants per model: {df_per.groupby('model')['participant_id'].nunique().to_dict()}")
print(f"Sample count sum per model: {df_per.groupby('model')['sample_count'].sum().to_dict()}")

# Verify mathematical recomputation of mean balanced accuracy and macro-f1 from per-participant rows
print("\nRecomputing mean metrics directly from fold rows:")
for model_name, grp in df_per.groupby("model"):
    recomputed_mean_bal_acc = grp["balanced_accuracy"].mean()
    recomputed_std_bal_acc = grp["balanced_accuracy"].std(ddof=0)
    recomputed_mean_macro_f1 = grp["macro_f1"].mean()
    recomputed_std_macro_f1 = grp["macro_f1"].std(ddof=0)
    print(f"{model_name:20s}: Mean Bal Acc = {recomputed_mean_bal_acc*100:.2f}% ± {recomputed_std_bal_acc*100:.2f}%, Mean Macro-F1 = {recomputed_mean_macro_f1*100:.2f}% ± {recomputed_std_macro_f1*100:.2f}%")
