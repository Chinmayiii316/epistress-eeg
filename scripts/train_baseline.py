#!/usr/bin/env python
"""
EPIStress Baseline Machine Learning Experiments.
Executes participant-independent Leave-One-Subject-Out (LOSO) cross-validation
comparing DummyClassifier baselines against Logistic Regression, Linear SVM,
and Random Forest.
Saves comprehensive overall, pooled, and per-participant metrics and confusion matrices.
"""

from __future__ import annotations
import sys
import json
import argparse
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score, confusion_matrix

# Force UTF-8 on Windows stdout
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import setup_logger
from src.utils.seed import set_seed
from src.models.baselines import create_model
from src.validation.evaluator import evaluate_participant_independent_cv


def parse_args():
    parser = argparse.ArgumentParser(description="Train baseline models on extracted EPIStress features.")
    parser.add_argument(
        "--features-path",
        type=str,
        default="data/features/epistress_features.parquet",
        help="Path to feature parquet table"
    )
    parser.add_argument(
        "--cv-strategy",
        type=str,
        default="LOSO",
        choices=["LOSO", "GroupKFold"],
        help="Cross-validation strategy"
    )
    parser.add_argument(
        "--models",
        type=str,
        default="dummy_stratified,dummy_most_frequent,logistic_regression,random_forest",
        help="Comma-separated list of models to evaluate"
    )
    parser.add_argument(
        "--target-mode",
        type=str,
        default="binary_extreme",
        choices=["binary_extreme", "all_workload"],
        help="Target formulation"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    logger = setup_logger("train_baseline")
    logger.info("=" * 70)
    logger.info("EPIStress Baseline Model Evaluation Pipeline")
    logger.info("=" * 70)

    feat_path = PROJECT_ROOT / args.features_path
    if not feat_path.exists():
        logger.error("Features file not found at: %s. Run scripts/extract_features.py first.", feat_path)
        return 1

    df = pd.read_parquet(feat_path)

    if args.target_mode == "binary_extreme":
        df_target = df[df["target_binary"].isin([0, 1])].copy()
        logger.info("Target Formulation: Binary Contrast (0: Relaxation Baseline vs 1: High Cognitive Stress)")
    else:
        df_target = df.copy()
        df_target["target_binary"] = df_target["target_binary"].apply(lambda x: 0 if x == 0 else 1)
        logger.info("Target Formulation: Binary Workload (0: Relaxation Baseline vs 1: Cognitive Tasks)")

    meta_cols = [
        "participant_id", "session_id", "task_name", "condition_category", "target_binary",
        "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
        "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
        "valence_score", "arousal_score"
    ]
    feature_cols = [c for c in df_target.columns if c not in meta_cols]

    X = df_target[feature_cols]
    y = df_target["target_binary"].values.astype(int)
    groups = df_target["participant_id"].values

    counts = pd.Series(y).value_counts().to_dict()
    logger.info("Evaluated Dataset: %d samples across %d participants", len(df_target), len(np.unique(groups)))
    logger.info("Class distribution: Class 0 (Rest): %d epochs | Class 1 (Stress): %d epochs", counts.get(0, 0), counts.get(1, 0))

    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    results_summary = []
    per_participant_rows = []
    detailed_export = {}

    for m_name in model_names:
        logger.info("Evaluating model [%s] via %s...", m_name, args.cv_strategy)
        res = evaluate_participant_independent_cv(
            model_factory=lambda name=m_name: create_model(name, random_state=args.seed),
            X=X,
            y=y,
            groups=groups,
            cv_strategy=args.cv_strategy,
            random_state=args.seed
        )

        overall_cm = res["overall_confusion_matrix"]
        tn, fp, fn, tp = overall_cm.ravel()
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        pooled_bal_acc = float((spec + sens) / 2.0)

        model_summary = {
            "model": m_name,
            "cv_strategy": args.cv_strategy,
            "mean_balanced_accuracy": round(res["mean_balanced_accuracy"], 4),
            "std_balanced_accuracy": round(res["std_balanced_accuracy"], 4),
            "mean_macro_f1": round(res["mean_macro_f1"], 4),
            "std_macro_f1": round(res["std_macro_f1"], 4),
            "pooled_balanced_accuracy": round(pooled_bal_acc, 4),
            "pooled_sensitivity": round(sens, 4),
            "pooled_specificity": round(spec, 4),
            "confusion_matrix": {
                "true_negative_rest": int(tn),
                "false_positive_stress": int(fp),
                "false_negative_rest": int(fn),
                "true_positive_stress": int(tp)
            }
        }
        results_summary.append(model_summary)

        # Collect per-participant rows
        for fm in res["fold_metrics"]:
            f_cm = fm.confusion_matrix
            if f_cm.shape == (2, 2):
                f_tn, f_fp, f_fn, f_tp = f_cm.ravel()
            else:
                f_tn, f_fp, f_fn, f_tp = 0, 0, 0, 0

            f_sens = float(f_tp / (f_tp + f_fn)) if (f_tp + f_fn) > 0 else 0.0
            f_spec = float(f_tn / (f_tn + f_fp)) if (f_tn + f_fp) > 0 else 0.0

            per_participant_rows.append({
                "model": m_name,
                "participant_id": fm.test_participant_id,
                "sample_count": fm.sample_count,
                "balanced_accuracy": round(fm.balanced_accuracy, 4),
                "macro_f1": round(fm.macro_f1, 4),
                "accuracy": round(fm.accuracy, 4),
                "sensitivity_stress": round(f_sens, 4),
                "specificity_rest": round(f_spec, 4),
                "true_negatives": int(f_tn),
                "false_positives": int(f_fp),
                "false_negatives": int(f_fn),
                "true_positives": int(f_tp)
            })

    # Export Per-Participant Metrics Table
    reports_dir = PROJECT_ROOT / "reports"
    tables_dir = reports_dir / "tables"
    reports_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    df_per_part = pd.DataFrame(per_participant_rows)
    per_part_csv = tables_dir / "baseline_per_participant_metrics.csv"
    df_per_part.to_csv(per_part_csv, index=False)
    logger.info("Saved per-participant metrics table to: %s", per_part_csv)

    # Export Detailed JSON
    out_json = reports_dir / "baseline_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "models_summary": results_summary,
            "per_participant_records": per_participant_rows
        }, f, indent=2)
    logger.info("Saved detailed baseline results to: %s", out_json)

    # Print summary table
    df_display = pd.DataFrame([{
        "Model": r["model"],
        "CV Strategy": r["cv_strategy"],
        "Mean Bal Acc": f"{r['mean_balanced_accuracy']*100:.2f}% ± {r['std_balanced_accuracy']*100:.2f}%",
        "Pooled Bal Acc": f"{r['pooled_balanced_accuracy']*100:.2f}%",
        "Mean Macro-F1": f"{r['mean_macro_f1']*100:.2f}% ± {r['std_macro_f1']*100:.2f}%",
        "Sensitivity (Stress)": f"{r['pooled_sensitivity']*100:.2f}%",
        "Specificity (Rest)": f"{r['pooled_specificity']*100:.2f}%"
    } for r in results_summary])

    print("\n" + "=" * 70)
    print(" PARTICIPANT-INDEPENDENT BASELINE EVALUATION RESULTS")
    print("=" * 70)
    print(df_display.to_string(index=False))
    print("=" * 70 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
