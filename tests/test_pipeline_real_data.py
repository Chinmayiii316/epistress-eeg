"""
Integration and validation tests for Phase 3 & 4 data loading,
segmentation, feature engineering, and participant boundary preservation.
"""

import unittest
from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

FEATURES_PATH = PROJECT_ROOT / "data" / "features" / "epistress_features.parquet"


class TestPipelineRealData(unittest.TestCase):
    """Rigorous tests on real extracted EEG features and metadata."""

    @classmethod
    def setUpClass(cls):
        """Ensure feature table is loaded."""
        if not FEATURES_PATH.exists():
            raise unittest.SkipTest("Features file not generated yet. Run scripts/extract_features.py first.")
        cls.df = pd.read_parquet(FEATURES_PATH)

    def test_data_alignment_and_timestamps(self):
        """Verify that epochs maintain contiguous, monotonic 4.0s duration without gaps."""
        for (p, t), group in self.df.groupby(["participant_id", "task_name"]):
            group = group.sort_values(by="epoch_id")
            durations = group["end_time_sec"] - group["start_time_sec"]
            for dur in durations:
                self.assertAlmostEqual(dur, 4.0, places=2, msg=f"Epoch duration mismatch in {p}/{t}")

            epoch_ids = group["epoch_id"].tolist()
            expected_ids = list(range(len(epoch_ids)))
            self.assertEqual(epoch_ids, expected_ids, f"Non-contiguous epoch IDs in {p}/{t}")

    def test_feature_value_ranges(self):
        """Verify that extracted features follow sound mathematical and physical bounds."""
        # 1. Relative band powers must be within [0.0, 1.0]
        rel_cols = [c for c in self.df.columns if "rel_power_" in c]
        for col in rel_cols:
            self.assertTrue((self.df[col] >= 0.0).all(), f"Negative relative power found in {col}")
            self.assertTrue((self.df[col] <= 1.0).all(), f"Relative power > 1.0 found in {col}")

        # 2. Sum of relative powers (0.5 - 45 Hz) relative to total Nyquist spectrum (0 - 128 Hz)
        for ch in ["RAW_AF7", "RAW_AF8", "RAW_TP9", "RAW_TP10"]:
            ch_rel = [f"{ch}_rel_power_{b}" for b in ["delta", "theta", "alpha", "beta", "gamma"]]
            ch_sum = self.df[ch_rel].sum(axis=1)
            self.assertTrue((ch_sum >= 0.50).all(), f"Sum of relative powers abnormally low for {ch}")
            self.assertTrue((ch_sum <= 1.00).all(), f"Sum of relative powers exceeds 1.0 for {ch}")

        # 3. Hjorth parameters must be strictly positive
        for ch in ["RAW_AF7", "RAW_AF8", "RAW_TP9", "RAW_TP10"]:
            self.assertTrue((self.df[f"{ch}_hjorth_activity"] > 0).all())
            self.assertTrue((self.df[f"{ch}_hjorth_mobility"] > 0).all())
            self.assertTrue((self.df[f"{ch}_hjorth_complexity"] > 0).all())

        # 4. Frontal Alpha Asymmetry (FAA) must be finite float
        self.assertIn("asymmetry_FAA_AF8_AF7", self.df.columns)
        faa_vals = self.df["asymmetry_FAA_AF8_AF7"].values
        self.assertFalse(np.isnan(faa_vals).any(), "NaN found in FAA")
        self.assertFalse(np.isinf(faa_vals).any(), "Inf found in FAA")

    def test_zero_missing_data(self):
        """Verify that clean feature rows contain zero NaNs in feature space."""
        meta_cols = [
            "participant_id", "session_id", "task_name", "condition_category", "target_binary",
            "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
            "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
            "valence_score", "arousal_score"
        ]
        feat_cols = [c for c in self.df.columns if c not in meta_cols]
        nan_total = self.df[feat_cols].isna().sum().sum()
        self.assertEqual(nan_total, 0, f"Found {nan_total} unexpected NaNs in feature matrix.")

    def test_participant_separation(self):
        """Verify that participant groupings are completely disjoint and non-overlapping."""
        participants = self.df["participant_id"].unique()
        self.assertGreaterEqual(len(participants), 2, "Expected at least 2 participants in test dataset.")

        for p in participants:
            sub_df = self.df[self.df["participant_id"] == p]
            self.assertEqual(len(sub_df["participant_id"].unique()), 1)
            targets = sub_df["target_binary"].unique()
            self.assertIn(0, targets, f"Participant {p} missing baseline condition.")
            self.assertIn(1, targets, f"Participant {p} missing hard stress condition.")

    def test_baseline_experiment_target_subset_and_counts(self):
        """Verify exact class counts and participant counts for the baseline experiment."""
        df_contrast = self.df[self.df["target_binary"].isin([0, 1])]
        self.assertEqual(len(df_contrast), 11154, "Total evaluated epochs must equal 11,154.")
        self.assertEqual(df_contrast["participant_id"].nunique(), 18, "Evaluated participants must equal 18.")
        
        counts = df_contrast["target_binary"].value_counts().to_dict()
        self.assertEqual(counts.get(0), 2686, "Class 0 (Relaxation Baseline) must equal 2,686 epochs.")
        self.assertEqual(counts.get(1), 8468, "Class 1 (High Cognitive Stress) must equal 8,468 epochs.")

    def test_feature_column_sanitation_and_no_target_leakage(self):
        """Verify that metadata, participant IDs, task names, and survey scores are excluded from features."""
        meta_cols = {
            "participant_id", "session_id", "task_name", "condition_category", "target_binary",
            "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
            "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
            "valence_score", "arousal_score"
        }
        feat_cols = [c for c in self.df.columns if c not in meta_cols]
        self.assertEqual(len(feat_cols), 107, "Feature matrix must contain exactly 107 electrophysiological features.")

        forbidden_tokens = ["participant", "subj", "id", "session", "task", "condition", "target", "label",
                            "nasa", "tlx", "score", "likert", "valence", "arousal", "time", "epoch"]
        for col in feat_cols:
            for token in forbidden_tokens:
                self.assertNotIn(token, col.lower(), f"Potential target/metadata leakage detected in feature '{col}' with token '{token}'")

    def test_saved_baseline_results_integrity(self):
        """Verify reproducibility and data integrity of saved baseline experiment results."""
        import json
        results_path = PROJECT_ROOT / "reports" / "baseline_results.json"
        csv_path = PROJECT_ROOT / "reports" / "tables" / "baseline_per_participant_metrics.csv"
        self.assertTrue(results_path.exists(), "baseline_results.json must exist.")
        self.assertTrue(csv_path.exists(), "baseline_per_participant_metrics.csv must exist.")

        with open(results_path, "r", encoding="utf-8") as f:
            res = json.load(f)
        self.assertIn("models_summary", res)
        self.assertEqual(len(res["models_summary"]), 4)

        df_per = pd.read_csv(csv_path)
        self.assertEqual(len(df_per), 72, "Per-participant CSV must have 72 rows (18 subjects * 4 models).")
        for m_name in ["dummy_stratified", "dummy_most_frequent", "logistic_regression", "random_forest"]:
            sub = df_per[df_per["model"] == m_name]
            self.assertEqual(len(sub), 18)
            self.assertEqual(sub["sample_count"].sum(), 11154)


if __name__ == "__main__":
    unittest.main()
