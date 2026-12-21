"""
Unit and integration tests for Mendeley GAD-7 Anxiety EEG Pipeline.
Tests data loading, signal preprocessing, feature extraction,
participant-wise splitting, model inference, and artifacts.
"""

from __future__ import annotations
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.anxiety.loader import MendeleyAnxietyLoader, EMOTIV_CHANNELS, SAMPLING_RATE, preprocess_anxiety_signal
from src.anxiety.features import extract_epoch_features, segment_and_extract_features
from src.validation.evaluator import assert_no_participant_leakage


class TestAnxietyPipeline(unittest.TestCase):
    """Rigorous tests for the independent anxiety screening pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.extract_base = PROJECT_ROOT / "data" / "raw" / "anxiety_gad7" / "extracted"
        subdirs = list(cls.extract_base.glob("*Wireless*")) if cls.extract_base.exists() else []
        cls.data_dir = subdirs[0] if subdirs else cls.extract_base
        cls.loader = MendeleyAnxietyLoader(data_dir=cls.data_dir)
        cls.features_parquet = PROJECT_ROOT / "data" / "features" / "anxiety_gad7_features.parquet"

    def test_anxiety_dataset_presence_and_file_count(self):
        """Verify that all 38 .mat files exist (23 Anxiety, 15 Control)."""
        files = self.loader.get_recording_files()
        self.assertEqual(len(files), 38, f"Expected 38 .mat files, found {len(files)}")
        anxiety_files = [f for f in files if f.stem.startswith("ASub")]
        control_files = [f for f in files if f.stem.startswith("ACSub")]
        self.assertEqual(len(anxiety_files), 23, "Expected 23 Anxiety participants (ASub*)")
        self.assertEqual(len(control_files), 15, "Expected 15 Control participants (ACSub*)")

    def test_anxiety_data_loader_shape_and_channels(self):
        """Verify data loader correctly parses .mat file into raw and filtered arrays."""
        files = self.loader.get_recording_files()
        rec = self.loader.load_recording(files[0])
        self.assertEqual(rec["raw_signal"].shape, (38400, 14))
        self.assertEqual(rec["filtered_signal"].shape, (38400, 14))
        self.assertEqual(rec["channels"], EMOTIV_CHANNELS)
        self.assertEqual(rec["fs"], 128.0)
        self.assertEqual(rec["duration_sec"], 300.0)
        self.assertIn(rec["target_binary"], [0, 1])

    def test_anxiety_preprocessing_and_dc_removal(self):
        """Verify zero-phase bandpass filter removes large DC offset."""
        # Synthetic signal with 4000 uV DC offset
        t = np.linspace(0, 5.0, 5 * 128)
        sig = 4000.0 + 10.0 * np.sin(2 * np.pi * 10 * t)[:, None]
        sig_14ch = np.tile(sig, (1, 14))
        filtered = preprocess_anxiety_signal(sig_14ch, fs=128.0)
        # Residual DC offset must be less than 0.2 uV (attenuation > 40,000x)
        self.assertLess(abs(float(np.mean(filtered))), 0.2)

    def test_anxiety_epoch_features_and_no_nans(self):
        """Verify feature extraction from a 4.0s epoch produces clean non-NaN metrics."""
        epoch = np.random.randn(512, 14) * 10.0
        feat = extract_epoch_features(epoch, EMOTIV_CHANNELS, fs=128.0)
        self.assertGreater(len(feat), 300, "Expected at least 300 features across 14 channels")
        for k, v in feat.items():
            self.assertFalse(np.isnan(v), f"NaN found in feature {k}")
            self.assertFalse(np.isinf(v), f"Inf found in feature {k}")

    def test_anxiety_feature_table_integrity(self):
        """Verify the extracted feature table at data/features/anxiety_gad7_features.parquet."""
        self.assertTrue(self.features_parquet.exists(), "anxiety_gad7_features.parquet must exist")
        df = pd.read_parquet(self.features_parquet)
        self.assertEqual(len(df), 2850, "Expected exactly 2,850 epochs (38 subjects * 75 epochs)")
        self.assertEqual(df["participant_id"].nunique(), 38, "Expected 38 unique participants")
        counts = df["target_binary"].value_counts().to_dict()
        self.assertEqual(counts[1], 1725, "Expected 1,725 Anxiety epochs")
        self.assertEqual(counts[0], 1125, "Expected 1,125 Control epochs")

    def test_anxiety_participant_grouped_leakage_guard(self):
        """Verify that GroupKFold cross-validation produces strictly disjoint participant sets."""
        df = pd.read_parquet(self.features_parquet)
        groups = df["participant_id"].values
        X = df.drop(columns=["participant_id", "gad7_group", "target_binary"]).values
        y = df["target_binary"].values

        gkf = GroupKFold(n_splits=5)
        for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
            train_subjs = set(groups[train_idx])
            test_subjs = set(groups[test_idx])
            # Strict assertion
            assert_no_participant_leakage(groups[train_idx], groups[test_idx])
            self.assertEqual(len(train_subjs.intersection(test_subjs)), 0)

    def test_anxiety_model_training_and_inference(self):
        """Verify model fitting and inference on unseen participant."""
        df = pd.read_parquet(self.features_parquet)
        meta_cols = ["participant_id", "gad7_group", "target_binary", "epoch_id", "start_time_sec", "end_time_sec"]
        feature_cols = [c for c in df.columns if c not in meta_cols]

        test_subj = "ACSub1"
        train_mask = df["participant_id"] != test_subj
        test_mask = df["participant_id"] == test_subj

        X_train, y_train = df.loc[train_mask, feature_cols].values, df.loc[train_mask, "target_binary"].values
        X_test, y_test = df.loc[test_mask, feature_cols].values, df.loc[test_mask, "target_binary"].values

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        clf = LogisticRegression(max_iter=500, random_state=42)
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)

        self.assertEqual(len(y_pred), len(y_test))
        self.assertTrue(set(y_pred).issubset({0, 1}))

    def test_anxiety_results_json_and_artifacts(self):
        """Verify anxiety_results.json and per-participant CSV are properly serialized."""
        json_path = PROJECT_ROOT / "reports" / "anxiety_results.json"
        csv_path = PROJECT_ROOT / "reports" / "tables" / "anxiety_per_participant_metrics.csv"
        self.assertTrue(json_path.exists(), "anxiety_results.json must exist")
        self.assertTrue(csv_path.exists(), "anxiety_per_participant_metrics.csv must exist")

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("models_summary", data)
        self.assertEqual(len(data["models_summary"]), 5)


if __name__ == "__main__":
    unittest.main()
