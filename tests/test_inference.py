"""
Unit Tests for Standalone Inference Pipelines.
Tests model persistence, feature alignment, prediction validity,
strict rejection of invalid inputs, and cross-pipeline isolation guards.
"""

from __future__ import annotations
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.inference import (
    load_stress_pipeline,
    load_anxiety_pipeline,
    predict_stress,
    predict_anxiety,
    MUSE_S_CHANNELS,
    EMOTIV_CHANNELS,
    MUSE_S_FS,
    EMOTIV_FS
)


class TestInferenceEngine(unittest.TestCase):
    """Test suite for live inference models, input validation, and safety guards."""

    @classmethod
    def setUpClass(cls):
        cls.models_dir = PROJECT_ROOT / "models"
        cls.samples_dir = PROJECT_ROOT / "data" / "sample_recordings"

    def test_model_artifacts_load_cleanly(self):
        """Verify that saved model artifacts exist, load without error, and contain required attributes."""
        stress_pipe = load_stress_pipeline()
        self.assertIn("model", stress_pipe)
        self.assertIn("scaler", stress_pipe)
        self.assertIn("feature_names", stress_pipe)
        self.assertEqual(len(stress_pipe["feature_names"]), 107)
        self.assertEqual(stress_pipe["hardware_requirements"]["sampling_rate_hz"], 256.0)

        anx_pipe = load_anxiety_pipeline()
        self.assertIn("model", anx_pipe)
        self.assertIn("scaler", anx_pipe)
        self.assertIn("feature_names", anx_pipe)
        self.assertEqual(len(anx_pipe["feature_names"]), 345)
        self.assertEqual(anx_pipe["hardware_requirements"]["sampling_rate_hz"], 128.0)

    def test_feature_dimensions_and_ordering_alignment(self):
        """Verify that saved feature names match extracted training features exactly."""
        stress_feat_path = PROJECT_ROOT / "data" / "features" / "epistress_features.parquet"
        if stress_feat_path.exists():
            df_s = pd.read_parquet(stress_feat_path)
            meta_cols = [
                "participant_id", "session_id", "task_name", "condition_category", "target_binary",
                "epoch_id", "start_time_sec", "end_time_sec", "nasa_weighted_score", "nasa_mental_demand",
                "nasa_temporal_demand", "nasa_frustration", "likert_mental_stress", "likert_mental_effort",
                "valence_score", "arousal_score"
            ]
            expected_stress_feats = sorted([c for c in df_s.columns if c not in meta_cols])
            stress_pipe = load_stress_pipeline()
            self.assertEqual(stress_pipe["feature_names"], expected_stress_feats)

        anx_feat_path = PROJECT_ROOT / "data" / "features" / "anxiety_gad7_features.parquet"
        if anx_feat_path.exists():
            df_a = pd.read_parquet(anx_feat_path)
            meta_cols_anx = ["participant_id", "gad7_group", "target_binary", "epoch_id", "start_time_sec", "end_time_sec"]
            expected_anx_feats = sorted([c for c in df_a.columns if c not in meta_cols_anx])
            anx_pipe = load_anxiety_pipeline()
            self.assertEqual(anx_pipe["feature_names"], expected_anx_feats)

    def test_valid_stress_recording_produces_real_predictions(self):
        """Verify end-to-end stress prediction on genuine Muse S EEG sample recording."""
        sample_csv = self.samples_dir / "epistress_relaxation_sample.csv"
        self.assertTrue(sample_csv.exists(), f"Sample CSV missing: {sample_csv}")

        res = predict_stress(sample_csv, fs=256.0)
        self.assertIn("predictions_df", res)
        self.assertIn("summary", res)
        self.assertIn("top_features", res)
        self.assertIn("sqi_report", res)

        df_preds = res["predictions_df"]
        self.assertGreater(len(df_preds), 0)
        self.assertIn("predicted_label", df_preds.columns)
        self.assertIn("stress_probability", df_preds.columns)

        # Probabilities within valid [0.0, 1.0] range
        probs = df_preds["stress_probability"].values
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
        self.assertFalse(np.isnan(probs).any())

        # Top features table populated
        self.assertEqual(len(res["top_features"]), 10)

    def test_valid_anxiety_recording_produces_real_predictions(self):
        """Verify end-to-end anxiety screening on genuine Emotiv EPOC+ MAT sample recording."""
        sample_mat = self.samples_dir / "gad7_control_sample.mat"
        self.assertTrue(sample_mat.exists(), f"Sample MAT missing: {sample_mat}")

        res = predict_anxiety(sample_mat, fs=128.0)
        self.assertIn("predictions_df", res)
        self.assertIn("summary", res)
        self.assertIn("top_features", res)
        self.assertIn("disclaimer", res)

        df_preds = res["predictions_df"]
        self.assertGreater(len(df_preds), 0)
        self.assertIn("predicted_label", df_preds.columns)
        self.assertIn("anxiety_probability", df_preds.columns)

        probs = df_preds["anxiety_probability"].values
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
        self.assertFalse(np.isnan(probs).any())

        # Prominent research disclaimer present
        self.assertIn("research prototype", res["disclaimer"].lower())
        self.assertIn("non-epilepsy", res["disclaimer"].lower())

    def test_rejection_of_invalid_channel_layouts(self):
        """Verify that arrays or dataframes with wrong channel counts are strictly rejected."""
        # 2-channel array passed to 4-channel stress model
        invalid_2ch = np.random.randn(2, 2048)
        with self.assertRaises(ValueError):
            predict_stress(invalid_2ch, fs=256.0)

        # 6-channel array passed to 14-channel anxiety model
        invalid_6ch = np.random.randn(2048, 6)
        with self.assertRaises(ValueError):
            predict_anxiety(invalid_6ch, fs=128.0)

    def test_rejection_of_invalid_sampling_frequencies(self):
        """Verify that incorrect sampling rates are rejected with informative errors."""
        sample_csv = self.samples_dir / "epistress_relaxation_sample.csv"
        # Stress model requires 256 Hz; passing 128 Hz must fail
        with self.assertRaises(ValueError) as ctx:
            predict_stress(sample_csv, fs=128.0)
        self.assertIn("Incompatible sampling rate", str(ctx.exception))

        sample_mat = self.samples_dir / "gad7_control_sample.mat"
        # Anxiety model requires 128 Hz; passing 256 Hz must fail
        with self.assertRaises(ValueError) as ctx:
            predict_anxiety(sample_mat, fs=256.0)
        self.assertIn("Incompatible sampling rate", str(ctx.exception))

    def test_rejection_of_insufficient_recording_duration(self):
        """Verify recordings shorter than 4.0 seconds (1 epoch) are rejected."""
        # 500 samples at 256 Hz is ~1.95 seconds (< 1024 samples)
        short_stress = np.random.randn(4, 500)
        with self.assertRaises(ValueError) as ctx:
            predict_stress(short_stress, fs=256.0)
        self.assertIn("too short", str(ctx.exception).lower())

        # 200 samples at 128 Hz is ~1.56 seconds (< 512 samples)
        short_anx = np.random.randn(200, 14)
        with self.assertRaises(ValueError) as ctx:
            predict_anxiety(short_anx, fs=128.0)
        self.assertIn("too short", str(ctx.exception).lower())

    def test_stress_and_anxiety_inputs_cannot_be_accidentally_interchanged(self):
        """CRITICAL ISOLATION GUARD: Verify 14-channel data fails on stress model and vice versa."""
        # 14-channel data passed to 4-channel stress model
        mock_14ch = np.random.randn(2048, 14)
        with self.assertRaises(ValueError) as ctx:
            predict_stress(mock_14ch, fs=256.0)
        self.assertIn("14 channels", str(ctx.exception))

        # 4-channel data passed to 14-channel anxiety model
        mock_4ch = np.random.randn(2048, 4)
        with self.assertRaises(ValueError) as ctx:
            predict_anxiety(mock_4ch, fs=128.0)
        self.assertIn("4 channels", str(ctx.exception))

    def test_prediction_scores_bounds_and_finiteness(self):
        """Verify all outputs, scores, and confidences are strictly finite and within bounds."""
        # Create synthetic valid Muse S signal: 4.0s (1024 samples) across 4 channels
        t = np.linspace(0, 4.0, 1024)
        synth_muse = np.zeros((4, 1024))
        for i in range(4):
            synth_muse[i, :] = 10.0 * np.sin(2 * np.pi * (10.0 + i * 2) * t) + np.random.randn(1024)

        res = predict_stress(synth_muse, fs=256.0)
        preds_df = res["predictions_df"]
        self.assertEqual(len(preds_df), 1)

        p = preds_df["stress_probability"].iloc[0]
        conf = preds_df["decision_confidence"].iloc[0]
        self.assertTrue(0.0 <= p <= 1.0)
        self.assertTrue(0.0 <= conf <= 1.0)
        self.assertTrue(np.isfinite(p))
        self.assertTrue(np.isfinite(conf))


if __name__ == "__main__":
    unittest.main()
