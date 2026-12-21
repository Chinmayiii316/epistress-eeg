#!/usr/bin/env python
"""
Unit tests for Dual-Input Baseline-Calibrated Stress Inference Pipeline.
Validates:
1. Calibrated pipeline artifact integrity (Random Forest vs Logistic Regression).
2. Calibration mathematics (decibel log-ratio relative to resting baseline).
3. Exact feature ordering and column alignment.
4. Rejection of missing, short, or incompatible baseline recordings.
5. Numerical stability under zero or near-zero powers.
6. Prevention of accidental model cross-contamination.
7. Preservation of existing uncalibrated stress and anxiety inference.
8. Correct prediction mode selection ('task_only', 'baseline_calibrated', 'auto').
"""

from __future__ import annotations
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.inference import (
    load_stress_pipeline,
    load_calibrated_stress_pipeline,
    load_anxiety_pipeline,
    predict_stress,
    predict_calibrated_stress,
    predict_stress_mode,
    predict_anxiety,
    calibrate_features_with_baseline,
    MUSE_S_CHANNELS,
    MUSE_S_FS,
    MUSE_S_EPOCH_SAMPLES
)


class TestCalibratedInference(unittest.TestCase):
    """Test suite for calibrated dual-input stress inference engine."""

    @classmethod
    def setUpClass(cls):
        cls.models_dir = PROJECT_ROOT / "models"
        cls.samples_dir = PROJECT_ROOT / "data" / "sample_recordings"

    def test_calibrated_pipeline_artifact_integrity(self):
        """Verify that calibrated artifact exists, loads cleanly, and uses Random Forest."""
        pipe = load_calibrated_stress_pipeline()
        self.assertIn("model", pipe)
        self.assertIn("scaler", pipe)
        self.assertIn("feature_names", pipe)
        self.assertIn("power_features", pipe)

        # Must be Random Forest (not Logistic Regression)
        self.assertIsInstance(pipe["model"], RandomForestClassifier)
        self.assertEqual(len(pipe["feature_names"]), 107)
        self.assertEqual(len(pipe["power_features"]), 24)
        self.assertEqual(pipe["hardware_requirements"]["sampling_rate_hz"], 256.0)
        self.assertTrue(pipe["hardware_requirements"]["requires_baseline"])

    def test_prevention_of_accidental_use_of_old_model(self):
        """CRITICAL ISOLATION GUARD: Calibrated inference must not accidentally invoke the old Logistic Regression model."""
        calib_pipe = load_calibrated_stress_pipeline()
        orig_pipe = load_stress_pipeline()

        # Calibrated must be Random Forest, original must be Logistic Regression
        self.assertEqual(type(calib_pipe["model"]).__name__, "RandomForestClassifier")
        self.assertEqual(type(orig_pipe["model"]).__name__, "LogisticRegression")
        self.assertNotEqual(calib_pipe["model_name"], orig_pipe["model_name"])

    def test_calibration_mathematics(self):
        """Verify that task power 10x higher than baseline yields +10 dB."""
        power_cols = ["RAW_AF7_abs_power_alpha", "RAW_AF8_abs_power_beta"]
        task_df = pd.DataFrame([
            {"RAW_AF7_abs_power_alpha": 100.0, "RAW_AF8_abs_power_beta": 50.0, "other_feat": 1.23}
        ])
        base_df = pd.DataFrame([
            {"RAW_AF7_abs_power_alpha": 10.0, "RAW_AF8_abs_power_beta": 5.0, "other_feat": 4.56}
        ])

        calib_df, medians = calibrate_features_with_baseline(task_df, base_df, power_cols, epsilon=1e-8)
        # 100 / 10 = 10 -> 10 * log10(10) = 10.0 dB
        self.assertAlmostEqual(calib_df.loc[0, "RAW_AF7_abs_power_alpha"], 10.0, places=3)
        # 50 / 5 = 10 -> 10 * log10(10) = 10.0 dB
        self.assertAlmostEqual(calib_df.loc[0, "RAW_AF8_abs_power_beta"], 10.0, places=3)
        # Non-power feature remains untouched
        self.assertAlmostEqual(calib_df.loc[0, "other_feat"], 1.23, places=3)

    def test_feature_ordering_and_compatibility(self):
        """Verify that calibrated pipeline feature ordering is strictly canonical and aligned."""
        calib_pipe = load_calibrated_stress_pipeline()
        orig_pipe = load_stress_pipeline()

        # Both stress pipelines must use the exact same 107 feature names and deterministic alphabetical sorting
        self.assertEqual(calib_pipe["feature_names"], sorted(calib_pipe["feature_names"]))
        self.assertEqual(calib_pipe["feature_names"], orig_pipe["feature_names"])

    def test_rejection_of_missing_or_incompatible_baseline(self):
        """Verify strict rejection when baseline is missing, too short, or incompatible."""
        sample_task = self.samples_dir / "epistress_stress_sample.csv"

        # Missing baseline
        with self.assertRaises(ValueError) as ctx:
            predict_calibrated_stress(task_eeg=sample_task, baseline_eeg=None)
        self.assertIn("required", str(ctx.exception).lower())

        # Too short baseline (< 1024 samples)
        short_base = np.random.randn(4, 500)
        with self.assertRaises(ValueError) as ctx:
            predict_calibrated_stress(task_eeg=sample_task, baseline_eeg=short_base)
        self.assertIn("too short", str(ctx.exception).lower())

        # Incompatible channel count in baseline (14 channels)
        emotiv_base = np.random.randn(2048, 14)
        with self.assertRaises(ValueError) as ctx:
            predict_calibrated_stress(task_eeg=sample_task, baseline_eeg=emotiv_base)
        self.assertIn("14 channels", str(ctx.exception).lower())

    def test_numerical_stability_under_zero(self):
        """Ensure calibration calculation handles zero or near-zero power without NaNs or Infs."""
        power_cols = ["RAW_AF7_abs_power_alpha"]
        task_df = pd.DataFrame([{"RAW_AF7_abs_power_alpha": 0.0}])
        base_df = pd.DataFrame([{"RAW_AF7_abs_power_alpha": 0.0}])

        calib_df, medians = calibrate_features_with_baseline(task_df, base_df, power_cols, epsilon=1e-6)
        val = calib_df.loc[0, "RAW_AF7_abs_power_alpha"]
        self.assertFalse(np.isnan(val))
        self.assertFalse(np.isinf(val))

    def test_valid_dual_input_calibrated_inference(self):
        """Verify end-to-end calibrated stress inference on genuine paired sample recordings."""
        sample_task = self.samples_dir / "epistress_stress_sample.csv"
        sample_base = self.samples_dir / "epistress_relaxation_sample.csv"

        res = predict_calibrated_stress(task_eeg=sample_task, baseline_eeg=sample_base, fs=256.0)

        self.assertEqual(res["prediction_mode"], "baseline_calibrated")
        self.assertTrue(res["calibration_applied"])
        self.assertIn("predictions_df", res)
        self.assertIn("summary", res)
        self.assertIn("top_features", res)
        self.assertIn("sqi_report", res)
        self.assertIn("baseline_medians", res)

        df_preds = res["predictions_df"]
        self.assertGreater(len(df_preds), 0)
        self.assertTrue(all(p in [0, 1] for p in df_preds["predicted_class"]))
        self.assertTrue(all(0.0 <= p <= 1.0 for p in df_preds["stress_probability"]))

        # Top features table has RF Gini importance and calibrated deltas
        top_df = res["top_features"]
        self.assertEqual(len(top_df), 10)
        self.assertIn("rf_importance", top_df.columns)
        self.assertIn("calibrated_delta_db", top_df.columns)

    def test_preservation_of_existing_stress_and_anxiety_inference(self):
        """Confirm that original task-only stress and anxiety pipelines remain functional and unaffected."""
        sample_stress = self.samples_dir / "epistress_stress_sample.csv"
        sample_anx = self.samples_dir / "gad7_control_sample.mat"

        # Original task-only stress
        res_stress = predict_stress(sample_stress, fs=256.0)
        self.assertEqual(res_stress["prediction_mode"], "task_only")
        self.assertFalse(res_stress["calibration_applied"])
        self.assertIn("predictions_df", res_stress)

        # Original anxiety
        res_anx = predict_anxiety(sample_anx, fs=128.0)
        self.assertIn("predictions_df", res_anx)
        self.assertIn("anxiety_probability", res_anx["predictions_df"].columns)

    def test_correct_prediction_mode_selection(self):
        """Test dispatcher predict_stress_mode across modes ('task_only', 'baseline_calibrated', 'auto')."""
        sample_task = self.samples_dir / "epistress_stress_sample.csv"
        sample_base = self.samples_dir / "epistress_relaxation_sample.csv"

        # Explicit task_only mode
        res_to = predict_stress_mode(sample_task, mode="task_only")
        self.assertEqual(res_to["prediction_mode"], "task_only")
        self.assertFalse(res_to["calibration_applied"])

        # Explicit baseline_calibrated mode with baseline
        res_bc = predict_stress_mode(sample_task, baseline_eeg=sample_base, mode="baseline_calibrated")
        self.assertEqual(res_bc["prediction_mode"], "baseline_calibrated")
        self.assertTrue(res_bc["calibration_applied"])

        # Auto mode with baseline -> uses calibrated
        res_auto_b = predict_stress_mode(sample_task, baseline_eeg=sample_base, mode="auto")
        self.assertEqual(res_auto_b["prediction_mode"], "baseline_calibrated")

        # Auto mode without baseline -> falls back to task_only
        res_auto_nob = predict_stress_mode(sample_task, baseline_eeg=None, mode="auto")
        self.assertEqual(res_auto_nob["prediction_mode"], "task_only")


if __name__ == "__main__":
    unittest.main()
