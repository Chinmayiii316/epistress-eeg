#!/usr/bin/env python
"""
Unit tests for 55-Feature Spectral-Only Calibrated Stress Inference Pipeline.
Validates:
1. Spectral calibrated pipeline artifact integrity (Random Forest depth=6, exactly 55 features).
2. Strict feature alignment and guard against passing 107 features to 55-feature model.
3. Multi-domain spectral calibration mathematics (band power dB, relative power diff, ratio dB, asymmetry).
4. Rejection of missing, short, or incompatible baseline recordings.
5. Rejection of invalid channel layouts and sampling frequencies.
6. Numerical stability under zero or near-zero power levels.
7. End-to-end execution on verified sample recordings.
8. Preservation of all existing inference modes (uncalibrated stress, 107-feature calibrated stress, anxiety).
9. Artifact isolation guard (no overwrite of models/calibrated_stress_pipeline.joblib).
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
    load_spectral_calibrated_stress_pipeline,
    load_anxiety_pipeline,
    predict_stress,
    predict_calibrated_stress,
    predict_spectral_calibrated_stress,
    predict_stress_mode,
    predict_anxiety,
    calibrate_spectral_features_with_baseline,
    MUSE_S_CHANNELS,
    MUSE_S_FS,
    MUSE_S_EPOCH_SAMPLES
)


class TestSpectralCalibratedInference(unittest.TestCase):
    """Test suite for the 55-feature spectral-only calibrated stress prediction pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.models_dir = PROJECT_ROOT / "models"
        cls.samples_dir = PROJECT_ROOT / "data" / "sample_recordings"
        cls.stress_sample = cls.samples_dir / "epistress_stress_sample.csv"
        cls.relax_sample = cls.samples_dir / "epistress_relaxation_sample.csv"

    def test_spectral_calibrated_artifact_integrity(self):
        """Verify that spectral calibrated artifact exists, loads cleanly, and has depth=6 and 55 features."""
        pipe = load_spectral_calibrated_stress_pipeline()
        self.assertIn("model", pipe)
        self.assertIn("scaler", pipe)
        self.assertIn("feature_names", pipe)
        self.assertIn("power_features", pipe)
        self.assertIn("rel_features", pipe)
        self.assertIn("ratio_features", pipe)
        self.assertIn("asym_features", pipe)

        # Must be Random Forest with max_depth == 6
        model = pipe["model"]
        self.assertIsInstance(model, RandomForestClassifier)
        self.assertEqual(model.max_depth, 6)
        self.assertEqual(model.n_estimators, 100)

        # Strictly 55 features
        self.assertEqual(pipe["n_features"], 55)
        self.assertEqual(len(pipe["feature_names"]), 55)
        self.assertEqual(len(pipe["power_features"]), 24)
        self.assertEqual(len(pipe["rel_features"]), 20)
        self.assertEqual(len(pipe["ratio_features"]), 8)
        self.assertEqual(len(pipe["asym_features"]), 3)
        self.assertEqual(24 + 20 + 8 + 3, 55)

        # Canonical alphabetical ordering
        self.assertEqual(pipe["feature_names"], sorted(pipe["feature_names"]))
        self.assertEqual(pipe["scaler"].n_features_in_, 55)

    def test_feature_alignment_and_107_guard(self):
        """CRITICAL ISOLATION GUARD: Ensure 107 features cannot be passed to the 55-feature pipeline."""
        pipe = load_spectral_calibrated_stress_pipeline()
        scaler = pipe["scaler"]
        model = pipe["model"]

        # 107 features must raise a ValueError when passed to scaler or model
        X_107 = np.random.randn(5, 107)
        with self.assertRaises(ValueError) as ctx:
            scaler.transform(X_107)
        self.assertIn("107", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            model.predict(X_107)

        # 55 features must be accepted cleanly
        X_55 = np.random.randn(5, 55)
        X_scaled = scaler.transform(X_55)
        preds = model.predict(X_scaled)
        self.assertEqual(len(preds), 5)

    def test_spectral_calibration_mathematics(self):
        """Verify decibel log-ratio, relative power difference, and ratio calibration formulas."""
        power_cols = ["RAW_AF7_abs_power_alpha"]
        rel_cols = ["RAW_AF7_rel_power_alpha"]
        ratio_cols = ["RAW_AF7_ratio_theta_over_beta"]

        task_df = pd.DataFrame([{
            "RAW_AF7_abs_power_alpha": 100.0,
            "RAW_AF7_rel_power_alpha": 0.45,
            "RAW_AF7_ratio_theta_over_beta": 20.0,
            "asymmetry_FAA_AF8_AF7": 0.123
        }])
        base_df = pd.DataFrame([{
            "RAW_AF7_abs_power_alpha": 10.0,
            "RAW_AF7_rel_power_alpha": 0.30,
            "RAW_AF7_ratio_theta_over_beta": 2.0,
            "asymmetry_FAA_AF8_AF7": 0.100
        }])

        calib_df, medians_dict = calibrate_spectral_features_with_baseline(
            task_df, base_df, power_cols, rel_cols, ratio_cols, epsilon=1e-8
        )

        # 1. Band power in dB: 10 * log10(100 / 10) = 10.0 dB
        self.assertAlmostEqual(calib_df.loc[0, "RAW_AF7_abs_power_alpha"], 10.0, places=3)
        # 2. Relative power by difference: 0.45 - 0.30 = 0.15
        self.assertAlmostEqual(calib_df.loc[0, "RAW_AF7_rel_power_alpha"], 0.15, places=3)
        # 3. Ratio in dB: 10 * log10(20 / 2) = 10.0 dB
        self.assertAlmostEqual(calib_df.loc[0, "RAW_AF7_ratio_theta_over_beta"], 10.0, places=3)
        # 4. Asymmetry remains untouched
        self.assertAlmostEqual(calib_df.loc[0, "asymmetry_FAA_AF8_AF7"], 0.123, places=3)

    def test_numerical_stability_under_zero(self):
        """Ensure spectral calibration handles zero power gracefully without NaNs or Infs."""
        power_cols = ["RAW_AF7_abs_power_alpha"]
        rel_cols = ["RAW_AF7_rel_power_alpha"]
        ratio_cols = ["RAW_AF7_ratio_theta_over_beta"]

        task_df = pd.DataFrame([{
            "RAW_AF7_abs_power_alpha": 0.0,
            "RAW_AF7_rel_power_alpha": 0.0,
            "RAW_AF7_ratio_theta_over_beta": 0.0
        }])
        base_df = pd.DataFrame([{
            "RAW_AF7_abs_power_alpha": 0.0,
            "RAW_AF7_rel_power_alpha": 0.0,
            "RAW_AF7_ratio_theta_over_beta": 0.0
        }])

        calib_df, _ = calibrate_spectral_features_with_baseline(
            task_df, base_df, power_cols, rel_cols, ratio_cols, epsilon=1e-6
        )
        for col in power_cols + rel_cols + ratio_cols:
            val = calib_df.loc[0, col]
            self.assertFalse(np.isnan(val), f"NaN found in {col}")
            self.assertFalse(np.isinf(val), f"Inf found in {col}")

    def test_rejection_of_missing_or_short_baseline(self):
        """Verify rejection when baseline is None or duration is under 4.0s."""
        # Baseline is None
        with self.assertRaises(ValueError) as ctx:
            predict_spectral_calibrated_stress(self.stress_sample, None)
        self.assertIn("Baseline EEG recording is required", str(ctx.exception))

        # Baseline is too short (< 1024 samples)
        short_base = np.random.randn(4, 500)
        with self.assertRaises(ValueError) as ctx:
            predict_spectral_calibrated_stress(self.stress_sample, short_base)
        self.assertIn("too short", str(ctx.exception))

    def test_rejection_of_invalid_channel_layouts_or_sampling_rate(self):
        """Verify rejection of 14-channel Emotiv data or non-256 Hz sampling rate."""
        # 14 channels passed
        bad_layout = np.random.randn(14, 2048)
        with self.assertRaises(ValueError) as ctx:
            predict_spectral_calibrated_stress(bad_layout, self.relax_sample)
        self.assertIn("Muse S", str(ctx.exception))

        # Incompatible sampling rate (128 Hz)
        with self.assertRaises(ValueError) as ctx:
            predict_spectral_calibrated_stress(self.stress_sample, self.relax_sample, fs=128.0)
        self.assertIn("sampling rate", str(ctx.exception))

    def test_end_to_end_spectral_calibrated_inference_sample(self):
        """Verify complete end-to-end inference on verified sample recordings."""
        res = predict_spectral_calibrated_stress(self.stress_sample, self.relax_sample)

        self.assertEqual(res["prediction_mode"], "spectral_calibrated")
        self.assertTrue(res["calibration_applied"])

        # Check predictions DataFrame
        df_preds = res["predictions_df"]
        self.assertGreaterEqual(len(df_preds), 1)
        self.assertIn("epoch_id", df_preds.columns)
        self.assertIn("stress_probability", df_preds.columns)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in df_preds["stress_probability"]))

        # Check features DataFrame: strictly 55 columns
        df_feats = res["features_df"]
        self.assertEqual(df_feats.shape[1], 55)

        # Check top features explainability
        df_top = res["top_features"]
        self.assertEqual(len(df_top), 10)
        self.assertIn("rf_importance", df_top.columns)
        self.assertIn("calibrated_delta", df_top.columns)
        self.assertIn("domain", df_top.columns)

        # Check summary and metadata
        self.assertIn("Spectral-Only", res["summary"]["analysis_type"])
        self.assertEqual(res["metadata"]["feature_count"], 55)
        self.assertIn("69.25%", res["metadata"]["evaluated_strict_split_loso_bal_acc"])

    def test_preservation_of_all_existing_inference_modes(self):
        """CRITICAL REGRESSION GUARD: Verify all existing inference modes remain 100% functional."""
        # 1. Original task-only stress (Logistic Regression, 107 features)
        res_task_only = predict_stress(self.stress_sample)
        self.assertIn("predicted_class", res_task_only["predictions_df"].columns)
        self.assertIn("Logistic Regression", res_task_only["metadata"]["model_architecture"])

        # 2. Benchmark 107-feature calibrated stress (Random Forest depth=8)
        res_calib = predict_calibrated_stress(self.stress_sample, self.relax_sample)
        self.assertEqual(res_calib["prediction_mode"], "baseline_calibrated")
        self.assertEqual(res_calib["metadata"]["feature_count"], 107)

        # 3. Anxiety screening (14-channel Emotiv GAD-7)
        anx_sample = self.samples_dir / "gad7_severe_anxiety_sample.mat"
        if anx_sample.exists():
            res_anx = predict_anxiety(anx_sample)
            self.assertIn("anxiety_probability", res_anx["predictions_df"].columns)

        # 4. Dispatcher predict_stress_mode across all 4 modes
        res_disp_spectral = predict_stress_mode(self.stress_sample, self.relax_sample, mode="spectral_calibrated")
        self.assertEqual(res_disp_spectral["prediction_mode"], "spectral_calibrated")

        res_disp_calib = predict_stress_mode(self.stress_sample, self.relax_sample, mode="baseline_calibrated")
        self.assertEqual(res_disp_calib["prediction_mode"], "baseline_calibrated")

        res_disp_task = predict_stress_mode(self.stress_sample, mode="task_only")
        self.assertEqual(res_disp_task["prediction_mode"], "task_only")

        res_disp_auto = predict_stress_mode(self.stress_sample, self.relax_sample, mode="auto")
        self.assertEqual(res_disp_auto["prediction_mode"], "baseline_calibrated")

    def test_isolation_guard_no_overwrite(self):
        """Verify models/calibrated_stress_pipeline.joblib has NOT been overwritten or modified."""
        bench_pipe = load_calibrated_stress_pipeline()
        spectral_pipe = load_spectral_calibrated_stress_pipeline()

        # Benchmark must have 107 features and max_depth=8
        self.assertEqual(bench_pipe["n_features"], 107)
        self.assertEqual(bench_pipe["model"].max_depth, 8)

        # Candidate must have 55 features and max_depth=6
        self.assertEqual(spectral_pipe["n_features"], 55)
        self.assertEqual(spectral_pipe["model"].max_depth, 6)

        # They must be separate, distinct model objects and files
        self.assertNotEqual(bench_pipe["feature_names"], spectral_pipe["feature_names"])
        self.assertNotEqual(bench_pipe["pipeline_type"], spectral_pipe["pipeline_type"])


if __name__ == "__main__":
    unittest.main()
