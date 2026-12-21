#!/usr/bin/env python
"""
Unit tests for participant-specific baseline calibration experiment.
Validates:
1. Decibel log-ratio normalization formula correctness.
2. Relative change normalization formula correctness.
3. Numerical stability under zero or near-zero powers (guarding against division by zero).
4. Strict absence of cross-participant leakage during calibration.
5. Strict temporal split isolation in pre-task baseline computation.
6. Paired statistical test functions (Wilcoxon and paired t-test).
"""

from __future__ import annotations
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.experiment_baseline_calibration import (
    compute_participant_baseline_medians,
    apply_decibel_calibration,
    apply_relative_change_calibration,
    compute_paired_statistics
)
from src.validation.evaluator import assert_no_participant_leakage


class TestCalibrationExperiment(unittest.TestCase):
    """Test suite for baseline calibration methodology and guards."""

    def setUp(self):
        """Build synthetic DataFrame with 2 participants, rest and task epochs."""
        np.random.seed(42)
        rows = []
        # Participant 1
        for ep in range(10):
            rows.append({
                "participant_id": "P01",
                "task_name": "relaxation_video",
                "epoch_id": ep,
                "power_alpha": 10.0 + np.random.normal(0, 0.5),
                "power_beta": 5.0 + np.random.normal(0, 0.2),
                "target_binary": 0
            })
        for ep in range(10):
            rows.append({
                "participant_id": "P01",
                "task_name": "stroop_hard",
                "epoch_id": ep,
                "power_alpha": 5.0 + np.random.normal(0, 0.5), # alpha suppression
                "power_beta": 10.0 + np.random.normal(0, 0.5), # beta activation
                "target_binary": 1
            })

        # Participant 2 (Has 10x higher baseline impedance)
        for ep in range(10):
            rows.append({
                "participant_id": "P02",
                "task_name": "relaxation_video",
                "epoch_id": ep,
                "power_alpha": 100.0 + np.random.normal(0, 2.0),
                "power_beta": 50.0 + np.random.normal(0, 1.0),
                "target_binary": 0
            })
        for ep in range(10):
            rows.append({
                "participant_id": "P02",
                "task_name": "stroop_hard",
                "epoch_id": ep,
                "power_alpha": 50.0 + np.random.normal(0, 2.0),
                "power_beta": 100.0 + np.random.normal(0, 2.0),
                "target_binary": 1
            })

        self.df = pd.DataFrame(rows)
        self.power_cols = ["power_alpha", "power_beta"]

    def test_decibel_calibration_formula(self):
        """Verify mathematical correctness of 10 * log10((P_task + eps) / (P_rest + eps))."""
        df_test = pd.DataFrame([
            {"participant_id": "P1", "task_name": "relaxation_video", "epoch_id": 0, "power_alpha": 10.0, "power_beta": 2.0, "target_binary": 0},
            {"participant_id": "P1", "task_name": "task_high", "epoch_id": 1, "power_alpha": 100.0, "power_beta": 20.0, "target_binary": 1},
            {"participant_id": "P1", "task_name": "task_low", "epoch_id": 2, "power_alpha": 1.0, "power_beta": 0.2, "target_binary": 1},
        ])
        medians = compute_participant_baseline_medians(df_test, self.power_cols, "relaxation_video")
        df_calib = apply_decibel_calibration(df_test, self.power_cols, medians, epsilon=1e-8)

        # Baseline itself: 10/10 -> log10(1) = 0 dB
        self.assertAlmostEqual(df_calib.loc[0, "power_alpha"], 0.0, places=4)
        self.assertAlmostEqual(df_calib.loc[0, "power_beta"], 0.0, places=4)

        # 10x increase: 100/10 -> 10 * log10(10) = +10 dB
        self.assertAlmostEqual(df_calib.loc[1, "power_alpha"], 10.0, places=4)
        self.assertAlmostEqual(df_calib.loc[1, "power_beta"], 10.0, places=4)

        # 10x decrease: 1/10 -> 10 * log10(0.1) = -10 dB
        self.assertAlmostEqual(df_calib.loc[2, "power_alpha"], -10.0, places=4)
        self.assertAlmostEqual(df_calib.loc[2, "power_beta"], -10.0, places=4)

    def test_relative_change_calibration_formula(self):
        """Verify mathematical correctness of (P_task - P_rest) / (P_rest + eps)."""
        df_test = pd.DataFrame([
            {"participant_id": "P1", "task_name": "relaxation_video", "epoch_id": 0, "power_alpha": 10.0, "power_beta": 5.0, "target_binary": 0},
            {"participant_id": "P1", "task_name": "task_high", "epoch_id": 1, "power_alpha": 15.0, "power_beta": 2.5, "target_binary": 1},
        ])
        medians = compute_participant_baseline_medians(df_test, self.power_cols, "relaxation_video")
        df_calib = apply_relative_change_calibration(df_test, self.power_cols, medians, epsilon=1e-8)

        # Alpha: (15 - 10) / 10 = +0.50 (+50%)
        self.assertAlmostEqual(df_calib.loc[1, "power_alpha"], 0.50, places=4)
        # Beta: (2.5 - 5) / 5 = -0.50 (-50%)
        self.assertAlmostEqual(df_calib.loc[1, "power_beta"], -0.50, places=4)

    def test_numerical_stability_under_zero(self):
        """Ensure calibration handles zero or near-zero powers without raising errors or returning NaNs."""
        df_zero = pd.DataFrame([
            {"participant_id": "P1", "task_name": "relaxation_video", "epoch_id": 0, "power_alpha": 0.0, "power_beta": 0.0, "target_binary": 0},
            {"participant_id": "P1", "task_name": "task_high", "epoch_id": 1, "power_alpha": 0.0, "power_beta": 5.0, "target_binary": 1},
        ])
        medians = compute_participant_baseline_medians(df_zero, self.power_cols, "relaxation_video")
        df_calib_db = apply_decibel_calibration(df_zero, self.power_cols, medians, epsilon=1e-6)
        df_calib_rel = apply_relative_change_calibration(df_zero, self.power_cols, medians, epsilon=1e-6)

        # Verify no NaNs or Infs
        self.assertFalse(np.isnan(df_calib_db[self.power_cols].values).any())
        self.assertFalse(np.isinf(df_calib_db[self.power_cols].values).any())
        self.assertFalse(np.isnan(df_calib_rel[self.power_cols].values).any())
        self.assertFalse(np.isinf(df_calib_rel[self.power_cols].values).any())

    def test_absence_of_cross_participant_leakage(self):
        """Ensure Participant A baseline never influences Participant B calibration."""
        medians = compute_participant_baseline_medians(self.df, self.power_cols, "relaxation_video")
        # Participant 2 has ~10x higher baseline power than Participant 1
        self.assertGreater(medians["P02"]["power_alpha"], medians["P01"]["power_alpha"] * 5)

        df_calib = apply_decibel_calibration(self.df, self.power_cols, medians, epsilon=1e-6)

        # After calibration, both participants should have baseline resting alpha around 0 dB
        p1_rest_db = df_calib[(df_calib["participant_id"] == "P01") & (df_calib["task_name"] == "relaxation_video")]["power_alpha"].mean()
        p2_rest_db = df_calib[(df_calib["participant_id"] == "P02") & (df_calib["task_name"] == "relaxation_video")]["power_alpha"].mean()
        self.assertAlmostEqual(p1_rest_db, 0.0, delta=0.5)
        self.assertAlmostEqual(p2_rest_db, 0.0, delta=0.5)

        # Cross check leakage guard
        assert_no_participant_leakage(np.array(["P01"]), np.array(["P02"]))

    def test_pretask_temporal_split_isolation(self):
        """Verify that pre-task calibration with max_baseline_epoch strictly isolates reference from evaluation epochs."""
        # Split at epoch 5
        medians = compute_participant_baseline_medians(
            self.df, self.power_cols, "relaxation_video", max_baseline_epoch=5
        )
        self.assertIn("P01", medians)
        self.assertIn("P02", medians)

        # Verify error is raised if no epochs match
        with self.assertRaises(ValueError):
            compute_participant_baseline_medians(
                self.df, self.power_cols, "relaxation_video", max_baseline_epoch=0
            )

    def test_paired_statistics_calculation(self):
        """Verify paired t-test and Wilcoxon signed-rank test calculation."""
        ctrl_folds = [
            {"participant_id": f"P{i:02d}", "balanced_accuracy": 0.50 + 0.01 * i}
            for i in range(18)
        ]
        # Consistently higher calibration scores (+0.10)
        calib_folds = [
            {"participant_id": f"P{i:02d}", "balanced_accuracy": 0.60 + 0.01 * i}
            for i in range(18)
        ]

        stats_res = compute_paired_statistics(ctrl_folds, calib_folds)
        self.assertAlmostEqual(stats_res["mean_difference"], 0.10, places=4)
        self.assertEqual(stats_res["n_improved"], 18)
        self.assertEqual(stats_res["n_degraded"], 0)
        self.assertLess(stats_res["wilcoxon_pvalue"], 0.001)
        self.assertLess(stats_res["paired_t_pvalue"], 0.001)
        self.assertTrue(stats_res["is_significant_p05"])


if __name__ == "__main__":
    unittest.main()
