"""
Scientific Data Leakage and Validation Integrity Tests.
Verifies that participant-grouped cross-validation strictly isolates
test participants from the training fold.
"""

import unittest
import numpy as np
import pandas as pd
import sys
from pathlib import Path
from sklearn.dummy import DummyClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.validation.evaluator import (
    assert_no_participant_leakage,
    evaluate_participant_independent_cv
)


class TestLeakageGuards(unittest.TestCase):
    """Rigorous verification of cross-validation partition isolation."""

    def test_assert_no_participant_leakage_clean(self):
        """Disjoint participant groups should pass without error."""
        train_groups = np.array(["P01", "P01", "P02", "P03", "P03"])
        test_groups = np.array(["P04", "P04", "P05"])
        # Should not raise
        assert_no_participant_leakage(train_groups, test_groups)

    def test_assert_no_participant_leakage_catches_contamination(self):
        """Overlapping participant groups must raise AssertionError."""
        train_groups = np.array(["P01", "P02", "P03"])
        test_groups = np.array(["P03", "P04"])  # P03 is contaminated in both!
        with self.assertRaises(AssertionError):
            assert_no_participant_leakage(train_groups, test_groups)

    def test_participant_independent_cv_execution(self):
        """End-to-end LOSO execution on synthetic multi-subject feature matrix."""
        # 4 participants, each with 20 epochs, 5 features
        np.random.seed(42)
        n_samples_per_sub = 20
        participants = ["sub_01", "sub_02", "sub_03", "sub_04"]

        groups_list = []
        y_list = []
        data_list = []

        for p_idx, p in enumerate(participants):
            for i in range(n_samples_per_sub):
                groups_list.append(p)
                label = 1 if i % 2 == 0 else 0
                y_list.append(label)
                # Feature row with some signal
                row = np.random.normal(loc=label * 0.5, scale=1.0, size=5)
                data_list.append(row)

        X = pd.DataFrame(data_list, columns=[f"feat_{k}" for k in range(5)])
        y = np.array(y_list)
        groups = np.array(groups_list)

        results = evaluate_participant_independent_cv(
            model_factory=lambda: DummyClassifier(strategy="most_frequent"),
            X=X,
            y=y,
            groups=groups,
            cv_strategy="LOSO"
        )

        self.assertEqual(results["n_folds"], 4)
        self.assertIn("mean_balanced_accuracy", results)
        self.assertAlmostEqual(results["mean_balanced_accuracy"], 0.50, delta=0.05)


if __name__ == "__main__":
    unittest.main()
