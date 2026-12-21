"""
Unit and Integration Tests for the Unified Stress-Anxiety EEG Intelligence Framework.
Verifies:
1. Canonical harmonized schema & cross-device unit consistency.
2. Exact Random Forest Tree-Path (Saabas) decomposition additivity.
3. Exact Linear Log-Odds attribution additivity.
4. Uncertainty & SQI reliability metric bounds.
5. Participant-level cross-domain feature analysis & FDR correction.
6. Multidimensional Stress-Anxiety Analytical Map projection.
7. End-to-end dual-model unified execution on real bundled samples.
8. Strict hardware isolation (cannot pass Muse S to Anxiety or Emotiv to Stress).
9. Combined Markdown & JSON report generation with required title & disclaimers.
10. Preservation of all 4 existing model artifacts and original inference functions.
"""

from __future__ import annotations
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.unified.schema import (
    PROJECT_TITLE,
    CANONICAL_HARMONIZED_FEATURES,
    SCALE_INVARIANT_CANONICAL_FEATURES,
    harmonize_stress_features,
    harmonize_anxiety_features,
)
from src.unified.explainability import (
    compute_rf_treepath_attributions,
    compute_lr_logodds_attributions,
    compute_uncertainty_profile,
    compute_sqi_reliability,
)
from src.unified.feature_analysis import (
    compute_cross_domain_feature_comparison,
    compute_band_region_patterns,
    compute_within_cohort_correlations,
    compute_subjective_correlations,
    compute_multidimensional_map,
    project_features_onto_map,
)
from src.unified.framework import (
    run_unified_analysis,
    load_unified_cohort_artifacts,
)
from src.unified.report_generator import (
    generate_combined_markdown_report,
    generate_combined_json_report,
)
from src.models.inference import (
    load_stress_pipeline,
    load_anxiety_pipeline,
    load_spectral_calibrated_stress_pipeline,
    predict_stress,
    predict_anxiety,
)


class TestUnifiedFramework(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample_dir = PROJECT_ROOT / "data" / "sample_recordings"
        cls.stress_sample = cls.sample_dir / "epistress_stress_sample.csv"
        cls.rest_sample = cls.sample_dir / "epistress_relaxation_sample.csv"
        cls.anx_sample = cls.sample_dir / "gad7_severe_anxiety_sample.mat"
        cls.artifacts = load_unified_cohort_artifacts(PROJECT_ROOT)
        cls.df_stress = cls.artifacts["df_stress"]
        cls.df_anxiety = cls.artifacts["df_anxiety"]

    def test_project_title_preserved(self):
        self.assertEqual(
            PROJECT_TITLE,
            "Stress and Anxiety Detection in Epilepsy Patients Using EEG-Based Emotion Analysis",
        )

    def test_preserved_production_model_artifacts_exist(self):
        for fn in [
            "stress_pipeline.joblib",
            "calibrated_stress_pipeline.joblib",
            "spectral_calibrated_stress_pipeline.joblib",
            "anxiety_pipeline.joblib",
        ]:
            self.assertTrue((PROJECT_ROOT / "models" / fn).exists(), f"Missing preserved artifact {fn}")

    def test_schema_harmonization_alignment_and_units(self):
        self.assertEqual(len(CANONICAL_HARMONIZED_FEATURES), 79)
        self.assertEqual(len(SCALE_INVARIANT_CANONICAL_FEATURES), 47)

        hs = harmonize_stress_features(self.df_stress.head(20))
        ha = harmonize_anxiety_features(self.df_anxiety.head(20))

        self.assertEqual(list(hs.columns), CANONICAL_HARMONIZED_FEATURES)
        self.assertEqual(list(ha.columns), CANONICAL_HARMONIZED_FEATURES)
        self.assertFalse(hs.isna().any().any())
        self.assertFalse(ha.isna().any().any())

        # Verify unit consistency: EPIStress linear abs_power_alpha is converted to natural log
        expected_log = np.log(np.maximum(self.df_stress["RAW_AF7_abs_power_alpha"].head(5).values, 1e-12))
        np.testing.assert_allclose(hs["Frontal_L_log_power_alpha"].head(5).values, expected_log, rtol=1e-6)

    def test_exact_rf_treepath_additivity(self):
        pipe = load_spectral_calibrated_stress_pipeline()
        rng = np.random.default_rng(42)
        X_scaled = rng.normal(0, 1, size=(5, len(pipe["feature_names"])))
        xai = compute_rf_treepath_attributions(pipe["model"], X_scaled, pipe["feature_names"], top_k=10)

        self.assertLess(xai["max_additivity_error"], 1e-10)
        rf_probs = pipe["model"].predict_proba(X_scaled)[:, 1]
        np.testing.assert_allclose(xai["mean_tree_probabilities"], rf_probs, atol=1e-10)
        self.assertEqual(len(xai["top_attributions_df"]), 10)

    def test_exact_lr_logodds_additivity(self):
        pipe = load_stress_pipeline()
        rng = np.random.default_rng(7)
        X_scaled = rng.normal(0, 1, size=(5, len(pipe["feature_names"])))
        xai = compute_lr_logodds_attributions(pipe["model"], X_scaled, pipe["feature_names"], top_k=8)

        self.assertLess(xai["max_additivity_error"], 1e-10)
        self.assertEqual(len(xai["top_attributions_df"]), 8)

    def test_uncertainty_and_sqi_bounds(self):
        probs = np.array([0.1, 0.5, 0.9, 0.45])
        ep_std = np.array([0.12, 0.28, 0.10, 0.22])
        unc = compute_uncertainty_profile(probs, ep_std)
        self.assertGreaterEqual(unc["mean_predictive_entropy_bits"], 0.0)
        self.assertLessEqual(unc["mean_predictive_entropy_bits"], 1.0)
        self.assertAlmostEqual(unc["max_predictive_entropy_bits"], 1.0, places=4)
        self.assertEqual(unc["borderline_epoch_pct"], 50.0)
        self.assertAlmostEqual(unc["mean_ensemble_disagreement_std"], float(np.mean(ep_std)), places=4)

        sqi = compute_sqi_reliability({
            "task": {"CH1": {"is_valid": True}, "CH2": {"is_valid": False, "reason": "flatline"}},
            "baseline": {"CH1": {"is_valid": True}, "CH2": {"is_valid": True}},
        })
        self.assertAlmostEqual(sqi["sqi_score"], 0.75, places=3)

    def test_cross_domain_feature_analysis_and_map(self):
        comp_df = compute_cross_domain_feature_comparison(self.df_stress, self.df_anxiety)
        self.assertEqual(len(comp_df), len(CANONICAL_HARMONIZED_FEATURES))
        self.assertTrue(((comp_df["stress_q_fdr"] >= 0.0) & (comp_df["stress_q_fdr"] <= 1.0)).all())
        self.assertTrue(((comp_df["anxiety_q_fdr"] >= 0.0) & (comp_df["anxiety_q_fdr"] <= 1.0)).all())

        band_rel = compute_band_region_patterns(self.df_stress, self.df_anxiety, metric="rel_power")
        self.assertEqual(band_rel["stress_cohens_d"].shape, (4, 5))
        self.assertEqual(band_rel["anxiety_cohens_d"].shape, (4, 5))

        cw = compute_within_cohort_correlations(self.df_stress, self.df_anxiety)
        self.assertEqual(cw["stress_spearman"].shape[0], cw["anxiety_spearman"].shape[0])

        subj_corr = compute_subjective_correlations(self.df_stress)
        self.assertIn("nasa_weighted_score", subj_corr.columns)
        self.assertIn("likert_mental_stress", subj_corr.columns)

        map_state = compute_multidimensional_map(self.df_stress, self.df_anxiety)
        self.assertGreaterEqual(map_state["construct_vector_cosine_similarity"], -1.0)
        self.assertLessEqual(map_state["construct_vector_cosine_similarity"], 1.0)
        hs = harmonize_stress_features(self.df_stress.head(5))
        proj = project_features_onto_map(hs, map_state, cohort_type="stress")
        self.assertTrue(np.isfinite(proj["stress_axis"]))
        self.assertTrue(np.isfinite(proj["anxiety_axis"]))

    def test_end_to_end_unified_dual_model_analysis(self):
        map_state = compute_multidimensional_map(self.df_stress, self.df_anxiety)
        u_res = run_unified_analysis(
            stress_eeg=self.stress_sample,
            stress_baseline_eeg=self.rest_sample,
            stress_mode="spectral_calibrated",
            anxiety_eeg=self.anx_sample,
            pairing_status="unpaired_cross_dataset_demo",
            stress_label_name=self.stress_sample.name,
            baseline_label_name=self.rest_sample.name,
            anxiety_label_name=self.anx_sample.name,
            map_state=map_state,
        )
        self.assertFalse(u_res["synthesis"]["joint_clinical_diagnosis_computed"])
        self.assertEqual(u_res["synthesis"]["mode"], "dual_separate_models")
        self.assertLess(u_res["stress"]["xai"]["max_additivity_error"], 1e-10)
        self.assertLess(u_res["anxiety"]["xai"]["max_additivity_error"], 1e-10)
        self.assertIsNotNone(u_res["stress"]["map_projection"])
        self.assertIsNotNone(u_res["anxiety"]["map_projection"])

        # Combined report generation (Markdown + valid JSON)
        comp_df = compute_cross_domain_feature_comparison(self.df_stress, self.df_anxiety)
        md = generate_combined_markdown_report(u_res, comp_df, self.artifacts.get("mtl_results"), map_state)
        self.assertIn(PROJECT_TITLE, md)
        self.assertIn("NOT been validated for detecting anxiety in epilepsy patients", md)

        js_str = generate_combined_json_report(u_res, comp_df, self.artifacts.get("mtl_results"), map_state)
        js = json.loads(js_str)
        self.assertEqual(js["project_title"], PROJECT_TITLE)
        self.assertFalse(js["live_analysis"]["synthesis"]["joint_clinical_diagnosis_computed"])

    def test_hardware_isolation_in_unified_runner(self):
        # Passing Emotiv .mat to Stress pipeline must fail
        with self.assertRaises(ValueError):
            run_unified_analysis(stress_eeg=self.anx_sample, stress_mode="task_only")
        # Passing Muse S .csv to Anxiety pipeline must fail
        with self.assertRaises(ValueError):
            run_unified_analysis(anxiety_eeg=self.stress_sample)

    def test_original_independent_inference_preserved(self):
        sr = predict_stress(self.stress_sample, fs=256.0)
        ar = predict_anxiety(self.anx_sample, fs=128.0)
        self.assertIn("predictions_df", sr)
        self.assertIn("predictions_df", ar)
        self.assertGreater(len(sr["predictions_df"]), 0)
        self.assertGreater(len(ar["predictions_df"]), 0)


if __name__ == "__main__":
    unittest.main()
