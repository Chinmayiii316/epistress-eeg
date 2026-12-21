"""
Tests for configuration parsing, path resolution, and logging setup.
"""

import unittest
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import PipelineConfig
from src.utils.logger import setup_logger
from src.utils.seed import set_seed


class TestConfigAndLogging(unittest.TestCase):
    """Test configuration parser and logging initialization."""

    def test_config_loading(self):
        """Verify TOML configuration loads and exposes correct keys."""
        config = PipelineConfig.load()
        self.assertEqual(config.get("project.short_name"), "epistress_eeg")
        self.assertEqual(config.get("eeg_sensors.sampling_rate_hz"), 256.0)
        self.assertEqual(config.get("eeg_sensors.channels"), ["AF7", "AF8", "TP9", "TP10"])
        self.assertFalse(config.get("scientific_boundaries.has_verified_anxiety_ground_truth"))

    def test_path_resolution(self):
        """Verify path helper properties point to valid configured directories."""
        config = PipelineConfig.load()
        raw_p = config.raw_data_path
        self.assertTrue(raw_p.exists(), f"Configured raw dataset directory does not exist: {raw_p}")
        self.assertTrue(
            str(raw_p).endswith("EPIStress") or str(raw_p).endswith("raw"),
            f"Unexpected raw path target: {raw_p}"
        )
        self.assertTrue(
            str(config.features_data_path).endswith("data\\features") or str(config.features_data_path).endswith("data/features")
        )

    def test_logger_setup(self):
        """Verify logger instantiation."""
        logger = setup_logger("test_logger")
        self.assertIsInstance(logger, logging.Logger)
        logger.info("Test log entry emitted successfully.")

    def test_seed_setting(self):
        """Verify set_seed executes without exception."""
        set_seed(42)


if __name__ == "__main__":
    unittest.main()
