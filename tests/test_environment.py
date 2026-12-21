"""
Tests for environment, dependency availability, and platform compatibility.
"""

import sys
import unittest
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class TestEnvironment(unittest.TestCase):
    """Verify runtime environment and core scientific package availability."""

    def test_python_version(self):
        """Python version should be >= 3.11."""
        self.assertGreaterEqual(sys.version_info, (3, 11))

    def test_core_dependencies(self):
        """Core scientific packages must import cleanly."""
        for mod in ["numpy", "scipy", "pandas", "sklearn", "matplotlib", "streamlit"]:
            with self.subTest(module=mod):
                m = __import__(mod)
                self.assertIsNotNone(m)

    def test_project_root_structure(self):
        """Verify essential directories exist."""
        for folder in ["configs", "data", "docs", "logs", "scripts", "src", "tests"]:
            p = PROJECT_ROOT / folder
            self.assertTrue(p.exists(), f"Required folder {folder} does not exist.")


if __name__ == "__main__":
    unittest.main()
