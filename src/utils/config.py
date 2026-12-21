"""
Robust configuration loader supporting TOML (native Python 3.11+ tomllib),
JSON, and optional YAML formats with automatic path resolution and Windows UTF-8 BOM resilience.
"""

from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any, Dict

# tomllib is standard library in Python 3.11+
try:
    import tomllib
except ImportError:
    import toml as tomllib  # type: ignore

logger = logging.getLogger(__name__)


class PipelineConfig:
    """Central configuration access object."""

    def __init__(self, config_dict: Dict[str, Any], config_path: Path | None = None):
        self._config = config_dict
        self._config_path = config_path

    @classmethod
    def load(cls, config_path: str | Path | None = None) -> PipelineConfig:
        """Load configuration from TOML or JSON file."""
        if config_path is None:
            base_dir = Path(__file__).resolve().parent.parent.parent
            config_path = base_dir / "configs" / "pipeline_config.toml"
        else:
            config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found at: {config_path}")

        suffix = config_path.suffix.lower()
        if suffix == ".toml":
            with open(config_path, "rb") as f:
                raw_bytes = f.read()
                # Windows text editors often insert a UTF-8 BOM (\xef\xbb\xbf).
                # Decoding with utf-8-sig transparently strips it before parsing.
                text = raw_bytes.decode("utf-8-sig")
                data = tomllib.loads(text)
        elif suffix == ".json":
            with open(config_path, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
        elif suffix in [".yaml", ".yml"]:
            try:
                import yaml
                with open(config_path, "r", encoding="utf-8-sig") as f:
                    data = yaml.safe_load(f)
            except ImportError as err:
                raise ImportError("PyYAML is required to parse .yaml files. Install pyyaml or use .toml.") from err
        else:
            raise ValueError(f"Unsupported configuration file format: {suffix}")

        return cls(data, config_path)

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve top-level key or nested dot-separated key."""
        parts = key.split(".")
        current = self._config
        for p in parts:
            if isinstance(current, dict) and p in current:
                current = current[p]
            else:
                return default
        return current

    def __getitem__(self, item: str) -> Any:
        return self._config[item]

    def __contains__(self, item: str) -> bool:
        return item in self._config

    @property
    def raw_data_path(self) -> Path:
        base = self.base_dir
        return base / self.get("paths.raw_dir", "data/raw")

    @property
    def processed_data_path(self) -> Path:
        base = self.base_dir
        return base / self.get("paths.processed_dir", "data/processed")

    @property
    def features_data_path(self) -> Path:
        base = self.base_dir
        return base / self.get("paths.features_dir", "data/features")

    @property
    def base_dir(self) -> Path:
        if self._config_path:
            return self._config_path.parent.parent
        return Path(__file__).resolve().parent.parent.parent

    @property
    def as_dict(self) -> Dict[str, Any]:
        return dict(self._config)
