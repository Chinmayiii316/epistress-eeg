"""
Centralized logging facility for the EPIStress EEG pipeline.
Ensures reproducible, timestamped audit logs for all preprocessing and training operations.
"""

from __future__ import annotations
import json
import logging
import logging.config
from pathlib import Path


def setup_logger(
    name: str = "epistress",
    config_file: str | Path | None = None,
    log_level: int = logging.INFO
) -> logging.Logger:
    """Initialize and configure a production-ready logger."""
    base_dir = Path(__file__).resolve().parent.parent.parent
    log_dir = base_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "pipeline.log"

    if config_file is None:
        default_cfg = base_dir / "configs" / "logging_config.json"
        if default_cfg.exists():
            config_file = default_cfg

    if config_file and Path(config_file).exists():
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            # Ensure log file path is absolute to prevent working directory ambiguities
            if "handlers" in cfg and "file" in cfg["handlers"]:
                cfg["handlers"]["file"]["filename"] = str(log_file)
            logging.config.dictConfig(cfg)
            return logging.getLogger(name)
        except Exception:
            # Fall back to programmatic config if dictConfig fails
            pass

    logger = logging.getLogger(name)
    logger.setLevel(log_level)

    if not logger.handlers:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        console_fmt = logging.Formatter("[%(levelname)s] %(asctime)s - %(name)s: %(message)s", "%H:%M:%S")
        console_handler.setFormatter(console_fmt)
        logger.addHandler(console_handler)

        file_handler = logging.FileHandler(str(log_file), encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s")
        file_handler.setFormatter(file_fmt)
        logger.addHandler(file_handler)

    return logger
