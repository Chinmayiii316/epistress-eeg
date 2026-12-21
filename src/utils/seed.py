"""
Reproducibility manager. Sets deterministic random seeds across
Python standard library, NumPy, Scikit-Learn, and TensorFlow (when available).
"""

from __future__ import annotations
import os
import random
import logging
import numpy as np

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Set global seeds for all relevant libraries to enforce reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        os.environ["TF_DETERMINISTIC_OPS"] = "1"
        logger.debug("TensorFlow random seed set to %d with deterministic ops enabled.", seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        logger.debug("PyTorch random seed set to %d.", seed)
    except ImportError:
        pass

    logger.info("Deterministic seed initialized to %d across all active scientific libraries.", seed)
