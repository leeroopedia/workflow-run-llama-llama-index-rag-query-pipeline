"""Configuration loader.

Reads a YAML config file and returns a plain dictionary so that
every other module can pull what it needs without depending on
a specific config library.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default.yaml"


def load_config(path: Path | str | None = None) -> Dict[str, Any]:
    """Load pipeline configuration from a YAML file.

    Args:
        path: Path to the YAML config file.  Falls back to
              ``config/default.yaml`` when *None*.

    Returns:
        Parsed configuration dictionary.
    """
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as fh:
        config: Dict[str, Any] = yaml.safe_load(fh)

    logger.info("Loaded config from %s", config_path)
    return config
