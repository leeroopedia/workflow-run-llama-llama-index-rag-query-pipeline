"""Tests for configuration loading."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config


def test_load_default_config():
    """Default config loads without error and contains expected keys."""
    config = load_config()
    assert "llm" in config
    assert "embedding" in config
    assert "ingestion" in config
    assert "query_engine" in config
    assert "storage" in config


def test_load_config_missing_file():
    """Raises FileNotFoundError for a non-existent path."""
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path/config.yaml")


def test_config_values():
    """Spot-check a few expected default values."""
    config = load_config()
    assert config["llm"]["model"] == "gpt-4o-mini"
    assert config["node_parser"]["chunk_size"] == 1024
    assert config["query_engine"]["similarity_top_k"] == 3
