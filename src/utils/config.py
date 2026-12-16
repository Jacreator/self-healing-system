"""
utils/config.py
Loads and exposes configuration from config/settings.yaml
"""
import os
import yaml
from pathlib import Path


_config: dict = {}


def load_config(path: str = None) -> dict:
    """Load YAML config. Falls back gracefully to defaults."""
    global _config
    if _config:
        return _config

    if path is None:
        # Walk up to find the config folder
        base = Path(__file__).resolve().parent.parent.parent
        path = base / "config" / "settings.yaml"

    if os.path.exists(path):
        with open(path, "r") as f:
            _config = yaml.safe_load(f) or {}
    else:
        _config = _default_config()

    return _config


def _default_config() -> dict:
    return {
        "system": {"name": "Self-Healing System", "version": "1.0.0"},
        "detector": {"sequence_length": 50, "features": 10, "threshold": 0.65},
        "repair": {"algorithm": "PPO", "max_repair_time_seconds": 30},
        "explainability": {"num_samples": 100, "num_features": 5},
        "middleware": {"mode": "in_memory"},
        "api": {"host": "0.0.0.0", "port": 8000},
    }


def get(key: str, default=None):
    cfg = load_config()
    parts = key.split(".")
    val = cfg
    for p in parts:
        if isinstance(val, dict):
            val = val.get(p)
        else:
            return default
    return val if val is not None else default
