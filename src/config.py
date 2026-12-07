
"""
Persian Vision OCR
Project configuration and path management.

Author: Amirhossein Goudarzi
"""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = PROJECT_ROOT / "configs" / "local_config.json"

DEFAULT_CONFIG = {
    "data_root": "data",
    "models_root": "models",
    "results_root": "results",
}


def load_config() -> dict[str, str]:
    """Load machine-specific configuration if available."""

    config = DEFAULT_CONFIG.copy()

    if CONFIG_PATH.exists():
        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            config.update(json.load(file))

    return config


def resolve_path(path: str) -> Path:
    """Resolve absolute and project-relative paths."""

    resolved = Path(path)

    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved

    return resolved.resolve()


CONFIG = load_config()

DATA_ROOT = resolve_path(CONFIG["data_root"])
MODELS_ROOT = resolve_path(CONFIG["models_root"])
RESULTS_ROOT = resolve_path(CONFIG["results_root"])

RAW_DATA_DIR = DATA_ROOT / "raw"
PROCESSED_DATA_DIR = DATA_ROOT / "processed"
EXTERNAL_DATA_DIR = DATA_ROOT / "external"
CHECKPOINT_DIR = MODELS_ROOT / "checkpoints"
