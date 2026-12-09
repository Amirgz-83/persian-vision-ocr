"""Configuration tests using isolated temporary paths."""

import json
from pathlib import Path

import pytest

from src import config


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "local_config.json")
    return tmp_path


def test_defaults_when_local_config_is_absent(isolated_config):
    settings = config.load_config()
    assert settings == config.DEFAULT_CONFIG
    settings["data_root"] = "changed"
    assert config.DEFAULT_CONFIG["data_root"] == "data"


def test_local_values_override_defaults(isolated_config):
    overrides = {"data_root": "custom data", "tesseract_path": "tools/ocr.exe"}
    config.CONFIG_PATH.write_text(json.dumps(overrides), encoding="utf-8")
    settings = config.load_config()
    assert settings == {**config.DEFAULT_CONFIG, **overrides}


def test_invalid_json_is_not_silently_ignored(isolated_config):
    config.CONFIG_PATH.write_text("{invalid", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        config.load_config()


def test_relative_path_resolves_from_project_root(isolated_config):
    assert config.resolve_path("data/raw") == isolated_config / "data" / "raw"


def test_absolute_path_is_preserved(isolated_config):
    absolute = isolated_config / "external data"
    assert config.resolve_path(str(absolute)) == absolute.resolve()


def test_parent_segments_are_resolved(isolated_config):
    assert config.resolve_path("data/../models") == isolated_config / "models"
