
"""
Persian Vision OCR
Preprocessing pipeline integration tests.

Author: Amirhossein Goudarzi
"""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from src.pipeline import (
    PreprocessingConfig,
    validate_config,
    preprocess_image,
)

from src.presets import (
    PIPELINE_PRESETS,
    get_preset,
)

from src.preprocessing import (
    to_grayscale,
    median_filter,
    otsu_threshold,
)


def create_sample_image():

    rng = np.random.default_rng(42)

    return rng.integers(
        0,
        256,
        size=(50, 700, 3),
        dtype=np.uint8,
    )


@pytest.mark.parametrize(
    "name",
    list(PIPELINE_PRESETS),
)
def test_all_presets(name):

    image = create_sample_image()
    original = image.copy()

    config = get_preset(name)

    result = preprocess_image(image, config)

    assert result.shape[:2] == (50, 700)
    assert result.dtype == np.uint8

    np.testing.assert_array_equal(
        image,
        original,
    )

    if config.grayscale:
        assert result.ndim == 2

    if config.thresholding != "none":
        assert set(np.unique(result)).issubset(
            {0, 255}
        )


def test_raw_baseline():

    image = create_sample_image()

    result = preprocess_image(
        image,
        get_preset("P00_raw"),
    )

    np.testing.assert_array_equal(
        image,
        result,
    )

    assert result.shape == image.shape

    assert not np.shares_memory(
        image,
        result,
    )


def test_grayscale_baseline():

    image = create_sample_image()

    result = preprocess_image(
        image,
        get_preset("P01_grayscale"),
    )

    expected = to_grayscale(image)

    np.testing.assert_array_equal(
        result,
        expected,
    )


def test_combined_pipeline():

    image = create_sample_image()

    result = preprocess_image(
        image,
        get_preset("P11_median_otsu"),
    )

    gray = to_grayscale(image)

    denoised = median_filter(gray)

    _, expected = otsu_threshold(denoised)

    np.testing.assert_array_equal(
        result,
        expected,
    )


def test_intermediate_outputs():

    image = create_sample_image()

    result, steps = preprocess_image(
        image,
        get_preset("P14_median_clahe_otsu"),
        return_steps=True,
    )

    assert list(steps) == [
        "original",
        "grayscale",
        "noise_reduction",
        "contrast_enhancement",
        "thresholding",
        "output",
    ]

    np.testing.assert_array_equal(
        result,
        steps["output"],
    )

    assert not np.shares_memory(
        result,
        steps["output"],
    )


def test_invalid_noise_reduction():

    config = PreprocessingConfig(
        grayscale=True,
        noise_reduction="unknown",
    )

    with pytest.raises(ValueError):
        validate_config(config)


def test_invalid_contrast_enhancement():

    config = PreprocessingConfig(
        grayscale=True,
        contrast_enhancement="unknown",
    )

    with pytest.raises(ValueError):
        validate_config(config)


def test_invalid_thresholding():

    config = PreprocessingConfig(
        grayscale=True,
        thresholding="unknown",
    )

    with pytest.raises(ValueError):
        validate_config(config)


def test_invalid_morphology():

    config = PreprocessingConfig(
        grayscale=True,
        thresholding="otsu",
        morphology="unknown",
    )

    with pytest.raises(ValueError):
        validate_config(config)


def test_morphology_requires_thresholding():

    config = PreprocessingConfig(
        grayscale=True,
        morphology="closing",
    )

    with pytest.raises(ValueError):
        validate_config(config)


def test_processing_requires_grayscale():

    config = PreprocessingConfig(
        grayscale=False,
        noise_reduction="median",
    )

    with pytest.raises(ValueError):
        validate_config(config)


def test_unknown_preset():

    with pytest.raises(ValueError):
        get_preset("unknown")


def test_configuration_immutable():

    config = PreprocessingConfig()

    with pytest.raises(FrozenInstanceError):
        config.grayscale = True


def test_configuration_serialization():

    config = get_preset("P11_median_otsu")

    data = config.to_dict()

    assert data["grayscale"] is True
    assert data["noise_reduction"] == "median"
    assert data["thresholding"] == "otsu"

    reconstructed = PreprocessingConfig(**data)

    assert reconstructed == config


def test_pipeline_reproducibility():

    image = create_sample_image()

    config = get_preset("P14_median_clahe_otsu")

    first = preprocess_image(image, config)
    second = preprocess_image(image, config)

    np.testing.assert_array_equal(
        first,
        second,
    )

def test_configuration_json_roundtrip():

    import json

    config = get_preset("P14_median_clahe_otsu")

    serialized = json.dumps(config.to_dict())

    restored = PreprocessingConfig.from_dict(
        json.loads(serialized)
    )

    assert restored == config

    image = create_sample_image()

    np.testing.assert_array_equal(
        preprocess_image(image, config),
        preprocess_image(image, restored),
    )