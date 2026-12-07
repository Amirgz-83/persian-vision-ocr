"""Unit tests for image upscaling."""

import numpy as np
import pytest

from src.resizing import upscale_image


@pytest.mark.parametrize("scale", [1, 2, 3])
@pytest.mark.parametrize("color", [False, True])
def test_upscale_dimensions(scale, color):
    shape = (50, 700, 3) if color else (50, 700)

    image = np.zeros(shape, dtype=np.uint8)

    result = upscale_image(image, scale)

    assert result.shape[:2] == (
        50 * scale,
        700 * scale,
    )

    assert result.ndim == image.ndim
    assert result.dtype == np.uint8


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_original_image_preservation(scale):
    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=(50, 700),
        dtype=np.uint8,
    )

    original = image.copy()

    upscale_image(image, scale)

    assert np.array_equal(image, original)


def test_scale_one_preserves_pixels():
    image = np.full((50, 700), 128, dtype=np.uint8)

    result = upscale_image(image, 1)

    assert np.array_equal(result, image)
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize("scale", [0, -1, 4, 10])
def test_invalid_scale(scale):
    image = np.zeros((50, 700), dtype=np.uint8)

    with pytest.raises(ValueError):
        upscale_image(image, scale)


@pytest.mark.parametrize("scale", [1.5, "2", None, True])
def test_invalid_scale_type(scale):
    image = np.zeros((50, 700), dtype=np.uint8)

    with pytest.raises(TypeError):
        upscale_image(image, scale)


@pytest.mark.parametrize("scale", [2, 3])
def test_deterministic_output(scale):
    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=(50, 700),
        dtype=np.uint8,
    )

    first = upscale_image(image, scale)
    second = upscale_image(image, scale)

    assert np.array_equal(first, second)