
"""
Persian Vision OCR
Unit tests for image preprocessing.

Author: Amirhossein Goudarzi
"""

import cv2
import numpy as np
import pytest

from src.preprocessing import (
    validate_image,
    load_image,
    to_grayscale,
    get_image_info,
    calculate_histogram,
    calculate_image_statistics,
)


def test_valid_grayscale_image():

    image = np.zeros(
        (50, 700),
        dtype=np.uint8,
    )

    validate_image(image)


def test_valid_color_image():

    image = np.zeros(
        (50, 700, 3),
        dtype=np.uint8,
    )

    validate_image(image)


def test_empty_image_rejected():

    image = np.array([], dtype=np.uint8)

    with pytest.raises(ValueError):
        validate_image(image)


def test_invalid_dtype_rejected():

    image = np.zeros(
        (50, 700),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        validate_image(image)


def test_invalid_channels_rejected():

    image = np.zeros(
        (50, 700, 4),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        validate_image(image)


def test_invalid_input_type():

    with pytest.raises(TypeError):
        validate_image(None)


def test_grayscale_conversion_shape():

    image = np.zeros(
        (50, 700, 3),
        dtype=np.uint8,
    )

    gray = to_grayscale(image)

    assert gray.shape == (50, 700)
    assert gray.dtype == np.uint8


def test_grayscale_conversion_values():

    image = np.array(
        [[[0, 0, 255]]],
        dtype=np.uint8,
    )

    gray = to_grayscale(image)

    assert int(gray[0, 0]) == 76


def test_grayscale_input_preserved():

    image = np.full(
        (50, 700),
        128,
        dtype=np.uint8,
    )

    result = to_grayscale(image)

    np.testing.assert_array_equal(
        image,
        result,
    )

    assert not np.shares_memory(
        image,
        result,
    )


def test_image_loading(tmp_path):

    image = np.full(
        (50, 700),
        128,
        dtype=np.uint8,
    )

    path = tmp_path / "sample.tif"

    assert cv2.imwrite(str(path), image)

    loaded = load_image(path)

    np.testing.assert_array_equal(
        image,
        loaded,
    )


def test_missing_image_rejected(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.tif")


def test_image_information():

    image = np.zeros(
        (50, 700, 3),
        dtype=np.uint8,
    )

    info = get_image_info(image)

    assert info["width"] == 700
    assert info["height"] == 50
    assert info["channels"] == 3
    assert info["memory_bytes"] == 105000


def test_histogram_pixel_count():

    image = np.zeros(
        (50, 700),
        dtype=np.uint8,
    )

    histogram = calculate_histogram(image)

    assert len(histogram) == 256
    assert histogram.sum() == image.size


def test_histogram_distribution():

    image = np.array(
        [[0, 0, 128, 255]],
        dtype=np.uint8,
    )

    histogram = calculate_histogram(image)

    assert histogram[0] == 2
    assert histogram[128] == 1
    assert histogram[255] == 1


def test_image_statistics():

    image = np.array(
        [[0, 255]],
        dtype=np.uint8,
    )

    statistics = calculate_image_statistics(
        image
    )

    assert statistics["pixel_count"] == 2
    assert statistics["mean"] == 127.5
    assert statistics["dynamic_range"] == 255
    assert statistics["unique_intensities"] == 2
    assert statistics["black_pixels"] == 1
    assert statistics["white_pixels"] == 1

    assert statistics["entropy"] == pytest.approx(
        1.0
    )


def test_uniform_image_entropy():

    image = np.full(
        (10, 10),
        128,
        dtype=np.uint8,
    )

    statistics = calculate_image_statistics(
        image
    )

    assert statistics["entropy"] == pytest.approx(
        0.0
    )

from src.preprocessing import (
    gaussian_filter,
    median_filter,
    bilateral_filter,
    validate_kernel_size,
)


@pytest.mark.parametrize(
    "filter_function",
    [
        gaussian_filter,
        median_filter,
        bilateral_filter,
    ],
)
def test_filter_output_shape_and_dtype(
    filter_function,
):

    image = np.full(
        (50, 700),
        128,
        dtype=np.uint8,
    )

    result = filter_function(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize(
    "filter_function",
    [
        gaussian_filter,
        median_filter,
        bilateral_filter,
    ],
)
def test_filter_preserves_input(
    filter_function,
):

    image = np.arange(
        100,
        dtype=np.uint8,
    ).reshape(10, 10)

    original = image.copy()

    filter_function(image)

    np.testing.assert_array_equal(
        image,
        original,
    )


@pytest.mark.parametrize(
    "filter_function",
    [
        gaussian_filter,
        median_filter,
        bilateral_filter,
    ],
)
def test_uniform_image_preserved(
    filter_function,
):

    image = np.full(
        (20, 20),
        128,
        dtype=np.uint8,
    )

    result = filter_function(image)

    np.testing.assert_array_equal(
        result,
        image,
    )


def test_gaussian_reduces_impulse_peak():

    image = np.zeros(
        (9, 9),
        dtype=np.uint8,
    )

    image[4, 4] = 255

    result = gaussian_filter(image)

    assert 0 < result[4, 4] < 255


def test_median_removes_impulse_noise():

    image = np.full(
        (9, 9),
        128,
        dtype=np.uint8,
    )

    image[4, 4] = 255

    result = median_filter(image)

    assert result[4, 4] == 128


def test_invalid_kernel_sizes():

    for kernel_size in [0, 1, 2, 4, -3]:

        with pytest.raises(ValueError):
            validate_kernel_size(kernel_size)


def test_invalid_gaussian_sigma():

    image = np.zeros(
        (10, 10),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        gaussian_filter(image, sigma=-1)


def test_invalid_bilateral_parameters():

    image = np.zeros(
        (10, 10),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        bilateral_filter(image, diameter=0)

    with pytest.raises(ValueError):
        bilateral_filter(image, sigma_color=-1)

    with pytest.raises(ValueError):
        bilateral_filter(image, sigma_space=0)


from src.preprocessing import (
    gaussian_filter,
    median_filter,
    bilateral_filter,
    validate_kernel_size,
)


@pytest.mark.parametrize(
    "method",
    [
        gaussian_filter,
        median_filter,
        bilateral_filter,
    ],
)
def test_filter_output_properties(method):

    image = np.full(
        (50, 700),
        128,
        dtype=np.uint8,
    )

    result = method(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize(
    "method",
    [
        gaussian_filter,
        median_filter,
        bilateral_filter,
    ],
)
def test_filter_input_preserved(method):

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(50, 700),
        dtype=np.uint8,
    )

    original = image.copy()

    method(image)

    np.testing.assert_array_equal(
        image,
        original,
    )


@pytest.mark.parametrize(
    "method",
    [
        gaussian_filter,
        median_filter,
        bilateral_filter,
    ],
)
def test_uniform_image_preserved(method):

    image = np.full(
        (20, 20),
        128,
        dtype=np.uint8,
    )

    result = method(image)

    np.testing.assert_array_equal(
        image,
        result,
    )


def test_median_removes_impulse_noise():

    image = np.full(
        (7, 7),
        128,
        dtype=np.uint8,
    )

    image[3, 3] = 255

    result = median_filter(image)

    assert result[3, 3] == 128


def test_gaussian_reduces_impulse_peak():

    image = np.zeros(
        (7, 7),
        dtype=np.uint8,
    )

    image[3, 3] = 255

    result = gaussian_filter(image)

    assert 0 < result[3, 3] < 255


@pytest.mark.parametrize(
    "kernel",
    [0, 1, 2, 4, -3],
)
def test_invalid_kernel_rejected(kernel):

    with pytest.raises(ValueError):
        validate_kernel_size(kernel)


def test_invalid_gaussian_sigma():

    image = np.zeros(
        (10, 10),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        gaussian_filter(image, sigma=-1)


def test_invalid_bilateral_diameter():

    image = np.zeros(
        (10, 10),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        bilateral_filter(image, diameter=0)


def test_invalid_bilateral_sigma():

    image = np.zeros(
        (10, 10),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        bilateral_filter(
            image,
            sigma_color=-1,
        )


from src.preprocessing import (
    histogram_equalization,
    clahe_enhancement,
)


@pytest.mark.parametrize(
    "method",
    [
        histogram_equalization,
        clahe_enhancement,
    ],
)
def test_contrast_output_properties(method):

    image = np.full(
        (50, 700),
        128,
        dtype=np.uint8,
    )

    result = method(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize(
    "method",
    [
        histogram_equalization,
        clahe_enhancement,
    ],
)
def test_contrast_input_preserved(method):

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(50, 700),
        dtype=np.uint8,
    )

    original = image.copy()

    method(image)

    np.testing.assert_array_equal(
        image,
        original,
    )


@pytest.mark.parametrize(
    "method",
    [
        histogram_equalization,
        clahe_enhancement,
    ],
)
def test_contrast_color_input(method):

    image = np.full(
        (50, 700, 3),
        128,
        dtype=np.uint8,
    )

    result = method(image)

    assert result.shape == (50, 700)
    assert result.dtype == np.uint8


def test_equalization_expands_dynamic_range():

    image = np.tile(
        np.arange(100, 150, dtype=np.uint8),
        (50, 1),
    )

    result = histogram_equalization(image)

    assert int(result.min()) == 0
    assert int(result.max()) == 255


def test_clahe_deterministic_output():

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(50, 700),
        dtype=np.uint8,
    )

    first = clahe_enhancement(image)
    second = clahe_enhancement(image)

    np.testing.assert_array_equal(
        first,
        second,
    )


@pytest.mark.parametrize(
    "clip_limit",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_clahe_clip_limit(clip_limit):

    image = np.zeros(
        (50, 700),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        clahe_enhancement(
            image,
            clip_limit=clip_limit,
        )


@pytest.mark.parametrize(
    "grid",
    [
        (0, 2),
        (8, 0),
        (-1, 2),
        (8,),
        (8, 2, 1),
    ],
)
def test_invalid_clahe_grid(grid):

    image = np.zeros(
        (50, 700),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        clahe_enhancement(
            image,
            tile_grid_size=grid,
        )



from src.preprocessing import (
    fixed_threshold,
    otsu_threshold,
    adaptive_threshold,
    adaptive_mean_threshold,
    adaptive_gaussian_threshold,
)


def otsu_test_binary(image):
    return otsu_threshold(image)[1]


BINARY_METHODS = [
    fixed_threshold,
    otsu_test_binary,
    adaptive_mean_threshold,
    adaptive_gaussian_threshold,
]


@pytest.mark.parametrize(
    "method",
    BINARY_METHODS,
)
def test_binary_output_properties(method):

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(50, 700),
        dtype=np.uint8,
    )

    result = method(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8

    assert set(np.unique(result)).issubset(
        {0, 255}
    )


@pytest.mark.parametrize(
    "method",
    BINARY_METHODS,
)
def test_binary_input_preserved(method):

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(50, 700),
        dtype=np.uint8,
    )

    original = image.copy()

    method(image)

    np.testing.assert_array_equal(
        image,
        original,
    )


@pytest.mark.parametrize(
    "method",
    BINARY_METHODS,
)
def test_binary_color_input(method):

    image = np.full(
        (50, 700, 3),
        128,
        dtype=np.uint8,
    )

    result = method(image)

    assert result.shape == (50, 700)
    assert result.dtype == np.uint8


def test_fixed_threshold_values():

    image = np.array(
        [[0, 50, 127, 128, 129, 200, 255]],
        dtype=np.uint8,
    )

    expected = np.array(
        [[0, 0, 0, 0, 255, 255, 255]],
        dtype=np.uint8,
    )

    result = fixed_threshold(
        image,
        threshold=128,
    )

    np.testing.assert_array_equal(
        result,
        expected,
    )


def test_otsu_threshold_range():

    image = np.array(
        [[0, 20, 40, 200, 220, 255]],
        dtype=np.uint8,
    )

    threshold, binary = otsu_threshold(image)

    assert 0 <= threshold <= 255
    assert binary.shape == image.shape


def test_otsu_separates_two_intensities():

    image = np.array(
        [[50, 50, 200, 200]],
        dtype=np.uint8,
    )

    _, result = otsu_threshold(image)

    expected = np.array(
        [[0, 0, 255, 255]],
        dtype=np.uint8,
    )

    np.testing.assert_array_equal(
        result,
        expected,
    )


@pytest.mark.parametrize(
    "threshold",
    [-1, 256, 128.5],
)
def test_invalid_fixed_threshold(threshold):

    image = np.zeros(
        (20, 20),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        fixed_threshold(
            image,
            threshold=threshold,
        )


@pytest.mark.parametrize(
    "block_size",
    [0, 1, 2, 4, -3],
)
def test_invalid_adaptive_block_size(block_size):

    image = np.zeros(
        (20, 20),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        adaptive_threshold(
            image,
            block_size=block_size,
        )


def test_invalid_adaptive_method():

    image = np.zeros(
        (20, 20),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        adaptive_threshold(
            image,
            method="unknown",
        )


@pytest.mark.parametrize(
    "c",
    [float("nan"), float("inf")],
)
def test_invalid_adaptive_constant(c):

    image = np.zeros(
        (20, 20),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        adaptive_threshold(image, c=c)


from src.preprocessing import (
    validate_binary_image,
    morphological_operation,
    erosion,
    dilation,
    opening,
    closing,
)


MORPHOLOGY_METHODS = [
    erosion,
    dilation,
    opening,
    closing,
]


def create_binary_sample():

    image = np.full(
        (21, 21),
        255,
        dtype=np.uint8,
    )

    image[7:14, 7:14] = 0

    return image


@pytest.mark.parametrize(
    "method",
    MORPHOLOGY_METHODS,
)
def test_morphology_output_properties(method):

    image = create_binary_sample()

    result = method(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert set(np.unique(result)).issubset({0, 255})


@pytest.mark.parametrize(
    "method",
    MORPHOLOGY_METHODS,
)
def test_morphology_input_preserved(method):

    image = create_binary_sample()
    original = image.copy()

    method(image)

    np.testing.assert_array_equal(
        image,
        original,
    )


@pytest.mark.parametrize(
    "method",
    MORPHOLOGY_METHODS,
)
def test_morphology_white_image_preserved(method):

    image = np.full(
        (21, 21),
        255,
        dtype=np.uint8,
    )

    result = method(image)

    np.testing.assert_array_equal(
        image,
        result,
    )


def test_erosion_reduces_dark_foreground():

    image = create_binary_sample()
    result = erosion(image)

    assert np.count_nonzero(result == 0) == 25


def test_dilation_expands_dark_foreground():

    image = create_binary_sample()
    result = dilation(image)

    assert np.count_nonzero(result == 0) == 77


def test_opening_removes_isolated_noise():

    image = create_binary_sample()

    image[2, 2] = 0

    result = opening(image)

    assert result[2, 2] == 255


def test_closing_fills_foreground_hole():

    image = create_binary_sample()

    image[10, 10] = 255

    result = closing(image)

    assert result[10, 10] == 0


def test_nonbinary_image_rejected():

    image = np.full(
        (21, 21),
        128,
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        validate_binary_image(image)


def test_binary_color_image_rejected():

    image = np.zeros(
        (21, 21, 3),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        validate_binary_image(image)


def test_invalid_morphological_operation():

    with pytest.raises(ValueError):
        morphological_operation(
            create_binary_sample(),
            operation="unknown",
        )


def test_invalid_morphological_kernel_shape():

    with pytest.raises(ValueError):
        morphological_operation(
            create_binary_sample(),
            operation="opening",
            kernel_shape="unknown",
        )


@pytest.mark.parametrize(
    "iterations",
    [0, -1, 1.5],
)
def test_invalid_morphological_iterations(iterations):

    with pytest.raises(ValueError):
        morphological_operation(
            create_binary_sample(),
            operation="opening",
            iterations=iterations,
        )


def test_invalid_morphological_kernel_size():

    with pytest.raises(ValueError):
        erosion(
            create_binary_sample(),
            kernel_size=2,
        )
