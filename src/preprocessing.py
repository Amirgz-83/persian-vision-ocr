
"""
Persian Vision OCR
Image preprocessing and validation.

Author: Amirhossein Goudarzi
"""

from pathlib import Path

import cv2
import numpy as np


def validate_image(image: np.ndarray) -> None:
    """Validate image structure and data type."""

    if not isinstance(image, np.ndarray):
        raise TypeError(
            "Image must be a NumPy array."
        )

    if image.size == 0:
        raise ValueError("Image is empty.")

    if image.dtype != np.uint8:
        raise ValueError(
            "Image data type must be uint8."
        )

    if image.ndim == 2:
        return

    if image.ndim == 3 and image.shape[2] == 3:
        return

    raise ValueError(
        f"Unsupported image shape: {image.shape}"
    )


def load_image(path: str | Path) -> np.ndarray:
    """Load an image while preserving its original channels."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    image = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED,
    )

    if image is None:
        raise ValueError(
            f"Unable to read image: {path}"
        )

    validate_image(image)

    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to grayscale."""

    validate_image(image)

    if image.ndim == 2:
        return image.copy()

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )


def get_image_info(image: np.ndarray) -> dict:
    """Return basic image characteristics."""

    validate_image(image)

    height, width = image.shape[:2]

    channels = (
        1 if image.ndim == 2
        else image.shape[2]
    )

    return {
        "width": width,
        "height": height,
        "channels": channels,
        "shape": tuple(image.shape),
        "dtype": str(image.dtype),
        "min_pixel": int(image.min()),
        "max_pixel": int(image.max()),
        "mean_pixel": float(image.mean()),
        "memory_bytes": int(image.nbytes),
    }

def calculate_histogram(
    image: np.ndarray,
) -> np.ndarray:
    """Calculate a 256-bin grayscale histogram."""

    gray = to_grayscale(image)

    histogram = cv2.calcHist(
        [gray],
        [0],
        None,
        [256],
        [0, 256],
    )

    return histogram.ravel()


def calculate_image_statistics(
    image: np.ndarray,
) -> dict:
    """Calculate grayscale intensity statistics."""

    gray = to_grayscale(image)

    histogram = calculate_histogram(gray)

    probabilities = histogram / histogram.sum()

    nonzero = probabilities[probabilities > 0]

    entropy = -np.sum(
        nonzero * np.log2(nonzero)
    )

    return {
        "pixel_count": int(gray.size),
        "minimum": int(gray.min()),
        "maximum": int(gray.max()),
        "mean": float(gray.mean()),
        "median": float(np.median(gray)),
        "standard_deviation": float(gray.std()),
        "dynamic_range": (
            int(gray.max()) - int(gray.min())
        ),
        "entropy": float(entropy),
        "unique_intensities": int(
            np.unique(gray).size
        ),
        "black_pixels": int(
            np.count_nonzero(gray == 0)
        ),
        "white_pixels": int(
            np.count_nonzero(gray == 255)
        ),
    }

def validate_kernel_size(kernel_size: int) -> None:
    """Validate an odd kernel size greater than one."""

    if (
        not isinstance(kernel_size, int)
        or isinstance(kernel_size, bool)
        or kernel_size < 3
        or kernel_size % 2 == 0
    ):
        raise ValueError(
            "Kernel size must be an odd integer >= 3."
        )


def gaussian_filter(
    image: np.ndarray,
    kernel_size: int = 3,
    sigma: float = 0.8,
) -> np.ndarray:
    """Apply Gaussian noise reduction."""

    validate_kernel_size(kernel_size)

    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(
            "Sigma must be finite and non-negative."
        )

    gray = to_grayscale(image)

    return cv2.GaussianBlur(
        gray,
        (kernel_size, kernel_size),
        sigmaX=sigma,
        sigmaY=sigma,
    )


def median_filter(
    image: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    """Apply median filtering."""

    validate_kernel_size(kernel_size)

    gray = to_grayscale(image)

    return cv2.medianBlur(
        gray,
        kernel_size,
    )


def bilateral_filter(
    image: np.ndarray,
    diameter: int = 5,
    sigma_color: float = 25.0,
    sigma_space: float = 25.0,
) -> np.ndarray:
    """Apply edge-preserving bilateral filtering."""

    if (
        not isinstance(diameter, int)
        or isinstance(diameter, bool)
        or diameter <= 0
    ):
        raise ValueError(
            "Diameter must be a positive integer."
        )

    if (
        not np.isfinite(sigma_color)
        or not np.isfinite(sigma_space)
        or sigma_color <= 0
        or sigma_space <= 0
    ):
        raise ValueError(
            "Sigma values must be finite and positive."
        )

    gray = to_grayscale(image)

    return cv2.bilateralFilter(
        gray,
        diameter,
        sigma_color,
        sigma_space,
    )


def validate_kernel_size(kernel_size: int) -> None:
    """Validate an odd positive filtering kernel."""

    if type(kernel_size) is not int:
        raise TypeError("Kernel size must be an integer.")

    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(
            "Kernel size must be odd and at least 3."
        )


def gaussian_filter(
    image: np.ndarray,
    kernel_size: int = 3,
    sigma: float = 0.0,
) -> np.ndarray:
    """Apply Gaussian smoothing to a grayscale image."""

    validate_kernel_size(kernel_size)

    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(
            "Sigma must be finite and non-negative."
        )

    gray = to_grayscale(image)

    return cv2.GaussianBlur(
        gray,
        (kernel_size, kernel_size),
        sigmaX=sigma,
    )


def median_filter(
    image: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    """Apply nonlinear median filtering."""

    validate_kernel_size(kernel_size)

    gray = to_grayscale(image)

    return cv2.medianBlur(
        gray,
        kernel_size,
    )


def bilateral_filter(
    image: np.ndarray,
    diameter: int = 5,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
) -> np.ndarray:
    """Apply edge-preserving bilateral filtering."""

    if type(diameter) is not int or diameter <= 0:
        raise ValueError(
            "Diameter must be a positive integer."
        )

    if (
        not np.isfinite(sigma_color)
        or not np.isfinite(sigma_space)
        or sigma_color <= 0
        or sigma_space <= 0
    ):
        raise ValueError(
            "Sigma values must be finite and positive."
        )

    gray = to_grayscale(image)

    return cv2.bilateralFilter(
        gray,
        diameter,
        sigma_color,
        sigma_space,
    )


def histogram_equalization(
    image: np.ndarray,
) -> np.ndarray:
    """Apply global histogram equalization."""

    gray = to_grayscale(image)

    return cv2.equalizeHist(gray)


def clahe_enhancement(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 2),
) -> np.ndarray:
    """Apply contrast-limited adaptive histogram equalization."""

    if (
        not np.isfinite(clip_limit)
        or clip_limit <= 0
    ):
        raise ValueError(
            "Clip limit must be finite and positive."
        )

    if (
        not isinstance(tile_grid_size, tuple)
        or len(tile_grid_size) != 2
        or any(
            type(value) is not int or value <= 0
            for value in tile_grid_size
        )
    ):
        raise ValueError(
            "Tile grid must contain two positive integers."
        )

    gray = to_grayscale(image)

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size,
    )

    return clahe.apply(gray)



def fixed_threshold(
    image: np.ndarray,
    threshold: int = 128,
) -> np.ndarray:
    """Apply fixed global binary thresholding."""

    if (
        type(threshold) is not int
        or not 0 <= threshold <= 255
    ):
        raise ValueError(
            "Threshold must be an integer from 0 to 255."
        )

    gray = to_grayscale(image)

    _, binary = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY,
    )

    return binary


def otsu_threshold(
    image: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Return Otsu threshold value and binary image."""

    gray = to_grayscale(image)

    threshold, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )

    return float(threshold), binary


def adaptive_threshold(
    image: np.ndarray,
    method: str = "gaussian",
    block_size: int = 15,
    c: float = 5.0,
) -> np.ndarray:
    """Apply local adaptive binary thresholding."""

    validate_kernel_size(block_size)

    if not np.isfinite(c):
        raise ValueError(
            "C must be finite."
        )

    methods = {
        "mean": cv2.ADAPTIVE_THRESH_MEAN_C,
        "gaussian": cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    }

    if method not in methods:
        raise ValueError(
            f"Unsupported adaptive method: {method}"
        )

    gray = to_grayscale(image)

    return cv2.adaptiveThreshold(
        gray,
        255,
        methods[method],
        cv2.THRESH_BINARY,
        block_size,
        c,
    )


def adaptive_mean_threshold(
    image: np.ndarray,
    block_size: int = 15,
    c: float = 5.0,
) -> np.ndarray:
    """Apply adaptive mean thresholding."""

    return adaptive_threshold(
        image,
        method="mean",
        block_size=block_size,
        c=c,
    )


def adaptive_gaussian_threshold(
    image: np.ndarray,
    block_size: int = 15,
    c: float = 5.0,
) -> np.ndarray:
    """Apply adaptive Gaussian thresholding."""

    return adaptive_threshold(
        image,
        method="gaussian",
        block_size=block_size,
        c=c,
    )


def validate_binary_image(
    image: np.ndarray,
) -> None:
    """Validate a single-channel binary image."""

    validate_image(image)

    if image.ndim != 2:
        raise ValueError(
            "Binary image must be single-channel."
        )

    if not np.isin(image, [0, 255]).all():
        raise ValueError(
            "Binary image must contain only 0 and 255."
        )


def morphological_operation(
    image: np.ndarray,
    operation: str,
    kernel_size: int = 3,
    kernel_shape: str = "cross",
    iterations: int = 1,
) -> np.ndarray:
    """Apply morphology to dark textual foreground."""

    validate_binary_image(image)

    validate_kernel_size(kernel_size)

    if type(iterations) is not int or iterations < 1:
        raise ValueError(
            "Iterations must be a positive integer."
        )

    operations = {
        "erosion": cv2.MORPH_ERODE,
        "dilation": cv2.MORPH_DILATE,
        "opening": cv2.MORPH_OPEN,
        "closing": cv2.MORPH_CLOSE,
    }

    shapes = {
        "rectangle": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS,
    }

    if operation not in operations:
        raise ValueError(
            f"Unsupported operation: {operation}"
        )

    if kernel_shape not in shapes:
        raise ValueError(
            f"Unsupported kernel shape: {kernel_shape}"
        )

    kernel = cv2.getStructuringElement(
        shapes[kernel_shape],
        (kernel_size, kernel_size),
    )

    # Convert dark text into white foreground.
    foreground = cv2.bitwise_not(image)

    processed = cv2.morphologyEx(
        foreground,
        operations[operation],
        kernel,
        iterations=iterations,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # Restore black text on a white background.
    result = cv2.bitwise_not(processed)

    validate_binary_image(result)

    return result


def erosion(
    image: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    """Reduce dark foreground structures."""

    return morphological_operation(
        image,
        operation="erosion",
        kernel_size=kernel_size,
    )


def dilation(
    image: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    """Expand dark foreground structures."""

    return morphological_operation(
        image,
        operation="dilation",
        kernel_size=kernel_size,
    )


def opening(
    image: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    """Remove small foreground structures."""

    return morphological_operation(
        image,
        operation="opening",
        kernel_size=kernel_size,
    )


def closing(
    image: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    """Fill small foreground gaps."""

    return morphological_operation(
        image,
        operation="closing",
        kernel_size=kernel_size,
    )
