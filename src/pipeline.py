
"""
Persian Vision OCR
Configurable image preprocessing pipeline.

Author: Amirhossein Goudarzi
"""

from dataclasses import dataclass, asdict

import numpy as np

from src.preprocessing import (
    validate_image,
    to_grayscale,
    gaussian_filter,
    median_filter,
    bilateral_filter,
    histogram_equalization,
    clahe_enhancement,
    fixed_threshold,
    otsu_threshold,
    adaptive_mean_threshold,
    adaptive_gaussian_threshold,
    morphological_operation,
)


@dataclass(frozen=True)
class PreprocessingConfig:
    """Immutable preprocessing configuration."""

    grayscale: bool = False

    noise_reduction: str = "none"
    contrast_enhancement: str = "none"
    thresholding: str = "none"
    morphology: str = "none"

    gaussian_kernel: int = 3
    gaussian_sigma: float = 0.0

    median_kernel: int = 3

    bilateral_diameter: int = 5
    bilateral_sigma_color: float = 50.0
    bilateral_sigma_space: float = 50.0

    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 2)

    fixed_threshold_value: int = 128

    adaptive_block_size: int = 15
    adaptive_c: float = 5.0

    morphology_kernel: int = 3
    morphology_shape: str = "cross"
    morphology_iterations: int = 1

    def to_dict(self) -> dict:
        """Return a serializable configuration."""

        return asdict(self)
    @classmethod
    def from_dict(cls, data: dict):
        """Reconstruct configuration from serialized data."""

        values = data.copy()

        if isinstance(values.get("clahe_tile_grid"), list):
            values["clahe_tile_grid"] = tuple(
                values["clahe_tile_grid"]
            )

        config = cls(**values)

        validate_config(config)

        return config

def validate_config(
    config: PreprocessingConfig,
) -> None:
    """Validate pipeline structure and compatibility."""

    if type(config.grayscale) is not bool:
        raise ValueError("Grayscale must be boolean.")

    allowed = {
        "noise_reduction": {
            "none", "gaussian", "median", "bilateral"
        },
        "contrast_enhancement": {
            "none", "histogram_equalization", "clahe"
        },
        "thresholding": {
            "none", "fixed", "otsu",
            "adaptive_mean", "adaptive_gaussian"
        },
        "morphology": {
            "none", "erosion", "dilation",
            "opening", "closing"
        },
    }

    for field, values in allowed.items():

        value = getattr(config, field)

        if value not in values:
            raise ValueError(
                f"Invalid {field}: {value}"
            )

    if not config.grayscale:

        if any([
            config.noise_reduction != "none",
            config.contrast_enhancement != "none",
            config.thresholding != "none",
        ]):
            raise ValueError(
                "Selected operations require grayscale."
            )

    if (
        config.morphology != "none"
        and config.thresholding == "none"
    ):
        raise ValueError(
            "Morphology requires binary thresholding."
        )


def preprocess_image(
    image: np.ndarray,
    config: PreprocessingConfig,
    return_steps: bool = False,
):
    """Apply configured preprocessing operations."""

    validate_image(image)
    validate_config(config)

    current = image.copy()

    steps = {}

    def record(name):
        if return_steps:
            steps[name] = current.copy()

    record("original")

    # Stage 1: grayscale conversion.
    if config.grayscale:

        current = to_grayscale(current)

        record("grayscale")

    # Stage 2: noise reduction.
    if config.noise_reduction == "gaussian":

        current = gaussian_filter(
            current,
            kernel_size=config.gaussian_kernel,
            sigma=config.gaussian_sigma,
        )

    elif config.noise_reduction == "median":

        current = median_filter(
            current,
            kernel_size=config.median_kernel,
        )

    elif config.noise_reduction == "bilateral":

        current = bilateral_filter(
            current,
            diameter=config.bilateral_diameter,
            sigma_color=config.bilateral_sigma_color,
            sigma_space=config.bilateral_sigma_space,
        )

    if config.noise_reduction != "none":
        record("noise_reduction")

    # Stage 3: contrast enhancement.
    if (
        config.contrast_enhancement
        == "histogram_equalization"
    ):

        current = histogram_equalization(current)

    elif config.contrast_enhancement == "clahe":

        current = clahe_enhancement(
            current,
            clip_limit=config.clahe_clip_limit,
            tile_grid_size=config.clahe_tile_grid,
        )

    if config.contrast_enhancement != "none":
        record("contrast_enhancement")

    # Stage 4: thresholding.
    if config.thresholding == "fixed":

        current = fixed_threshold(
            current,
            threshold=config.fixed_threshold_value,
        )

    elif config.thresholding == "otsu":

        _, current = otsu_threshold(current)

    elif config.thresholding == "adaptive_mean":

        current = adaptive_mean_threshold(
            current,
            block_size=config.adaptive_block_size,
            c=config.adaptive_c,
        )

    elif config.thresholding == "adaptive_gaussian":

        current = adaptive_gaussian_threshold(
            current,
            block_size=config.adaptive_block_size,
            c=config.adaptive_c,
        )

    if config.thresholding != "none":
        record("thresholding")

    # Stage 5: optional morphology.
    if config.morphology != "none":

        current = morphological_operation(
            current,
            operation=config.morphology,
            kernel_size=config.morphology_kernel,
            kernel_shape=config.morphology_shape,
            iterations=config.morphology_iterations,
        )

        record("morphology")

    validate_image(current)

    if current.shape[:2] != image.shape[:2]:
        raise RuntimeError(
            "Pipeline changed spatial dimensions."
        )

    if return_steps:

        steps["output"] = current.copy()

        return current, steps

    return current
