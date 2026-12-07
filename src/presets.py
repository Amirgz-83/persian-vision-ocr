
"""
Persian Vision OCR
Experimental preprocessing presets.

Author: Amirhossein Goudarzi
"""

from src.pipeline import PreprocessingConfig


PIPELINE_PRESETS = {

    "P00_raw": PreprocessingConfig(),

    "P01_grayscale": PreprocessingConfig(
        grayscale=True,
    ),

    "P02_gaussian": PreprocessingConfig(
        grayscale=True,
        noise_reduction="gaussian",
    ),

    "P03_median": PreprocessingConfig(
        grayscale=True,
        noise_reduction="median",
    ),

    "P04_bilateral": PreprocessingConfig(
        grayscale=True,
        noise_reduction="bilateral",
    ),

    "P05_equalization": PreprocessingConfig(
        grayscale=True,
        contrast_enhancement="histogram_equalization",
    ),

    "P06_clahe": PreprocessingConfig(
        grayscale=True,
        contrast_enhancement="clahe",
    ),

    "P07_fixed": PreprocessingConfig(
        grayscale=True,
        thresholding="fixed",
    ),

    "P08_otsu": PreprocessingConfig(
        grayscale=True,
        thresholding="otsu",
    ),

    "P09_adaptive_mean": PreprocessingConfig(
        grayscale=True,
        thresholding="adaptive_mean",
    ),

    "P10_adaptive_gaussian": PreprocessingConfig(
        grayscale=True,
        thresholding="adaptive_gaussian",
    ),

    "P11_median_otsu": PreprocessingConfig(
        grayscale=True,
        noise_reduction="median",
        thresholding="otsu",
    ),

    "P12_gaussian_otsu": PreprocessingConfig(
        grayscale=True,
        noise_reduction="gaussian",
        thresholding="otsu",
    ),

    "P13_clahe_otsu": PreprocessingConfig(
        grayscale=True,
        contrast_enhancement="clahe",
        thresholding="otsu",
    ),

    "P14_median_clahe_otsu": PreprocessingConfig(
        grayscale=True,
        noise_reduction="median",
        contrast_enhancement="clahe",
        thresholding="otsu",
    ),

    "P15_otsu_closing": PreprocessingConfig(
        grayscale=True,
        thresholding="otsu",
        morphology="closing",
    ),

    "P16_median_adaptive_gaussian": PreprocessingConfig(
        grayscale=True,
        noise_reduction="median",
        thresholding="adaptive_gaussian",
    ),
}


def get_preset(name: str) -> PreprocessingConfig:
    """Return a named preprocessing preset."""

    if name not in PIPELINE_PRESETS:
        raise ValueError(
            f"Unknown preprocessing preset: {name}"
        )

    return PIPELINE_PRESETS[name]
