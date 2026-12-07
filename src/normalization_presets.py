"""Experimental presets for Persian text normalization."""

from src.normalization import NormalizationConfig


NORMALIZATION_PRESETS = {
    "N00_raw": NormalizationConfig(
        unicode_nfc=False,
        map_arabic_persian=False,
    ),

    "N01_nfc": NormalizationConfig(
        unicode_nfc=True,
        map_arabic_persian=False,
    ),

    "N02_mapping": NormalizationConfig(
        unicode_nfc=False,
        map_arabic_persian=True,
    ),

    "N03_digits": NormalizationConfig(
        unicode_nfc=False,
        map_arabic_persian=False,
        digit_mode="persian",
    ),

    "N04_diacritics": NormalizationConfig(
        unicode_nfc=False,
        map_arabic_persian=False,
        remove_diacritics=True,
    ),

    "N05_whitespace": NormalizationConfig(
        unicode_nfc=False,
        map_arabic_persian=False,
        normalize_whitespace=True,
    ),

    "N06_directional": NormalizationConfig(
        unicode_nfc=False,
        map_arabic_persian=False,
        remove_directional_marks=True,
    ),

    "N07_zwnj_remove": NormalizationConfig(
        unicode_nfc=False,
        map_arabic_persian=False,
        zwnj_mode="remove",
    ),

    "N08_zwnj_space": NormalizationConfig(
        unicode_nfc=False,
        map_arabic_persian=False,
        zwnj_mode="space",
    ),

    "N09_tatweel": NormalizationConfig(
        unicode_nfc=False,
        map_arabic_persian=False,
        remove_tatweel=True,
    ),

    "N10_conservative": NormalizationConfig(),

    "N11_conservative_digits": NormalizationConfig(
        digit_mode="persian",
    ),

    "N12_standard": NormalizationConfig(
        digit_mode="persian",
        normalize_whitespace=True,
        remove_directional_marks=True,
    ),

    "N13_extended": NormalizationConfig(
        digit_mode="persian",
        normalize_whitespace=True,
        remove_directional_marks=True,
        remove_diacritics=True,
        remove_tatweel=True,
    ),
}


def get_normalization_preset(name):
    """Return a registered normalization configuration."""

    if name not in NORMALIZATION_PRESETS:
        raise ValueError(
            f"Unknown normalization preset: {name}"
        )

    return NORMALIZATION_PRESETS[name]