
"""
Persian Vision OCR
Dataset metadata cleaning and standardization.

Author: Amirhossein Goudarzi
"""

import pandas as pd


BACKGROUND_CORRECTIONS = {
    "Texturee": "Texture",
}


VALID_BACKGROUNDS = {
    "Plain white",
    "Texture",
    "Noisy(Poisson)",
    "Noisy(Gaussian)",
    "Noisy(s&p)",
    "Noisy(speckle)",
}


def clean_metadata(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Correct known metadata inconsistencies."""

    cleaned = df.copy(deep=True)

    # Preserve the original background label.
    cleaned["background_raw"] = cleaned["background"]

    # Apply documented correction rules.
    cleaned["background"] = (
        cleaned["background"].replace(
            BACKGROUND_CORRECTIONS
        )
    )

    # Validate background categories.
    unknown = (
        set(cleaned["background"].unique())
        - VALID_BACKGROUNDS
    )

    if unknown:
        raise ValueError(
            f"Unknown background categories: {unknown}"
        )

    # Create broader categories for stratified sampling.
    background_groups = {
        "Plain white": "plain",
        "Texture": "texture",
        "Noisy(Poisson)": "noisy",
        "Noisy(Gaussian)": "noisy",
        "Noisy(s&p)": "noisy",
        "Noisy(speckle)": "noisy",
    }

    cleaned["background_group"] = (
        cleaned["background"].map(background_groups)
    )

    return cleaned
