
"""
Persian Vision OCR
Unit tests for metadata cleaning.

Author: Amirhossein Goudarzi
"""

import pandas as pd
import pytest

from src.metadata import clean_metadata


def create_sample() -> pd.DataFrame:
    """Create synthetic metadata for unit testing."""

    return pd.DataFrame({
        "image_id": [1, 2, 3],
        "background": [
            "Texturee",
            "Plain white",
            "Noisy(Gaussian)",
        ],
        "ground_truth": [
            "هوش مصنوعی",
            "بینایی ماشین",
            "پردازش تصویر",
        ],
    })


def test_background_correction():
    df = create_sample()

    cleaned = clean_metadata(df)

    assert cleaned.loc[0, "background"] == "Texture"


def test_original_background_preserved():
    df = create_sample()

    cleaned = clean_metadata(df)

    assert (
        cleaned.loc[0, "background_raw"]
        == "Texturee"
    )


def test_input_dataframe_unchanged():
    df = create_sample()
    original = df.copy(deep=True)

    clean_metadata(df)

    pd.testing.assert_frame_equal(
        df,
        original,
    )


def test_ground_truth_preserved():
    df = create_sample()

    cleaned = clean_metadata(df)

    pd.testing.assert_series_equal(
        df["ground_truth"],
        cleaned["ground_truth"],
    )


def test_record_count_preserved():
    df = create_sample()

    cleaned = clean_metadata(df)

    assert len(cleaned) == len(df)


def test_background_group_mapping():
    df = create_sample()

    cleaned = clean_metadata(df)

    assert cleaned["background_group"].tolist() == [
        "texture",
        "plain",
        "noisy",
    ]


def test_unknown_background_rejected():
    df = create_sample()

    df.loc[0, "background"] = "Unknown"

    with pytest.raises(ValueError):
        clean_metadata(df)
