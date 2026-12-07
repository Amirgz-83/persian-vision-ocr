
"""
Persian Vision OCR
Unit tests for dataset splitting.

Author: Amirhossein Goudarzi
"""

import pandas as pd
import pytest

from src.splitting import (
    calculate_quotas,
    create_splits,
    make_group_key,
    validate_splits,
)


def create_sample() -> pd.DataFrame:

    df = pd.DataFrame({
        "image_id": list(range(1, 101)),
        "background_group": (
            ["plain"] * 50
            + ["noisy"] * 40
            + ["texture"] * 10
        ),
        "ground_truth": [
            f"متن آزمایشی {i}"
            for i in range(100)
        ],
    })

    df.loc[1, "ground_truth"] = (
        df.loc[0, "ground_truth"]
    )

    return df


TEST_SIZES = {
    "pilot": 10,
    "development": 20,
    "test": 30,
}


def test_quota_calculation():

    quotas = calculate_quotas(
        {
            "plain": 50,
            "noisy": 40,
            "texture": 10,
        },
        10,
    )

    assert quotas == {
        "plain": 5,
        "noisy": 4,
        "texture": 1,
    }


def test_split_sizes():

    result = create_splits(
        create_sample(),
        split_sizes=TEST_SIZES,
    )

    assert result["split"].value_counts().to_dict() == {
        "reserve": 40,
        "test": 30,
        "development": 20,
        "pilot": 10,
    }


def test_no_text_group_overlap():

    result = create_splits(
        create_sample(),
        split_sizes=TEST_SIZES,
    )

    groups = (
        result.groupby("text_group")["split"]
        .nunique()
    )

    assert groups.max() == 1


def test_reproducibility():

    df = create_sample()

    first = create_splits(
        df,
        seed=42,
        split_sizes=TEST_SIZES,
    )

    second = create_splits(
        df.sample(frac=1, random_state=10),
        seed=42,
        split_sizes=TEST_SIZES,
    )

    pd.testing.assert_frame_equal(
        first,
        second,
    )


def test_input_unchanged():

    df = create_sample()

    original = df.copy(deep=True)

    create_splits(
        df,
        split_sizes=TEST_SIZES,
    )

    pd.testing.assert_frame_equal(
        df,
        original,
    )


def test_text_group_normalization():

    assert make_group_key(
        "هوش   مصنوعی"
    ) == make_group_key(
        "هوش مصنوعی"
    )


def test_cross_background_group_in_reserve():

    df = create_sample()

    df.loc[50, "ground_truth"] = (
        df.loc[0, "ground_truth"]
    )

    result = create_splits(
        df,
        split_sizes=TEST_SIZES,
    )

    selected = result.loc[
        result["image_id"].isin([1, 2, 51])
    ]

    assert set(selected["split"]) == {"reserve"}


def test_leakage_detection():

    df = pd.DataFrame({
        "image_id": [1, 2],
        "text_group": ["same text", "same text"],
        "split": ["pilot", "test"],
    })

    with pytest.raises(
        ValueError,
        match="Text-group leakage",
    ):
        validate_splits(
            df,
            {"pilot": 1, "test": 1},
        )
