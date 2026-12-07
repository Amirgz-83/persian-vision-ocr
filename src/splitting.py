
"""
Persian Vision OCR
Reproducible group-based dataset splitting.

Author: Amirhossein Goudarzi
"""

import random
import unicodedata

import pandas as pd


RANDOM_SEED = 42

SPLIT_SIZES = {
    "pilot": 100,
    "development": 1000,
    "test": 3000,
}


def make_group_key(text: str) -> str:
    """Create a conservative text grouping key."""

    text = unicodedata.normalize("NFC", text)

    return " ".join(text.split())


def calculate_quotas(
    counts: dict[str, int],
    target: int,
) -> dict[str, int]:
    """Allocate proportional integer sampling quotas."""

    total = sum(counts.values())

    if total <= 0 or target < 0:
        raise ValueError("Invalid sampling parameters.")

    if target > total:
        raise ValueError("Target exceeds dataset size.")

    quotas = {
        label: target * count // total
        for label, count in counts.items()
    }

    remaining = target - sum(quotas.values())

    ranking = sorted(
        counts,
        key=lambda label: (
            -(target * counts[label] % total),
            label,
        ),
    )

    for label in ranking[:remaining]:
        quotas[label] += 1

    return quotas


def create_splits(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    split_sizes: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Create reproducible and disjoint dataset subsets."""

    if split_sizes is None:
        split_sizes = SPLIT_SIZES.copy()

    if "reserve" in split_sizes:
        raise ValueError("Reserve is assigned automatically.")

    if any(size < 0 for size in split_sizes.values()):
        raise ValueError("Invalid split size.")

    if sum(split_sizes.values()) > len(df):
        raise ValueError("Requested splits exceed dataset size.")

    required = {
        "image_id",
        "ground_truth",
        "background_group",
    }

    if not required.issubset(df.columns):
        raise ValueError("Required columns are missing.")

    result = (
        df.copy(deep=True)
        .sort_values("image_id")
        .reset_index(drop=True)
    )

    if result["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs.")

    if result[list(required)].isna().any().any():
        raise ValueError("Missing required values.")

    result["text_group"] = (
        result["ground_truth"].map(make_group_key)
    )

    if result["text_group"].eq("").any():
        raise ValueError("Empty text group.")

    result["split"] = "reserve"

    rng = random.Random(seed)

    counts = (
        result["background_group"]
        .value_counts()
        .to_dict()
    )

    pools = {
        label: []
        for label in sorted(counts)
    }

    # Keep every related text group together.
    for _, group in result.groupby(
        "text_group",
        sort=True,
    ):
        backgrounds = group[
            "background_group"
        ].unique()

        # Cross-category groups remain in reserve.
        if len(backgrounds) != 1:
            continue

        label = backgrounds[0]

        pools[label].append(
            group.index.tolist()
        )

    for pool in pools.values():
        rng.shuffle(pool)

    for split_name, target in split_sizes.items():

        quotas = calculate_quotas(
            counts,
            target,
        )

        for label, quota in quotas.items():

            selected = []
            remaining_groups = []

            for group in pools[label]:

                if len(selected) + len(group) <= quota:
                    selected.extend(group)

                else:
                    remaining_groups.append(group)

            if len(selected) != quota:
                raise RuntimeError(
                    f"Unable to fill {split_name}: {label}"
                )

            result.loc[selected, "split"] = split_name

            pools[label] = remaining_groups

    validate_splits(
        result,
        split_sizes,
    )

    return result


def validate_splits(
    df: pd.DataFrame,
    split_sizes: dict[str, int],
) -> None:
    """Validate subset sizes and text-group independence."""

    expected = {
        **split_sizes,
        "reserve": len(df) - sum(split_sizes.values()),
    }

    actual = df["split"].value_counts().to_dict()

    if set(actual) - set(expected):
        raise ValueError("Unexpected split name.")

    for name, count in expected.items():

        if actual.get(name, 0) != count:
            raise ValueError(
                f"Invalid size for split: {name}"
            )

    if df["image_id"].duplicated().any():
        raise ValueError("Image overlap detected.")

    group_membership = (
        df.groupby("text_group")["split"]
        .nunique()
    )

    if group_membership.gt(1).any():
        raise ValueError("Text-group leakage detected.")
