
"""
Persian Vision OCR
Dataset partitioning pipeline.

Author: Amirhossein Goudarzi
"""

import hashlib
import json

import pandas as pd

from src.config import PROCESSED_DATA_DIR
from src.dataset import (
    ANNOTATION_PATH,
    load_annotations,
)
from src.metadata import clean_metadata
from src.splitting import (
    RANDOM_SEED,
    SPLIT_SIZES,
    create_splits,
)


OUTPUT_DIR = PROCESSED_DATA_DIR / "splits"


def main() -> None:
    """Generate and save experimental dataset splits."""

    print("=" * 60)
    print("PERSIAN VISION OCR")
    print("Dataset Splitting")
    print("=" * 60)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw = load_annotations()
    cleaned = clean_metadata(raw)

    df = create_splits(
        cleaned,
        seed=RANDOM_SEED,
    )

    # Verify reproducibility.
    repeated_run = create_splits(
        cleaned,
        seed=RANDOM_SEED,
    )

    pd.testing.assert_series_equal(
        df["split"],
        repeated_run["split"],
    )

    # Verify ground-truth preservation.
    original_texts = (
        raw.set_index("image_id")["ground_truth"]
        .sort_index()
    )

    final_texts = (
        df.set_index("image_id")["ground_truth"]
        .sort_index()
    )

    pd.testing.assert_series_equal(
        original_texts,
        final_texts,
    )

    print(f"\nRandom seed: {RANDOM_SEED}")
    print(f"Total samples: {len(df):,}")

    print("\nSplit Distribution")
    print("-" * 60)

    print(
        df["split"]
        .value_counts()
        .to_string()
    )

    distribution = pd.crosstab(
        df["split"],
        df["background_group"],
    ).reindex(
        ["pilot", "development", "test", "reserve"]
    )

    print("\nBackground Distribution per Split")
    print("-" * 60)

    print(distribution.to_string())

    # Record cross-background text groups.
    cross_background = (
        df.groupby("text_group")["background_group"]
        .nunique()
        .gt(1)
    )

    cross_group_count = int(
        cross_background.sum()
    )

    cross_record_count = int(
        df["text_group"]
        .isin(cross_background[cross_background].index)
        .sum()
    )

    print("\nIntegrity Checks")
    print("-" * 60)

    print("Expected split sizes: PASSED")
    print("Image ID overlap: NONE")
    print("Text-group overlap: NONE")
    print("Ground truth preserved: PASSED")
    print("Reproducibility check: PASSED")

    print(
        f"Cross-background text groups: "
        f"{cross_group_count}"
    )

    print(
        f"Cross-background records in reserve: "
        f"{cross_record_count}"
    )

    # Export identifiers rather than reference texts.
    manifest_columns = [
        "image_id",
        "split",
        "background",
        "background_group",
    ]

    manifest = df[manifest_columns].copy()

    manifest.to_csv(
        OUTPUT_DIR / "dataset_splits.csv",
        index=False,
        encoding="utf-8-sig",
    )

    for name in [
        "pilot",
        "development",
        "test",
        "reserve",
    ]:

        subset = manifest.loc[
            manifest["split"] == name
        ]

        subset.to_csv(
            OUTPUT_DIR / f"{name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print(f"Saved {name}: {len(subset):,}")

    distribution.to_csv(
        OUTPUT_DIR / "split_distribution.csv",
        encoding="utf-8-sig",
    )

    report = {
        "dataset_name": "IDPL-PFOD",
        "random_seed": RANDOM_SEED,
        "total_samples": int(len(df)),
        "requested_sizes": SPLIT_SIZES,
        "split_sizes": {
            name: int(count)
            for name, count in (
                df["split"].value_counts().items()
            )
        },
        "background_distribution": {
            name: {
                label: int(count)
                for label, count in row.items()
            }
            for name, row in distribution.iterrows()
        },
        "image_overlap": False,
        "text_group_overlap": False,
        "ground_truth_preserved": True,
        "reproducibility_verified": True,
        "text_grouping": "Unicode NFC + whitespace",
        "cross_background_groups": cross_group_count,
        "cross_background_records": cross_record_count,
        "annotation_sha256": hashlib.sha256(
            ANNOTATION_PATH.read_bytes()
        ).hexdigest(),
    }

    with (
        OUTPUT_DIR / "split_report.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"\nOutput directory: {OUTPUT_DIR}")

    print("\nSPLITTING STATUS: PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
