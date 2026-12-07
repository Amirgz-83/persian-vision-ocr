
"""
Persian Vision OCR
Metadata cleaning pipeline.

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


OUTPUT_DIR = PROCESSED_DATA_DIR / "metadata"


def calculate_sha256(path) -> str:
    """Calculate a file fingerprint."""

    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(65536),
            b"",
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def main() -> None:
    """Clean and validate dataset metadata."""

    print("=" * 60)
    print("PERSIAN VISION OCR")
    print("Metadata Cleaning")
    print("=" * 60)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    original_hash = calculate_sha256(
        ANNOTATION_PATH
    )

    raw = load_annotations()

    print(f"\nOriginal records: {len(raw):,}")

    cleaned = clean_metadata(raw)

    changed_mask = (
        raw["background"] != cleaned["background"]
    )

    corrections = cleaned.loc[
        changed_mask,
        [
            "image_id",
            "background_raw",
            "background",
        ],
    ].copy()

    print("\nApplied Corrections")
    print("-" * 60)

    print(corrections.to_string(index=False))

    print("\nIntegrity Checks")
    print("-" * 60)

    if len(raw) != len(cleaned):
        raise ValueError("Record count changed.")

    pd.testing.assert_series_equal(
        raw["image_id"],
        cleaned["image_id"],
    )

    pd.testing.assert_series_equal(
        raw["ground_truth"],
        cleaned["ground_truth"],
    )

    unchanged_columns = [
        column
        for column in raw.columns
        if column != "background"
    ]

    pd.testing.assert_frame_equal(
        raw[unchanged_columns],
        cleaned[unchanged_columns],
    )

    final_hash = calculate_sha256(
        ANNOTATION_PATH
    )

    if original_hash != final_hash:
        raise RuntimeError(
            "Original annotation file was modified."
        )

    print("Record count preserved: PASSED")
    print("Image IDs preserved: PASSED")
    print("Ground truth preserved: PASSED")
    print("Other metadata preserved: PASSED")
    print("Original CSV unchanged: PASSED")

    print("\nCleaned Background Distribution")
    print("-" * 60)

    print(
        cleaned["background"]
        .value_counts()
        .to_string()
    )

    print("\nBackground Groups")
    print("-" * 60)

    print(
        cleaned["background_group"]
        .value_counts()
        .to_string()
    )

    report = {
        "dataset_name": "IDPL-PFOD",
        "original_records": int(len(raw)),
        "cleaned_records": int(len(cleaned)),
        "corrected_records": int(
            changed_mask.sum()
        ),
        "original_background_categories": int(
            raw["background"].nunique()
        ),
        "cleaned_background_categories": int(
            cleaned["background"].nunique()
        ),
        "background_groups": (
            cleaned["background_group"]
            .value_counts()
            .to_dict()
        ),
        "original_csv_sha256": original_hash,
        "original_csv_unchanged": True,
        "ground_truth_unchanged": True,
        "records_removed": 0,
    }

    cleaned.to_csv(
        OUTPUT_DIR / "metadata_cleaned.csv",
        index=False,
        encoding="utf-8-sig",
    )

    corrections.to_csv(
        OUTPUT_DIR / "metadata_corrections.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with (
        OUTPUT_DIR / "cleaning_report.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nCleaning Summary")
    print("-" * 60)

    print(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        )
    )

    print(f"\nOutput directory: {OUTPUT_DIR}")

    print("\nCLEANING STATUS: PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
