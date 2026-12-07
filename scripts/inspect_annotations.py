
"""
Persian Vision OCR
Dataset annotation inspection.

Author: Amirhossein Goudarzi

This script examines the dataset annotations,
column names, data types, and missing values.
"""

from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_DIR


ANNOTATION_PATH = (
    RAW_DATA_DIR / "IDPL-PFOD" / "INFO.csv"
)


def load_annotations(path: Path) -> pd.DataFrame:
    """Load the annotation file using a compatible encoding."""

    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp1256",
    ]

    for encoding in encodings:
        try:
            dataframe = pd.read_csv(
                path,
                encoding=encoding,
                dtype=str,
                keep_default_na=False,
            )

            print(f"Detected encoding: {encoding}")
            return dataframe

        except UnicodeDecodeError:
            continue

    raise UnicodeError(
        "Unable to decode the annotation file."
    )


def main() -> None:
    """Inspect the dataset annotation structure."""

    print("=" * 60)
    print("PERSIAN VISION OCR")
    print("Annotation Inspection")
    print("=" * 60)

    print(f"\nAnnotation path: {ANNOTATION_PATH}")

    if not ANNOTATION_PATH.is_file():
        raise FileNotFoundError(ANNOTATION_PATH)

    df = load_annotations(ANNOTATION_PATH)

    print("\nDataset Shape")
    print("-" * 60)
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    print("\nColumn Names")
    print("-" * 60)

    for index, column in enumerate(df.columns, start=1):
        print(f"{index}. {column!r}")

    print("\nData Types")
    print("-" * 60)
    print(df.dtypes.to_string())

    print("\nMissing or Empty Values")
    print("-" * 60)

    for column in df.columns:
        empty_count = (
            df[column].isna()
            | df[column].astype(str).str.strip().eq("")
        ).sum()

        print(f"{column}: {empty_count:,}")

    print("\nDuplicate Rows")
    print("-" * 60)
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    print("\nUnique Values per Column")
    print("-" * 60)
    print(df.nunique().to_string())

    print("\nFirst Three Records")
    print("-" * 60)

    for index, row in df.head(3).iterrows():
        print(f"\nRecord {index + 1}")

        for column, value in row.items():
            print(f"  {column}: {value}")

    print("\nAnnotation inspection completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
