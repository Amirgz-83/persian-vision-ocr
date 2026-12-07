
"""
Persian Vision OCR
Dataset inspection utility.

Author: Amirhossein Goudarzi

This script inspects the local dataset directory
and reports available image and annotation files.
"""

from pathlib import Path
from collections import Counter


from src.config import RAW_DATA_DIR as DATASET_DIR

IMAGE_EXTENSIONS = {
    ".tif",
    ".tiff",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
}

ANNOTATION_EXTENSIONS = {
    ".csv",
    ".txt",
    ".json",
    ".xml",
    ".xlsx",
    ".tsv",
    ".parquet",
}


def main() -> None:
    """Inspect dataset files and report their structure."""

    print("=" * 60)
    print("PERSIAN VISION OCR")
    print("Dataset Inspection")
    print("=" * 60)

    print(f"\nDataset path: {DATASET_DIR}")

    if not DATASET_DIR.exists():
        print("ERROR: Dataset directory does not exist.")
        return

    files = [
        path
        for path in DATASET_DIR.rglob("*")
        if path.is_file()
    ]

    images = [
        path
        for path in files
        if path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    annotations = [
        path
        for path in files
        if path.suffix.lower() in ANNOTATION_EXTENSIONS
    ]

    extension_counts = Counter(
        path.suffix.lower() for path in files
    )

    total_size_mb = sum(
        path.stat().st_size for path in files
    ) / (1024 ** 2)

    print("\nDataset Summary")
    print("-" * 60)

    print(f"Total files: {len(files):,}")
    print(f"Image files: {len(images):,}")
    print(f"Annotation files: {len(annotations):,}")
    print(f"Total size: {total_size_mb:,.2f} MiB")

    print("\nFile Extensions")
    print("-" * 60)

    for extension, count in extension_counts.most_common():
        print(f"{extension:<15} {count:,}")

    print("\nAnnotation File Locations")
    print("-" * 60)

    for path in sorted(annotations)[:20]:
        print(path.relative_to(DATASET_DIR))

    print("\nSample Image Locations")
    print("-" * 60)

    for path in sorted(images)[:5]:
        print(path.relative_to(DATASET_DIR))

    if not images:
        print("\nWARNING: No image files were found.")

    if not annotations:
        print("\nWARNING: No annotation files were found.")

    print("\nDataset inspection completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
