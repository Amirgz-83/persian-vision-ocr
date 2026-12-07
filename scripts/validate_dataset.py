
"""
Persian Vision OCR
Dataset integrity validation.

Author: Amirhossein Goudarzi
"""

from collections import Counter

import cv2

from src.dataset import (
    load_annotations,
    build_image_index,
)


def main() -> None:
    """Validate metadata, image correspondence, and readability."""

    print("=" * 60)
    print("PERSIAN VISION OCR")
    print("Dataset Integrity Validation")
    print("=" * 60)

    df = load_annotations()
    image_index = build_image_index()

    annotation_ids = set(df["image_id"])
    image_ids = set(image_index)

    missing_images = annotation_ids - image_ids
    orphan_images = image_ids - annotation_ids

    print("\nImage-to-Annotation Matching")
    print("-" * 60)

    print(f"Annotation records: {len(df):,}")
    print(f"Image files: {len(image_index):,}")
    print(f"Matched IDs: {len(annotation_ids & image_ids):,}")
    print(f"Missing images: {len(missing_images):,}")
    print(f"Images without annotations: {len(orphan_images):,}")

    print("\nGround Truth Analysis")
    print("-" * 60)

    text_counts = df["ground_truth"].value_counts()
    repeated_groups = text_counts[text_counts > 1]

    print(f"Unique texts: {len(text_counts):,}")
    print(f"Repeated text groups: {len(repeated_groups):,}")
    print(
        f"Records in repeated groups: "
        f"{repeated_groups.sum():,}"
    )
    print(
        f"Excess repeated entries: "
        f"{len(df) - len(text_counts):,}"
    )

    print("\nImage Readability Validation")
    print("-" * 60)

    unreadable_images = []
    unexpected_dimensions = []
    image_shapes = Counter()
    image_dtypes = Counter()

    for index, (image_id, path) in enumerate(
        image_index.items(),
        start=1,
    ):
        image = cv2.imread(
            str(path),
            cv2.IMREAD_UNCHANGED,
        )

        if image is None:
            unreadable_images.append(image_id)
            continue

        height, width = image.shape[:2]

        image_shapes[image.shape] += 1
        image_dtypes[str(image.dtype)] += 1

        if (width, height) != (700, 50):
            unexpected_dimensions.append(image_id)

        if index % 5000 == 0:
            print(
                f"Checked {index:,} / "
                f"{len(image_index):,} images"
            )

    print("\nImage Validation Results")
    print("-" * 60)

    print(f"Unreadable images: {len(unreadable_images):,}")
    print(
        f"Unexpected dimensions: "
        f"{len(unexpected_dimensions):,}"
    )

    print("\nOriginal Image Shapes:")

    for shape, count in image_shapes.most_common():
        print(f"{shape}: {count:,}")

    print("\nOriginal Image Data Types:")

    for dtype, count in image_dtypes.most_common():
        print(f"{dtype}: {count:,}")

    if missing_images:
        print("\nMissing image examples:")
        print(sorted(missing_images)[:10])

    if orphan_images:
        print("\nUnmatched image examples:")
        print(sorted(orphan_images)[:10])

    if unreadable_images:
        print("\nUnreadable image examples:")
        print(unreadable_images[:10])

    issues_found = any(
        [
            missing_images,
            orphan_images,
            unreadable_images,
            unexpected_dimensions,
            not image_index,
        ]
    )

    print("\n" + "=" * 60)

    if issues_found:
        print("VALIDATION STATUS: ISSUES DETECTED")
        raise SystemExit(1)

    print("VALIDATION STATUS: PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
