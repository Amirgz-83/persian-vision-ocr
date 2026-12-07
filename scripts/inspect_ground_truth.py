
"""
Persian Vision OCR
Manual ground-truth quality inspection.

Author: Amirhossein Goudarzi
"""

import cv2
import matplotlib.pyplot as plt
import pandas as pd

from src.config import (
    PROCESSED_DATA_DIR,
    RESULTS_ROOT,
)
from src.dataset import load_dataset


RANDOM_SEED = 42

SAMPLES_PER_GROUP = 4

MANIFEST_PATH = (
    PROCESSED_DATA_DIR
    / "splits"
    / "pilot.csv"
)

OUTPUT_DIR = (
    RESULTS_ROOT
    / "quality_control"
)


def main() -> None:
    """Inspect representative pilot images manually."""

    print("=" * 60)
    print("PERSIAN VISION OCR")
    print("Ground Truth Quality Inspection")
    print("=" * 60)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = pd.read_csv(MANIFEST_PATH)

    dataset = load_dataset()

    pilot = manifest[
        ["image_id", "background_group"]
    ].merge(
        dataset,
        on="image_id",
        how="left",
        validate="one_to_one",
    )

    if pilot["image_path"].isna().any():
        raise ValueError(
            "Missing pilot image paths."
        )

    selected = []

    for group in ["plain", "noisy", "texture"]:

        candidates = pilot.loc[
            pilot["background_group"] == group
        ]

        samples = candidates.sample(
            n=SAMPLES_PER_GROUP,
            random_state=RANDOM_SEED,
        )

        selected.append(samples)

    samples = pd.concat(
        selected,
        ignore_index=True,
    )

    review_records = []

    for _, row in samples.iterrows():

        image = cv2.imread(
            str(row["image_path"]),
            cv2.IMREAD_COLOR,
        )

        if image is None:
            raise RuntimeError(
                f"Unable to read image {row['image_id']}"
            )

        image_rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        print("\n" + "-" * 60)
        print(f"Image ID: {row['image_id']}")
        print(
            f"Background: {row['background_group']}"
        )
        print(f"Font: {row['font']}")
        print("Ground Truth:")
        print(row["ground_truth"])

        figure, axis = plt.subplots(
            figsize=(14, 3)
        )

        axis.imshow(image_rgb)

        axis.set_title(
            f"Image {row['image_id']} | "
            f"{row['background_group']}"
        )

        axis.axis("off")

        figure.tight_layout()

        plt.show()
        plt.close(figure)

        while True:

            answer = input(
                "Match? [y=yes, n=no, u=uncertain]: "
            ).strip().lower()

            if answer in {"y", "n", "u"}:
                break

            print("Enter y, n, or u.")

        status = {
            "y": "match",
            "n": "mismatch",
            "u": "uncertain",
        }[answer]

        notes = input(
            "Notes (optional): "
        ).strip()

        review_records.append({
            "image_id": int(row["image_id"]),
            "background_group": row[
                "background_group"
            ],
            "review_status": status,
            "notes": notes,
        })

    review = pd.DataFrame(review_records)

    output_path = (
        OUTPUT_DIR
        / "ground_truth_review.csv"
    )

    review.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nReview Summary")
    print("-" * 60)

    print(f"Reviewed samples: {len(review)}")

    counts = review["review_status"].value_counts()

    for status in [
        "match",
        "mismatch",
        "uncertain",
    ]:
        print(
            f"{status}: {counts.get(status, 0)}"
        )

    print(f"\nReview saved to: {output_path}")

    print("\nGROUND TRUTH REVIEW: COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
