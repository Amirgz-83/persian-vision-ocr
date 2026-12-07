
"""
Persian Vision OCR
Comparative morphological processing experiment.

Author: Amirhossein Goudarzi
"""

import numpy as np
import pandas as pd

from src.config import RESULTS_ROOT
from src.dataset import load_dataset

from src.preprocessing import (
    load_image,
    otsu_threshold,
    validate_binary_image,
    erosion,
    dilation,
    opening,
    closing,
    calculate_image_statistics,
)

from scripts.compare_filters import (
    benchmark_method,
    calculate_pixel_change,
    save_comparison,
)


import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


FIGURES_DIR = (
    RESULTS_ROOT / "figures" / "morphology"
)

STATISTICS_DIR = (
    RESULTS_ROOT / "statistics" / "morphology"
)

SAMPLES_PATH = (
    RESULTS_ROOT
    / "statistics"
    / "image_analysis"
    / "image_statistics.csv"
)


def binary_control(image):
    """Return an unchanged binary control image."""

    validate_binary_image(image)

    return image.copy()


METHODS = {
    "otsu_control": binary_control,
    "erosion": erosion,
    "dilation": dilation,
    "opening": opening,
    "closing": closing,
}


def save_morphology_figure(
    image_id,
    background,
    images,
):
    """Save comparative morphology outputs."""

    figure, axes = plt.subplots(
        len(images),
        1,
        figsize=(14, 8),
    )

    for axis, (name, image) in zip(
        axes,
        images.items(),
    ):

        axis.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255,
            interpolation="nearest",
        )

        axis.set_title(
            name.replace("_", " ").title()
        )

        axis.axis("off")

    figure.suptitle(
        f"Morphology | Image {image_id} "
        f"| {background}",
        fontsize=15,
    )

    figure.tight_layout()

    output_path = (
        FIGURES_DIR
        / f"image_{image_id:05d}_morphology.png"
    )

    figure.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)

    print(f"Saved figure: {output_path.name}")


def main():

    print("=" * 60)
    print("PERSIAN VISION OCR")
    print("Comparative Morphological Processing")
    print("=" * 60)

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    STATISTICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected = pd.read_csv(SAMPLES_PATH)

    dataset = load_dataset()

    samples = selected[
        ["image_id", "background_group"]
    ].merge(
        dataset,
        on="image_id",
        how="left",
        validate="one_to_one",
    )

    if samples["image_path"].isna().any():
        raise ValueError("Missing image paths.")

    records = []

    for _, row in samples.iterrows():

        image_id = int(row["image_id"])

        image = load_image(
            row["image_path"]
        )

        otsu_value, binary = otsu_threshold(image)

        original_black_ratio = float(
            np.count_nonzero(binary == 0)
            / binary.size
            * 100
        )

        comparisons = {}

        print("\n" + "-" * 60)
        print(f"Image ID: {image_id}")
        print(f"Background: {row['background_group']}")
        print(f"Otsu threshold: {otsu_value:.0f}")

        for name, method in METHODS.items():

            processed, latency = benchmark_method(
                method,
                binary,
            )

            validate_binary_image(processed)

            if processed.shape != binary.shape:
                raise RuntimeError(
                    "Image dimensions changed."
                )

            comparisons[name] = processed

            statistics = calculate_image_statistics(
                processed
            )

            changes = calculate_pixel_change(
                binary,
                processed,
            )

            black_ratio = float(
                np.count_nonzero(processed == 0)
                / processed.size
                * 100
            )

            black_ratio_change = (
                black_ratio - original_black_ratio
            )

            removed_foreground = int(
                np.count_nonzero(
                    (binary == 0) & (processed == 255)
                )
            )

            added_foreground = int(
                np.count_nonzero(
                    (binary == 255) & (processed == 0)
                )
            )

            records.append({
                "image_id": image_id,
                "background_group": row[
                    "background_group"
                ],
                "method": name,
                "otsu_threshold": otsu_value,
                "processing_ms": latency,
                "black_pixels_percent": black_ratio,
                "black_ratio_change_pp": (
                    black_ratio_change
                ),
                "removed_foreground_pixels": (
                    removed_foreground
                ),
                "added_foreground_pixels": (
                    added_foreground
                ),
                **statistics,
                **changes,
            })

            print(
                f"{name:15s} | "
                f"Black: {black_ratio:.4f}% | "
                f"Delta: {black_ratio_change:+.4f} pp | "
                f"Removed: {removed_foreground} | "
                f"Added: {added_foreground} | "
                f"Time: {latency:.4f} ms"
            )

        save_morphology_figure(
            image_id,
            row["background_group"],
            comparisons,
        )

    report = pd.DataFrame(records)

    report.to_csv(
        STATISTICS_DIR / "morphology_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = report.groupby("method")[
        [
            "processing_ms",
            "entropy",
            "black_pixels_percent",
            "black_ratio_change_pp",
            "removed_foreground_pixels",
            "added_foreground_pixels",
            "mean_absolute_change",
            "changed_pixels_percent",
        ]
    ].mean()

    summary.to_csv(
        STATISTICS_DIR / "morphology_summary.csv",
        encoding="utf-8-sig",
    )

    print("\nMethod Summary")
    print("-" * 60)

    print(summary.round(4).to_string())

    print(f"\nAnalyzed images: {len(samples)}")
    print(f"Compared methods: {len(METHODS)}")
    print(f"Experimental records: {len(report)}")

    print("\nMORPHOLOGY STATUS: PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
