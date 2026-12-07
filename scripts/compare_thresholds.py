
"""
Persian Vision OCR
Comparative image binarization experiment.

Author: Amirhossein Goudarzi
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import RESULTS_ROOT
from src.dataset import load_dataset

from src.preprocessing import (
    load_image,
    to_grayscale,
    fixed_threshold,
    otsu_threshold,
    adaptive_mean_threshold,
    adaptive_gaussian_threshold,
    calculate_image_statistics,
)

from scripts.compare_filters import (
    benchmark_method,
    calculate_pixel_change,
)


FIGURES_DIR = (
    RESULTS_ROOT / "figures" / "binarization"
)

STATISTICS_DIR = (
    RESULTS_ROOT / "statistics" / "binarization"
)

SAMPLES_PATH = (
    RESULTS_ROOT
    / "statistics"
    / "image_analysis"
    / "image_statistics.csv"
)


def otsu_binary(image):
    """Return only the binary output of Otsu."""

    return otsu_threshold(image)[1]


METHODS = {
    "grayscale": to_grayscale,
    "fixed": fixed_threshold,
    "otsu": otsu_binary,
    "adaptive_mean": adaptive_mean_threshold,
    "adaptive_gaussian": adaptive_gaussian_threshold,
}


def save_comparison(
    image_id,
    background,
    images,
    otsu_value,
):
    """Save comparative binarization figures."""

    figure, axes = plt.subplots(
        len(images),
        1,
        figsize=(14, 8),
    )

    for axis, (name, image) in zip(
        axes,
        images.items(),
    ):

        title = name.replace("_", " ").title()

        if name == "otsu":
            title += f" | T = {otsu_value:.0f}"

        axis.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255,
            interpolation="nearest",
        )

        axis.set_title(title)
        axis.axis("off")

    figure.suptitle(
        f"Binarization | Image {image_id} "
        f"| {background}",
        fontsize=15,
    )

    figure.tight_layout()

    output_path = (
        FIGURES_DIR
        / f"image_{image_id:05d}_thresholds.png"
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
    print("Comparative Image Binarization")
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

        gray = to_grayscale(image)

        otsu_value, _ = otsu_threshold(gray)

        comparisons = {}

        print("\n" + "-" * 60)
        print(f"Image ID: {image_id}")
        print(
            f"Background: {row['background_group']}"
        )
        print(f"Otsu threshold: {otsu_value:.0f}")

        for name, method in METHODS.items():

            processed, latency = benchmark_method(
                method,
                gray,
            )

            if processed.shape != gray.shape:
                raise RuntimeError(
                    "Image dimensions changed."
                )

            if processed.dtype != np.uint8:
                raise RuntimeError(
                    "Invalid output data type."
                )

            is_binary = bool(
                np.isin(
                    processed,
                    [0, 255],
                ).all()
            )

            if name != "grayscale" and not is_binary:
                raise RuntimeError(
                    "Invalid binary image output."
                )

            comparisons[name] = processed

            statistics = calculate_image_statistics(
                processed
            )

            changes = calculate_pixel_change(
                gray,
                processed,
            )

            black_ratio = (
                np.count_nonzero(processed == 0)
                / processed.size
                * 100
            )

            white_ratio = (
                np.count_nonzero(processed == 255)
                / processed.size
                * 100
            )

            threshold_value = None

            if name == "fixed":
                threshold_value = 128

            elif name == "otsu":
                threshold_value = otsu_value

            records.append({
                "image_id": image_id,
                "background_group": row[
                    "background_group"
                ],
                "background_type": row["background"],
                "method": name,
                "processing_ms": latency,
                "threshold_value": threshold_value,
                "is_binary": is_binary,
                "black_pixels_percent": float(
                    black_ratio
                ),
                "white_pixels_percent": float(
                    white_ratio
                ),
                **statistics,
                **changes,
            })

            print(
                f"{name:20s} | "
                f"Black: {black_ratio:.4f}% | "
                f"Entropy: {statistics['entropy']:.4f} | "
                f"Time: {latency:.4f} ms"
            )

        save_comparison(
            image_id,
            row["background_group"],
            comparisons,
            otsu_value,
        )

    report = pd.DataFrame(records)

    report.to_csv(
        STATISTICS_DIR / "threshold_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = report.groupby("method")[
        [
            "processing_ms",
            "entropy",
            "black_pixels_percent",
            "white_pixels_percent",
            "mean_absolute_change",
            "changed_pixels_percent",
        ]
    ].mean()

    summary.to_csv(
        STATISTICS_DIR / "threshold_summary.csv",
        encoding="utf-8-sig",
    )

    otsu_report = report.loc[
        report["method"] == "otsu",
        [
            "image_id",
            "background_group",
            "threshold_value",
        ],
    ]

    otsu_report.to_csv(
        STATISTICS_DIR / "otsu_threshold_values.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nMethod Summary")
    print("-" * 60)

    print(summary.round(4).to_string())

    print("\nOtsu Threshold Values")
    print("-" * 60)

    print(
        otsu_report.to_string(index=False)
    )

    print(f"\nAnalyzed images: {len(samples)}")
    print(f"Compared methods: {len(METHODS)}")
    print(f"Experimental records: {len(report)}")

    print("\nBINARIZATION STATUS: PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
