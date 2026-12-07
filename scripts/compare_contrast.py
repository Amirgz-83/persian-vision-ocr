
"""
Persian Vision OCR
Comparative contrast enhancement experiment.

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
    histogram_equalization,
    clahe_enhancement,
    calculate_histogram,
    calculate_image_statistics,
)

from scripts.compare_filters import (
    benchmark_method,
    calculate_pixel_change,
)


FIGURES_DIR = (
    RESULTS_ROOT / "figures" / "contrast_enhancement"
)

STATISTICS_DIR = (
    RESULTS_ROOT / "statistics" / "contrast_enhancement"
)

SAMPLES_PATH = (
    RESULTS_ROOT
    / "statistics"
    / "image_analysis"
    / "image_statistics.csv"
)


METHODS = {
    "grayscale": to_grayscale,
    "histogram_equalization": histogram_equalization,
    "clahe": clahe_enhancement,
}


def save_comparison(
    image_id,
    background,
    images,
):
    """Save image and histogram comparisons."""

    figure, axes = plt.subplots(
        len(images),
        2,
        figsize=(16, 8),
        gridspec_kw={
            "width_ratios": [3, 2],
        },
    )

    for index, (name, image) in enumerate(
        images.items()
    ):

        title = name.replace("_", " ").title()

        image_axis = axes[index, 0]
        hist_axis = axes[index, 1]

        image_axis.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255,
            interpolation="nearest",
        )

        image_axis.set_title(title)
        image_axis.axis("off")

        histogram = calculate_histogram(image)

        hist_axis.plot(
            np.arange(256),
            histogram,
            color="#3976AF",
        )

        hist_axis.set_xlim(0, 255)

        hist_axis.set_title(
            f"{title} Histogram"
        )

        hist_axis.set_xlabel("Pixel Intensity")
        hist_axis.set_ylabel("Frequency")

        hist_axis.grid(
            alpha=0.25,
            linestyle="--",
        )

    figure.suptitle(
        f"Contrast Enhancement | "
        f"Image {image_id} | {background}",
        fontsize=15,
    )

    figure.tight_layout()

    output_path = (
        FIGURES_DIR
        / f"image_{image_id:05d}_contrast.png"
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
    print("Comparative Contrast Enhancement")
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

        comparisons = {}

        print("\n" + "-" * 60)
        print(f"Image ID: {image_id}")
        print(f"Background: {row['background_group']}")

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

            comparisons[name] = processed

            statistics = calculate_image_statistics(
                processed
            )

            changes = calculate_pixel_change(
                gray,
                processed,
            )

            # RMS contrast corresponds to intensity
            # standard deviation in this experiment.
            rms_contrast = float(
                processed.astype(np.float64).std()
            )

            records.append({
                "image_id": image_id,
                "background_group": row[
                    "background_group"
                ],
                "method": name,
                "processing_ms": latency,
                "rms_contrast": rms_contrast,
                **statistics,
                **changes,
            })

            print(
                f"{name:24s} | "
                f"Mean: {statistics['mean']:.4f} | "
                f"Contrast: {rms_contrast:.4f} | "
                f"Entropy: {statistics['entropy']:.4f} | "
                f"Time: {latency:.4f} ms"
            )

        save_comparison(
            image_id,
            row["background_group"],
            comparisons,
        )

    report = pd.DataFrame(records)

    report.to_csv(
        STATISTICS_DIR / "contrast_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = report.groupby("method")[
        [
            "processing_ms",
            "mean",
            "rms_contrast",
            "entropy",
            "mean_absolute_change",
            "changed_pixels_percent",
        ]
    ].mean()

    summary.to_csv(
        STATISTICS_DIR / "contrast_summary.csv",
        encoding="utf-8-sig",
    )

    print("\nMethod Summary")
    print("-" * 60)

    print(summary.round(4).to_string())

    print(f"\nAnalyzed images: {len(samples)}")
    print(f"Compared methods: {len(METHODS)}")
    print(f"Experimental records: {len(report)}")

    print("\nCONTRAST ENHANCEMENT STATUS: PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
