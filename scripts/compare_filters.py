
"""
Persian Vision OCR
Comparative noise reduction experiment.

Author: Amirhossein Goudarzi
"""

from time import perf_counter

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
    gaussian_filter,
    median_filter,
    bilateral_filter,
    calculate_image_statistics,
)


FIGURES_DIR = (
    RESULTS_ROOT / "figures" / "noise_reduction"
)

STATISTICS_DIR = (
    RESULTS_ROOT / "statistics" / "noise_reduction"
)

SAMPLES_PATH = (
    RESULTS_ROOT
    / "statistics"
    / "image_analysis"
    / "image_statistics.csv"
)

TIMING_REPETITIONS = 20


METHODS = {
    "grayscale": to_grayscale,
    "gaussian": gaussian_filter,
    "median": median_filter,
    "bilateral": bilateral_filter,
}


def benchmark_method(method, image):
    """Measure median processing time."""

    # Warm up the implementation.
    method(image)

    timings = []

    for _ in range(TIMING_REPETITIONS):

        start = perf_counter()

        processed = method(image)

        elapsed = perf_counter() - start

        timings.append(elapsed * 1000)

    return processed, float(np.median(timings))


def calculate_pixel_change(original, processed):
    """Measure changes relative to the grayscale input."""

    difference = np.abs(
        original.astype(np.float32)
        - processed.astype(np.float32)
    )

    return {
        "mean_absolute_change": float(
            difference.mean()
        ),
        "changed_pixels_percent": float(
            np.count_nonzero(difference)
            / difference.size
            * 100
        ),
    }


def save_comparison(image_id, background, images):
    """Save a side-by-side methodological comparison."""

    figure, axes = plt.subplots(
        len(images),
        1,
        figsize=(14, 6),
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

        axis.set_title(name.title())

        axis.axis("off")

    figure.suptitle(
        f"Noise Reduction | Image {image_id} "
        f"| {background}"
    )

    figure.tight_layout()

    output_path = (
        FIGURES_DIR
        / f"image_{image_id:05d}_filters.png"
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
    print("Comparative Noise Reduction")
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

        image = load_image(row["image_path"])

        gray = to_grayscale(image)

        comparisons = {}

        print("\n" + "-" * 60)
        print(f"Image ID: {image_id}")
        print(
            f"Background: {row['background_group']}"
        )
        print(f"Noise label: {row['background']}")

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

            records.append({
                "image_id": image_id,
                "background_group": row[
                    "background_group"
                ],
                "background_type": row["background"],
                "method": name,
                "processing_ms": latency,
                **statistics,
                **changes,
            })

            print(
                f"{name:10s} | "
                f"Entropy: {statistics['entropy']:.4f} | "
                f"Change: "
                f"{changes['mean_absolute_change']:.4f} | "
                f"Time: {latency:.4f} ms"
            )

        save_comparison(
            image_id,
            row["background_group"],
            comparisons,
        )

    report = pd.DataFrame(records)

    report.to_csv(
        STATISTICS_DIR / "filter_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = report.groupby("method")[
        [
            "processing_ms",
            "entropy",
            "standard_deviation",
            "mean_absolute_change",
            "changed_pixels_percent",
        ]
    ].mean()

    summary.to_csv(
        STATISTICS_DIR / "filter_summary.csv",
        encoding="utf-8-sig",
    )

    print("\nMethod Summary")
    print("-" * 60)

    print(summary.round(4).to_string())

    print(f"\nAnalyzed images: {len(samples)}")
    print(f"Compared methods: {len(METHODS)}")
    print(f"Experimental records: {len(report)}")

    print("\nNOISE REDUCTION STATUS: PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
