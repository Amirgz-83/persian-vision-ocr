
"""
Persian Vision OCR
Scientific image and histogram analysis.

Author: Amirhossein Goudarzi
"""

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_DIR,
    RESULTS_ROOT,
)

from src.dataset import load_dataset

from src.preprocessing import (
    load_image,
    to_grayscale,
    calculate_histogram,
    calculate_image_statistics,
)


RANDOM_SEED = 42

SAMPLES_PER_GROUP = 2

OUTPUT_DIR = (
    RESULTS_ROOT
    / "figures"
    / "image_analysis"
)

STATISTICS_DIR = (
    RESULTS_ROOT
    / "statistics"
    / "image_analysis"
)


def analyze_channels(image: np.ndarray) -> dict:
    """Check whether BGR channels are identical."""

    if image.ndim == 2:
        return {
            "original_channels": 1,
            "identical_color_channels": None,
        }

    blue, green, red = cv2.split(image)

    identical = (
        np.array_equal(blue, green)
        and np.array_equal(green, red)
    )

    return {
        "original_channels": 3,
        "identical_color_channels": identical,
    }


def create_analysis_figure(
    image: np.ndarray,
    image_id: int,
    background: str,
) -> None:
    """Save image and histogram comparisons."""

    gray = to_grayscale(image)

    histogram = calculate_histogram(gray)

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(14, 8),
        gridspec_kw={
            "height_ratios": [1, 1, 2]
        },
    )

    # Display the original image.
    if image.ndim == 3:

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        axes[0].imshow(rgb)

    else:

        axes[0].imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255,
        )

    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Display the grayscale image.
    axes[1].imshow(
        gray,
        cmap="gray",
        vmin=0,
        vmax=255,
    )

    axes[1].set_title("Grayscale Image")
    axes[1].axis("off")

    # Display the intensity histogram.
    axes[2].plot(
        np.arange(256),
        histogram,
        color="#3976AF",
        linewidth=1.5,
    )

    axes[2].fill_between(
        np.arange(256),
        histogram,
        color="#3976AF",
        alpha=0.25,
    )

    axes[2].axvline(
        gray.mean(),
        color="#B45309",
        linestyle="--",
        label=f"Mean: {gray.mean():.2f}",
    )

    axes[2].set_title(
        "Grayscale Intensity Histogram"
    )

    axes[2].set_xlabel("Pixel Intensity")
    axes[2].set_ylabel("Pixel Frequency")
    axes[2].set_xlim(0, 255)

    axes[2].grid(
        alpha=0.25,
        linestyle="--",
    )

    axes[2].legend()

    figure.suptitle(
        f"Image ID: {image_id} | "
        f"Background: {background}",
        fontsize=16,
    )

    figure.tight_layout()

    output_path = (
        OUTPUT_DIR
        / f"image_{image_id:05d}_analysis.png"
    )

    figure.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)

    print(f"Saved figure: {output_path.name}")


def main() -> None:
    """Analyze selected pilot images."""

    print("=" * 60)
    print("PERSIAN VISION OCR")
    print("Scientific Image Analysis")
    print("=" * 60)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    STATISTICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = (
        PROCESSED_DATA_DIR
        / "splits"
        / "pilot.csv"
    )

    manifest = pd.read_csv(manifest_path)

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

    records = []

    for _, row in samples.iterrows():

        image_id = int(row["image_id"])

        image = load_image(
            row["image_path"]
        )

        gray = to_grayscale(image)

        histogram = calculate_histogram(gray)

        if int(histogram.sum()) != gray.size:
            raise RuntimeError(
                "Histogram pixel count mismatch."
            )

        statistics = calculate_image_statistics(
            gray
        )

        channels = analyze_channels(image)

        records.append({
            "image_id": image_id,
            "background_group": row[
                "background_group"
            ],
            "font": row["font"],
            **channels,
            **statistics,
        })

        print("\n" + "-" * 60)
        print(f"Image ID: {image_id}")
        print(
            f"Background: {row['background_group']}"
        )
        print(f"Channels: {channels}")
        print(
            f"Mean: {statistics['mean']:.4f}"
        )
        print(
            f"Std: {statistics['standard_deviation']:.4f}"
        )
        print(
            f"Entropy: {statistics['entropy']:.4f}"
        )
        print("Histogram validation: PASSED")

        create_analysis_figure(
            image,
            image_id,
            row["background_group"],
        )

    report = pd.DataFrame(records)

    report_path = (
        STATISTICS_DIR
        / "image_statistics.csv"
    )

    report.to_csv(
        report_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nAnalysis Summary")
    print("-" * 60)

    columns = [
        "image_id",
        "background_group",
        "mean",
        "standard_deviation",
        "entropy",
    ]

    print(
        report[columns].to_string(
            index=False
        )
    )

    print(f"\nAnalyzed images: {len(report)}")
    print(f"Figures directory: {OUTPUT_DIR}")
    print(f"Statistics file: {report_path}")

    print("\nIMAGE ANALYSIS STATUS: PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
