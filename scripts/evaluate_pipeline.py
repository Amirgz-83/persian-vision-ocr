
"""
Persian Vision OCR
Pilot-scale preprocessing pipeline evaluation.

Author: Amirhossein Goudarzi
"""

import json
from time import perf_counter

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
    calculate_image_statistics,
)

from src.pipeline import preprocess_image
from src.presets import PIPELINE_PRESETS

from scripts.compare_filters import (
    calculate_pixel_change,
)


FIGURES_DIR = (
    RESULTS_ROOT / "figures" / "pipeline"
)

STATISTICS_DIR = (
    RESULTS_ROOT / "statistics" / "pipeline"
)

PILOT_PATH = (
    PROCESSED_DATA_DIR / "splits" / "pilot.csv"
)

VISUAL_SAMPLES_PATH = (
    RESULTS_ROOT
    / "statistics"
    / "image_analysis"
    / "image_statistics.csv"
)

TIMING_REPETITIONS = 20


def benchmark_pipeline(image, config):
    """Return output and median execution time."""

    preprocess_image(image, config)

    timings = []

    for _ in range(TIMING_REPETITIONS):

        start = perf_counter()

        result = preprocess_image(
            image,
            config,
        )

        elapsed = perf_counter() - start

        timings.append(elapsed * 1000)

    return result, float(np.median(timings))


def save_comparison(image_id, background, images):
    """Save comparisons for all pipeline presets."""

    figure, axes = plt.subplots(
        len(images),
        1,
        figsize=(14, 24),
    )

    for axis, (name, image) in zip(
        axes,
        images.items(),
    ):

        if image.ndim == 3:

            rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB,
            )

            axis.imshow(
                rgb,
                interpolation="nearest",
            )

        else:

            axis.imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=255,
                interpolation="nearest",
            )

        axis.set_title(name)
        axis.axis("off")

    figure.suptitle(
        f"Pipeline Comparison | Image {image_id} "
        f"| {background}",
        fontsize=16,
    )

    figure.tight_layout()

    output_path = (
        FIGURES_DIR
        / f"image_{image_id:05d}_pipeline.png"
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def main():

    print("=" * 60)
    print("PERSIAN VISION OCR")
    print("Pilot Pipeline Evaluation")
    print("=" * 60)

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    STATISTICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pilot = pd.read_csv(PILOT_PATH)

    if len(pilot) != 100:
        raise ValueError(
            "Expected exactly 100 pilot samples."
        )

    if pilot["image_id"].duplicated().any():
        raise ValueError(
            "Duplicate pilot image IDs."
        )

    visual_ids = set(
        pd.read_csv(VISUAL_SAMPLES_PATH)["image_id"]
    )

    if not visual_ids.issubset(
        set(pilot["image_id"])
    ):
        raise ValueError(
            "Visual samples must belong to pilot."
        )

    dataset = load_dataset()

    samples = pilot[
        ["image_id", "background_group"]
    ].merge(
        dataset,
        on="image_id",
        how="left",
        validate="one_to_one",
    )

    if samples["image_path"].isna().any():
        raise ValueError("Missing pilot images.")

    records = []

    total_images = len(samples)

    print(f"Pilot images: {total_images}")
    print(f"Pipeline presets: {len(PIPELINE_PRESETS)}")

    for index, (_, row) in enumerate(
        samples.iterrows(),
        start=1,
    ):

        image_id = int(row["image_id"])

        image = load_image(
            row["image_path"]
        )

        gray = to_grayscale(image)

        original = image.copy()

        visual_outputs = {}

        for name, config in PIPELINE_PRESETS.items():

            processed, latency = benchmark_pipeline(
                image,
                config,
            )

            if processed.shape[:2] != image.shape[:2]:
                raise RuntimeError(
                    "Spatial dimensions changed."
                )

            if processed.dtype != np.uint8:
                raise RuntimeError(
                    "Invalid image dtype."
                )

            if not np.array_equal(image, original):
                raise RuntimeError(
                    "Original image was modified."
                )

            if name == "P00_raw":

                if not np.array_equal(image, processed):
                    raise RuntimeError(
                        "Raw baseline was modified."
                    )

            if config.thresholding != "none":

                if not np.isin(
                    processed,
                    [0, 255],
                ).all():
                    raise RuntimeError(
                        "Invalid binary output."
                    )

            statistics = calculate_image_statistics(
                processed
            )

            processed_gray = to_grayscale(
                processed
            )

            changes = calculate_pixel_change(
                gray,
                processed_gray,
            )

            records.append({
                "image_id": image_id,
                "background_group": row[
                    "background_group"
                ],
                "background_type": row["background"],
                "font": row["font"],
                "font_size": int(row["font_size"]),
                "pipeline": name,
                "processing_ms": latency,
                "output_channels": (
                    1 if processed.ndim == 2 else 3
                ),
                "output_memory_bytes": int(
                    processed.nbytes
                ),
                "is_binary": bool(
                    processed.ndim == 2
                    and np.isin(
                        processed,
                        [0, 255],
                    ).all()
                ),
                **statistics,
                **changes,
            })

            if image_id in visual_ids:

                visual_outputs[name] = processed

        if visual_outputs:

            save_comparison(
                image_id,
                row["background_group"],
                visual_outputs,
            )

        if index % 10 == 0:

            print(
                f"Processed {index} / "
                f"{total_images} pilot images"
            )

    report = pd.DataFrame(records)

    expected_records = (
        total_images * len(PIPELINE_PRESETS)
    )

    if len(report) != expected_records:
        raise RuntimeError(
            "Unexpected experimental record count."
        )

    if report.duplicated(
        ["image_id", "pipeline"]
    ).any():
        raise RuntimeError(
            "Duplicate experimental records."
        )

    report.to_csv(
        STATISTICS_DIR / "pipeline_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metrics = [
        "processing_ms",
        "entropy",
        "standard_deviation",
        "mean_absolute_change",
        "changed_pixels_percent",
        "output_memory_bytes",
    ]

    summary = report.groupby(
        "pipeline"
    )[metrics].mean()

    summary.to_csv(
        STATISTICS_DIR / "pipeline_summary.csv",
        encoding="utf-8-sig",
    )

    background_summary = report.groupby(
        ["pipeline", "background_group"]
    )[metrics].mean()

    background_summary.to_csv(
        STATISTICS_DIR
        / "pipeline_background_summary.csv",
        encoding="utf-8-sig",
    )

    configurations = {
        name: config.to_dict()
        for name, config in PIPELINE_PRESETS.items()
    }

    with (
        STATISTICS_DIR / "pipeline_configurations.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            configurations,
            file,
            indent=4,
        )

    print("\nPipeline Summary")
    print("-" * 60)

    print(
        summary[
            [
                "processing_ms",
                "entropy",
                "mean_absolute_change",
            ]
        ].round(4).to_string()
    )

    print("\nIntegrity Checks")
    print("-" * 60)
    print("Original image preservation: PASSED")
    print("Raw baseline preservation: PASSED")
    print("Spatial dimensions: PASSED")
    print("Output data types: PASSED")
    print("Binary output validation: PASSED")
    print("Experimental record count: PASSED")

    print(f"\nProcessed images: {total_images}")
    print(f"Pipeline presets: {len(PIPELINE_PRESETS)}")
    print(f"Experimental records: {len(report)}")

    print(f"\nFigures directory: {FIGURES_DIR}")
    print(f"Statistics directory: {STATISTICS_DIR}")

    print("\nPIPELINE EVALUATION STATUS: PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
