
"""
Persian Vision OCR
Comparative page segmentation experiment.

Author: Amirhossein Goudarzi
"""

import json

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
from src.preprocessing import load_image
from src.pipeline import preprocess_image
from src.presets import get_preset

from src.ocr import OCRConfig, TesseractOCR
from src.metrics import calculate_ocr_metrics


PSM_MODES = [6, 7, 13]

REPETITIONS = 3

SAMPLE_IDS = [
    4809,
    21969,
    17387,
    14679,
    25826,
    6168,
]

STATISTICS_DIR = (
    RESULTS_ROOT / "statistics" / "psm"
)

FIGURES_DIR = (
    RESULTS_ROOT / "figures" / "psm"
)


def summarize_results(report):
    """Calculate corpus-level recognition metrics."""

    records = []

    for psm, group in report.groupby("psm"):

        char_errors = int(
            group["character_errors"].sum()
        )

        ref_chars = int(
            group["reference_characters"].sum()
        )

        word_errors = int(
            group["word_errors"].sum()
        )

        ref_words = int(
            group["reference_words"].sum()
        )

        records.append({
            "psm": int(psm),
            "images": len(group),

            "character_errors": char_errors,
            "reference_characters": ref_chars,

            "word_errors": word_errors,
            "reference_words": ref_words,

            "corpus_cer_percent": (
                char_errors / ref_chars * 100
            ),

            "corpus_wer_percent": (
                word_errors / ref_words * 100
            ),

            "mean_image_cer_percent": float(
                group["cer_percent"].mean()
            ),

            "mean_image_wer_percent": float(
                group["wer_percent"].mean()
            ),

            "mean_processing_ms": float(
                group["processing_ms"].mean()
            ),

            "empty_predictions": int(
                group["empty_prediction"].sum()
            ),

            "consistent_predictions": int(
                group["prediction_consistent"].sum()
            ),
        })

    return pd.DataFrame(records)


def save_figures(summary):
    """Save recognition metrics and latency charts."""

    labels = [
        f"PSM {psm}"
        for psm in summary["psm"]
    ]

    x = np.arange(len(labels))

    figure, axis = plt.subplots(
        figsize=(9, 6)
    )

    width = 0.35

    axis.bar(
        x - width / 2,
        summary["corpus_cer_percent"],
        width,
        label="CER",
        color="#3976AF",
    )

    axis.bar(
        x + width / 2,
        summary["corpus_wer_percent"],
        width,
        label="WER",
        color="#D97706",
    )

    axis.set_xticks(x, labels)
    axis.set_ylabel("Error Rate (%)")
    axis.set_title("Page Segmentation Error Rates")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)

    figure.tight_layout()

    figure.savefig(
        FIGURES_DIR / "psm_error_rates.png",
        dpi=300,
    )

    plt.close(figure)

    figure, axis = plt.subplots(
        figsize=(9, 5)
    )

    axis.bar(
        labels,
        summary["mean_processing_ms"],
        color="#3976AF",
    )

    axis.set_ylabel("Processing Time (ms)")
    axis.set_title("Page Segmentation OCR Latency")
    axis.grid(axis="y", alpha=0.25)

    figure.tight_layout()

    figure.savefig(
        FIGURES_DIR / "psm_latency.png",
        dpi=300,
    )

    plt.close(figure)


def main():

    print("=" * 60)
    print("PERSIAN VISION OCR")
    print("Comparative Page Segmentation")
    print("=" * 60)

    STATISTICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    engine = TesseractOCR()

    version = engine.get_version()

    languages = engine.get_languages()

    if "fas" not in languages:
        raise RuntimeError(
            "Persian model is unavailable."
        )

    print(f"Engine: {version}")
    print(f"Languages: {languages}")

    pilot = pd.read_csv(
        PROCESSED_DATA_DIR / "splits" / "pilot.csv"
    )

    if not set(SAMPLE_IDS).issubset(
        set(pilot["image_id"])
    ):
        raise ValueError(
            "Selected images must belong to pilot."
        )

    dataset = load_dataset()

    samples = pilot.loc[
        pilot["image_id"].isin(SAMPLE_IDS),
        ["image_id", "background_group"],
    ].merge(
        dataset,
        on="image_id",
        how="left",
        validate="one_to_one",
    )

    if len(samples) != len(SAMPLE_IDS):
        raise RuntimeError(
            "Unexpected sample count."
        )

    if samples["image_path"].isna().any():
        raise ValueError(
            "Missing image paths."
        )

    records = []

    for _, row in samples.iterrows():

        image_id = int(row["image_id"])

        image = load_image(
            row["image_path"]
        )

        original = image.copy()

        processed = preprocess_image(
            image,
            get_preset("P00_raw"),
        )

        if not np.array_equal(image, processed):
            raise RuntimeError(
                "Raw baseline was modified."
            )

        reference = row["ground_truth"]

        print("\n" + "-" * 60)
        print(f"Image ID: {image_id}")
        print(
            f"Background: {row['background_group']}"
        )

        for psm in PSM_MODES:

            config = OCRConfig(psm=psm)

            # Warm-up execution.
            engine.recognize(processed, config)

            results = [
                engine.recognize(processed, config)
                for _ in range(REPETITIONS)
            ]

            prediction = results[0].text

            consistent = all(
                result.text == prediction
                for result in results
            )

            latency = float(np.median([
                result.processing_ms
                for result in results
            ]))

            metrics = calculate_ocr_metrics(
                reference,
                prediction,
            )

            records.append({
                "image_id": image_id,

                "background_group": row[
                    "background_group"
                ],

                "background_type": row["background"],
                "font": row["font"],

                "psm": psm,
                "oem": config.oem,
                "language": config.language,

                "preprocessing": "P00_raw",

                "reference": reference,
                "prediction": prediction,

                "processing_ms": latency,

                "prediction_consistent": consistent,

                **metrics,
            })

            print(
                f"PSM {psm:2d} | "
                f"CER: {metrics['cer_percent']:.4f}% | "
                f"WER: {metrics['wer_percent']:.4f}% | "
                f"Time: {latency:.4f} ms | "
                f"Consistent: {consistent}"
            )

        if not np.array_equal(image, original):
            raise RuntimeError(
                "Original image was modified."
            )

    report = pd.DataFrame(records)

    expected_records = (
        len(SAMPLE_IDS) * len(PSM_MODES)
    )

    if len(report) != expected_records:
        raise RuntimeError(
            "Unexpected experimental record count."
        )

    if report.duplicated(
        ["image_id", "psm"]
    ).any():
        raise RuntimeError(
            "Duplicate experimental records."
        )

    report.to_csv(
        STATISTICS_DIR / "psm_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = summarize_results(report)

    summary.to_csv(
        STATISTICS_DIR / "psm_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    settings = {
        "engine_version": version,
        "language": "fas",
        "oem": 1,
        "psm_modes": PSM_MODES,
        "sample_ids": SAMPLE_IDS,
        "preprocessing": "P00_raw",
        "normalization": False,
        "timeout_seconds": 30,
        "timed_repetitions": REPETITIONS,
        "warmup_repetitions": 1,
        "accuracy_prediction": "first_timed_run",
    }

    with (
        STATISTICS_DIR / "psm_configurations.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(settings, file, indent=4)

    save_figures(summary)

    print("\nPSM Summary")
    print("-" * 60)

    print(
        summary.round(4).to_string(index=False)
    )

    print("\nIntegrity Checks")
    print("-" * 60)

    print("Pilot membership: PASSED")
    print("Raw baseline preservation: PASSED")
    print("Original image preservation: PASSED")
    print("Record count validation: PASSED")

    print(f"\nAnalyzed images: {len(samples)}")
    print(f"Compared PSM modes: {len(PSM_MODES)}")
    print(f"Experimental records: {len(report)}")

    print(
        "Consistent predictions: "
        f"{report['prediction_consistent'].sum()}"
        f" / {len(report)}"
    )

    print("\nPSM EXPERIMENT STATUS: COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
