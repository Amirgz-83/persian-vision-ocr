"""Evaluate image upscaling effects on Persian OCR accuracy."""

import json
import random
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import RESULTS_ROOT
from src.preprocessing import load_image
from src.resizing import upscale_image
from src.ocr import OCRConfig, TesseractOCR
from src.metrics import (
    calculate_ocr_metrics,
    prepare_evaluation_text,
)

from scripts.evaluate_preprocessing_ocr import (
    load_pilot_samples,
    benchmark_ocr,
    compare_historical_baseline,
    add_paired_differences,
    build_summary,
    verify_checksum,
    PILOT_PATH,
    BASELINE_PATH,
    EXPECTED_PILOT_SHA256,
    EXPECTED_MODEL_SHA256,
    EXPECTED_BASELINE_SHA256,
    OCR_REPETITIONS,
)


OUTPUT_DIR = (
    RESULTS_ROOT / "statistics" / "upscaling"
)

FIGURE_DIR = (
    RESULTS_ROOT / "figures" / "upscaling"
)

CONFIGURATIONS = {
    "P00_raw": 1,
    "U01_cubic_2x": 2,
    "U02_cubic_3x": 3,
}

PSM_MODES = [6, 7]
RANDOM_SEED = 42
RESIZE_REPETITIONS = 20
EXPECTED_RECORDS = 600


def benchmark_resize(image, scale):
    """Measure median resizing latency."""

    expected = upscale_image(image, scale)

    durations = []

    for _ in range(RESIZE_REPETITIONS):
        start = perf_counter()

        result = upscale_image(image, scale)

        durations.append(
            (perf_counter() - start) * 1000
        )

        if not np.array_equal(result, expected):
            raise RuntimeError(
                "Inconsistent resizing output."
            )

    return expected, float(np.median(durations))


def evaluate_samples(engine, samples):
    """Evaluate every image, scale, and PSM."""

    records = []
    rng = random.Random(RANDOM_SEED)

    for index, (_, row) in enumerate(
        samples.iterrows(),
        start=1,
    ):
        image = load_image(row["image_path"])
        original = image.copy()

        reference = row["ground_truth"]

        names = list(CONFIGURATIONS)
        rng.shuffle(names)

        for name in names:
            scale = CONFIGURATIONS[name]

            processed, resize_ms = benchmark_resize(
                image,
                scale,
            )

            expected_shape = (
                image.shape[0] * scale,
                image.shape[1] * scale,
            )

            if processed.shape[:2] != expected_shape:
                raise RuntimeError(
                    "Unexpected resized dimensions."
                )

            if scale == 1:
                if not np.array_equal(image, processed):
                    raise RuntimeError(
                        "Raw image changed."
                    )

            modes = PSM_MODES.copy()
            rng.shuffle(modes)

            for psm in modes:
                config = OCRConfig(psm=psm)

                (
                    prediction,
                    ocr_ms,
                    consistent,
                    warmup_consistent,
                ) = benchmark_ocr(
                    engine,
                    processed,
                    config,
                )

                metrics = calculate_ocr_metrics(
                    reference,
                    prediction,
                )

                records.append({
                    "image_id": int(row["image_id"]),
                    "background_group": row[
                        "background_group"
                    ],
                    "background_type": row["background"],
                    "font": row["font"],
                    "font_size": int(row["font_size"]),
                    "distortion": row["distortion"],
                    "blur": row["blur"],
                    "psm": psm,
                    "oem": config.oem,
                    "language": config.language,
                    "preprocessing": name,
                    "scale": scale,
                    "height": processed.shape[0],
                    "width": processed.shape[1],
                    "reference": reference,
                    "prediction": prediction,
                    "preprocessing_ms": resize_ms,
                    "processing_ms": ocr_ms,
                    "estimated_pipeline_ms": (
                        resize_ms + ocr_ms
                    ),
                    "prediction_consistent": consistent,
                    "warmup_consistent": warmup_consistent,
                    "exact_match": (
                        prepare_evaluation_text(reference)
                        ==
                        prepare_evaluation_text(prediction)
                    ),
                    **metrics,
                })

            if not np.array_equal(image, original):
                raise RuntimeError(
                    "Original image was modified."
                )

        if index % 10 == 0:
            print(
                f"Processed {index}/{len(samples)} images"
                f" | Records: {len(records)}",
                flush=True,
            )

    return pd.DataFrame(records).sort_values(
        ["image_id", "psm", "preprocessing"]
    ).reset_index(drop=True)


def validate_results(report):
    """Validate experimental coverage and metric integrity."""

    if len(report) != EXPECTED_RECORDS:
        raise RuntimeError("Incorrect record count.")

    if report.duplicated([
        "image_id", "psm", "preprocessing"
    ]).any():
        raise RuntimeError("Duplicate records.")

    groups = report.groupby(
        ["psm", "preprocessing"]
    ).size()

    if len(groups) != 6 or not groups.eq(100).all():
        raise RuntimeError("Incomplete groups.")

    for unit in ["character", "word"]:
        errors = (
            report[f"{unit}_substitutions"]
            + report[f"{unit}_deletions"]
            + report[f"{unit}_insertions"]
        )

        if not errors.eq(
            report[f"{unit}_errors"]
        ).all():
            raise RuntimeError("Invalid error totals.")

    print("Experimental coverage: PASSED")
    print("Metric decomposition: PASSED")


def generate_figures(summary, background_summary):
    """Generate comparative research figures."""

    plots = [
        (
            "corpus_cer_percent",
            "Corpus CER (%)",
            "upscaling_cer.png",
        ),
        (
            "corpus_wer_percent",
            "Corpus WER (%)",
            "upscaling_wer.png",
        ),
        (
            "mean_estimated_pipeline_ms",
            "Estimated Pipeline Latency (ms)",
            "upscaling_latency.png",
        ),
    ]

    for column, ylabel, filename in plots:
        pivot = summary.pivot(
            index="preprocessing",
            columns="psm",
            values=column,
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(10, 6),
            rot=0,
        )

        ax.set_title("Image Upscaling Experiment")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Configuration")
        ax.grid(axis="y", alpha=0.25)

        fig = ax.get_figure()
        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR / filename,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

    for psm in PSM_MODES:
        subset = background_summary[
            background_summary["psm"] == psm
        ]

        pivot = subset.pivot(
            index="preprocessing",
            columns="background_group",
            values="corpus_cer_percent",
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(10, 6),
            rot=0,
        )

        ax.set_title(
            f"Upscaling by Background — PSM {psm}"
        )
        ax.set_ylabel("Corpus CER (%)")
        ax.grid(axis="y", alpha=0.25)

        fig = ax.get_figure()
        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR
            / f"upscaling_background_psm_{psm}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


def main():
    print("=" * 70)
    print("PERSIAN OCR — PILOT UPSCALING EXPERIMENT")
    print("=" * 70)

    samples = load_pilot_samples()

    verify_checksum(
        BASELINE_PATH,
        EXPECTED_BASELINE_SHA256,
        "Historical baseline",
    )

    engine = TesseractOCR()

    model_path = (
        engine.tessdata_path / "fas.traineddata"
    )

    verify_checksum(
        model_path,
        EXPECTED_MODEL_SHA256,
        "Persian model",
    )

    version = engine.get_version()

    if "fas" not in engine.get_languages():
        raise RuntimeError("Persian model unavailable.")

    print(f"OCR engine: {version}")
    print(f"Pilot images: {len(samples)}")
    print(f"Configurations: {CONFIGURATIONS}")
    print(f"Expected observations: {EXPECTED_RECORDS}")

    start = perf_counter()

    report = evaluate_samples(engine, samples)

    validate_results(report)

    comparison = compare_historical_baseline(report)

    report = add_paired_differences(report)

    summary = build_summary(
        report,
        ["psm", "preprocessing"],
    )

    background_summary = build_summary(
        report,
        ["psm", "preprocessing", "background_group"],
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    tables = {
        "upscaling_results.csv": report,
        "upscaling_summary.csv": summary,
        "upscaling_background_summary.csv":
            background_summary,
        "upscaling_baseline_comparison.csv":
            comparison,
    }

    for filename, table in tables.items():
        table.to_csv(
            OUTPUT_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

    generate_figures(summary, background_summary)

    for path, checksum, label in [
        (
            PILOT_PATH,
            EXPECTED_PILOT_SHA256,
            "Final pilot manifest",
        ),
        (
            BASELINE_PATH,
            EXPECTED_BASELINE_SHA256,
            "Final historical baseline",
        ),
        (
            model_path,
            EXPECTED_MODEL_SHA256,
            "Final Persian model",
        ),
    ]:
        verify_checksum(path, checksum, label)

    elapsed_seconds = perf_counter() - start

    settings = {
        "experiment": "Pilot image upscaling",
        "experiment_type": "Post-pilot exploratory extension",
        "dataset_partition": "pilot",
        "images": len(samples),
        "observations": len(report),
        "configurations": CONFIGURATIONS,
        "interpolation": "INTER_CUBIC",
        "opencv_version": cv2.__version__,
        "engine_version": str(version),
        "psm_modes": PSM_MODES,
        "oem": 1,
        "language": "fas",
        "text_normalization": False,
        "random_seed": RANDOM_SEED,
        "ocr_repetitions": OCR_REPETITIONS,
        "ocr_warmup_repetitions": 1,
        "resize_repetitions": RESIZE_REPETITIONS,
        "pilot_sha256": EXPECTED_PILOT_SHA256,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "baseline_sha256": EXPECTED_BASELINE_SHA256,
        "historical_prediction_matches": int(
            comparison["prediction_match"].sum()
        ),
        "consistent_predictions": int(
            report["prediction_consistent"].sum()
        ),
        "warmup_consistent_predictions": int(
            report["warmup_consistent"].sum()
        ),
        "elapsed_seconds": elapsed_seconds,
    }

    with (
        OUTPUT_DIR / "upscaling_configurations.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(settings, file, indent=4)

    columns = [
        "psm",
        "preprocessing",
        "corpus_cer_percent",
        "corpus_wer_percent",
        "cer_delta_pp",
        "cer_improved_images",
        "cer_worsened_images",
        "mean_estimated_pipeline_ms",
        "empty_predictions",
    ]

    print("\nUPSCALING SUMMARY")

    print(
        summary[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nBACKGROUND SUMMARY")

    print(
        background_summary[
            ["background_group"] + columns
        ]
        .round(6)
        .to_string(index=False)
    )

    print("\nEXPERIMENT VALIDATION")
    print(f"Observations: {len(report)}")
    print(f"Summary groups: {len(summary)}")
    print(f"Background groups: {len(background_summary)}")

    print(
        "Consistent predictions: "
        f"{report['prediction_consistent'].sum()}"
        f"/{len(report)}"
    )

    print(
        "Warm-up consistent predictions: "
        f"{report['warmup_consistent'].sum()}"
        f"/{len(report)}"
    )

    print(f"Elapsed seconds: {elapsed_seconds:.2f}")
    print(f"Statistics: {OUTPUT_DIR}")
    print(f"Figures: {FIGURE_DIR}")

    print("\nUPSCALING EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()