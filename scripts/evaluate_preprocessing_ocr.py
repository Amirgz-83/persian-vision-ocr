"""Evaluate preprocessing effects on Persian OCR accuracy."""

import hashlib
import json
import random
from time import perf_counter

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
from src.presets import PIPELINE_PRESETS, get_preset
from src.ocr import OCRConfig, TesseractOCR
from src.metrics import (
    calculate_ocr_metrics,
    prepare_evaluation_text,
)
from scripts.evaluate_baseline import aggregate_metrics


PILOT_PATH = (
    PROCESSED_DATA_DIR / "splits" / "pilot.csv"
)

BASELINE_PATH = (
    RESULTS_ROOT
    / "statistics"
    / "baseline"
    / "baseline_results.csv"
)

OUTPUT_DIR = (
    RESULTS_ROOT
    / "statistics"
    / "preprocessing_ocr"
)

FIGURE_DIR = (
    RESULTS_ROOT
    / "figures"
    / "preprocessing_ocr"
)

EXPECTED_PILOT_SHA256 = (
    "ccd9ccaddf0eb1b8a05547342fdc53d36"
    "b0c10285b408697869d1a30586554c8"
)

EXPECTED_MODEL_SHA256 = (
    "db1c0a91208aff00d3cf1ed2c1d23f764"
    "19afd5f024688b4f71adc3f2ce4a505"
)

EXPECTED_BASELINE_SHA256 = (
    "996ef4d0be770d2091e716bf270247608"
    "aec46ecc8f3a6674128f124f459b547"
)

PSM_MODES = [6, 7]
OCR_REPETITIONS = 3
PREPROCESSING_REPETITIONS = 20
RANDOM_SEED = 42

EXPECTED_IMAGES = 100
EXPECTED_PRESETS = 17
EXPECTED_RECORDS = 3400

EXPECTED_DISTRIBUTION = {
    "plain": 50,
    "noisy": 40,
    "texture": 10,
}


def sha256_file(path):
    """Return a file SHA-256 checksum."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_checksum(path, expected, label):
    """Validate a required experimental file."""
    actual = sha256_file(path)

    if actual != expected:
        raise RuntimeError(
            f"{label} checksum mismatch."
        )

    print(f"{label} SHA-256: PASSED")

    return actual


def load_pilot_samples():
    """Load the frozen pilot subset."""

    verify_checksum(
        PILOT_PATH,
        EXPECTED_PILOT_SHA256,
        "Pilot manifest",
    )

    pilot = pd.read_csv(
        PILOT_PATH,
        keep_default_na=False,
    )

    if len(pilot) != EXPECTED_IMAGES:
        raise RuntimeError(
            "Unexpected pilot sample count."
        )

    if pilot["image_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate pilot image IDs."
        )

    distribution = (
        pilot["background_group"]
        .value_counts()
        .to_dict()
    )

    if distribution != EXPECTED_DISTRIBUTION:
        raise RuntimeError(
            "Unexpected background distribution."
        )

    dataset = load_dataset()

    samples = pilot[
        ["image_id", "background_group"]
    ].merge(
        dataset,
        on="image_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not samples["_merge"].eq("both").all():
        raise RuntimeError(
            "Missing pilot dataset records."
        )

    if samples["image_path"].isna().any():
        raise RuntimeError(
            "Missing pilot image paths."
        )

    if samples["ground_truth"].str.strip().eq("").any():
        raise RuntimeError(
            "Empty reference text."
        )

    return samples.drop(
        columns="_merge"
    ).sort_values("image_id")


def benchmark_preprocessing(image, config):
    """Measure preprocessing latency and output stability."""

    processed = preprocess_image(image, config)

    durations = []

    for _ in range(PREPROCESSING_REPETITIONS):

        start = perf_counter()

        repeated = preprocess_image(image, config)

        elapsed_ms = (
            perf_counter() - start
        ) * 1000

        durations.append(elapsed_ms)

        if not np.array_equal(
            processed,
            repeated,
        ):
            raise RuntimeError(
                "Inconsistent preprocessing output."
            )

    if processed.shape[:2] != image.shape[:2]:
        raise RuntimeError(
            "Spatial dimensions changed."
        )

    if processed.dtype != np.uint8:
        raise RuntimeError(
            "Unexpected output data type."
        )

    if config.thresholding != "none":

        if not np.isin(
            processed, [0, 255]
        ).all():
            raise RuntimeError(
                "Expected a binary output image."
            )

    return processed, float(np.median(durations))


def benchmark_ocr(engine, image, config):
    """Perform warm-up and repeated OCR recognition."""

    warmup = engine.recognize(
        image,
        config,
    )

    results = [
        engine.recognize(image, config)
        for _ in range(OCR_REPETITIONS)
    ]

    prediction = results[0].text

    consistent = all(
        result.text == prediction
        for result in results
    )

    warmup_consistent = (
        warmup.text == prediction
    )

    latency_ms = float(
        np.median([
            result.processing_ms
            for result in results
        ])
    )

    return (
        prediction,
        latency_ms,
        consistent,
        warmup_consistent,
    )


def evaluate_samples(engine, samples):
    """Evaluate every image, preprocessing preset, and PSM."""

    records = []

    rng = random.Random(RANDOM_SEED)

    for index, (_, row) in enumerate(
        samples.iterrows(),
        start=1,
    ):

        image_id = int(row["image_id"])

        image = load_image(
            row["image_path"]
        )

        original = image.copy()

        reference = row["ground_truth"]

        preset_names = list(PIPELINE_PRESETS)

        rng.shuffle(preset_names)

        for preset_name in preset_names:

            preprocessing_config = get_preset(
                preset_name
            )

            processed, preprocessing_ms = (
                benchmark_preprocessing(
                    image,
                    preprocessing_config,
                )
            )

            if preset_name == "P00_raw":

                if not np.array_equal(
                    image,
                    processed,
                ):
                    raise RuntimeError(
                        "Raw image was modified."
                    )

            psm_modes = PSM_MODES.copy()

            rng.shuffle(psm_modes)

            for psm in psm_modes:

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

                exact_match = (
                    prepare_evaluation_text(reference)
                    ==
                    prepare_evaluation_text(prediction)
                )

                records.append({
                    "image_id": image_id,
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
                    "preprocessing": preset_name,
                    "reference": reference,
                    "prediction": prediction,
                    "preprocessing_ms": preprocessing_ms,
                    "processing_ms": ocr_ms,
                    "estimated_pipeline_ms": (
                        preprocessing_ms + ocr_ms
                    ),
                    "prediction_consistent": consistent,
                    "warmup_consistent": warmup_consistent,
                    "exact_match": exact_match,
                    **metrics,
                })

            if not np.array_equal(
                image,
                original,
            ):
                raise RuntimeError(
                    "Original image was modified."
                )

        if index % 5 == 0:

            print(
                f"Processed {index}/{len(samples)} images "
                f"| Records: {len(records)}",
                flush=True,
            )

    return pd.DataFrame(records).sort_values(
        ["image_id", "psm", "preprocessing"]
    ).reset_index(drop=True)


def validate_results(report):
    """Validate experimental coverage and error counts."""

    if len(report) != EXPECTED_RECORDS:
        raise RuntimeError(
            "Unexpected experimental record count."
        )

    keys = [
        "image_id",
        "psm",
        "preprocessing",
    ]

    if report.duplicated(keys).any():
        raise RuntimeError(
            "Duplicate experimental records."
        )

    groups = report.groupby(
        ["psm", "preprocessing"]
    ).size()

    if len(groups) != 34:
        raise RuntimeError(
            "Unexpected experimental group count."
        )

    if not groups.eq(EXPECTED_IMAGES).all():
        raise RuntimeError(
            "Incomplete experimental groups."
        )

    for unit in ["character", "word"]:

        calculated = (
            report[f"{unit}_substitutions"]
            + report[f"{unit}_deletions"]
            + report[f"{unit}_insertions"]
        )

        if not calculated.eq(
            report[f"{unit}_errors"]
        ).all():
            raise RuntimeError(
                f"Invalid {unit} error totals."
            )

    print("Experimental coverage: PASSED")
    print("Metric decomposition: PASSED")


def compare_historical_baseline(report):
    """Compare new raw predictions with historical OCR results."""

    verify_checksum(
        BASELINE_PATH,
        EXPECTED_BASELINE_SHA256,
        "Historical baseline",
    )

    historical = pd.read_csv(
        BASELINE_PATH,
        keep_default_na=False,
        encoding="utf-8-sig",
        dtype={
            "reference": str,
            "prediction": str,
        },
    )

    historical = historical[
        historical["psm"].isin(PSM_MODES)
    ]

    raw = report[
        report["preprocessing"] == "P00_raw"
    ]

    compared = raw.merge(
        historical,
        on=["image_id", "psm"],
        suffixes=("_current", "_historical"),
        validate="one_to_one",
    )

    if len(compared) != 200:
        raise RuntimeError(
            "Incomplete historical baseline comparison."
        )

    if not compared["reference_current"].eq(
        compared["reference_historical"]
    ).all():
        raise RuntimeError(
            "Historical reference mismatch."
        )

    compared["prediction_match"] = (
        compared["prediction_current"]
        ==
        compared["prediction_historical"]
    )

    compared["character_error_match"] = (
        compared["character_errors_current"]
        ==
        compared["character_errors_historical"]
    )

    compared["word_error_match"] = (
        compared["word_errors_current"]
        ==
        compared["word_errors_historical"]
    )

    columns = [
        "image_id",
        "psm",
        "prediction_match",
        "character_error_match",
        "word_error_match",
    ]

    comparison = compared[columns].copy()

    matched = int(
        comparison["prediction_match"].sum()
    )

    print(
        f"Historical raw prediction matches: "
        f"{matched}/200"
    )

    if matched != 200:

        print(
            "WARNING: Historical predictions differ. "
            "Use the current experiment's P00 baseline "
            "for paired comparisons."
        )

    return comparison


def add_paired_differences(report):
    """Compare each configuration with its own raw baseline."""

    raw = report[
        report["preprocessing"] == "P00_raw"
    ][[
        "image_id",
        "psm",
        "cer_percent",
        "wer_percent",
        "character_errors",
        "word_errors",
    ]].rename(columns={
        "cer_percent": "raw_cer_percent",
        "wer_percent": "raw_wer_percent",
        "character_errors": "raw_character_errors",
        "word_errors": "raw_word_errors",
    })

    paired = report.merge(
        raw,
        on=["image_id", "psm"],
        validate="many_to_one",
    )

    paired["cer_delta_pp"] = (
        paired["cer_percent"]
        - paired["raw_cer_percent"]
    )

    paired["wer_delta_pp"] = (
        paired["wer_percent"]
        - paired["raw_wer_percent"]
    )

    paired["character_error_delta"] = (
        paired["character_errors"]
        - paired["raw_character_errors"]
    )

    paired["word_error_delta"] = (
        paired["word_errors"]
        - paired["raw_word_errors"]
    )

    return paired


def build_summary(report, group_columns):
    """Extend baseline aggregation with paired comparisons."""

    summary = aggregate_metrics(
        report,
        group_columns,
    )

    records = []

    for keys, group in report.groupby(
        group_columns
    ):

        if not isinstance(keys, tuple):
            keys = (keys,)

        record = dict(
            zip(group_columns, keys)
        )

        raw_cer = (
            group["raw_character_errors"].sum()
            / group["reference_characters"].sum()
            * 100
        )

        raw_wer = (
            group["raw_word_errors"].sum()
            / group["reference_words"].sum()
            * 100
        )

        delta = group["character_error_delta"]

        record.update({
            "raw_corpus_cer_percent": raw_cer,
            "raw_corpus_wer_percent": raw_wer,

            "cer_improved_images": int(
                (delta < 0).sum()
            ),

            "cer_unchanged_images": int(
                (delta == 0).sum()
            ),

            "cer_worsened_images": int(
                (delta > 0).sum()
            ),

            "character_error_delta": int(
                delta.sum()
            ),

            "mean_preprocessing_ms": float(
                group["preprocessing_ms"].mean()
            ),

            "mean_estimated_pipeline_ms": float(
                group["estimated_pipeline_ms"].mean()
            ),

            "median_estimated_pipeline_ms": float(
                group["estimated_pipeline_ms"].median()
            ),
        })

        records.append(record)

    summary = summary.merge(
        pd.DataFrame(records),
        on=group_columns,
        validate="one_to_one",
    )

    summary["cer_delta_pp"] = (
        summary["corpus_cer_percent"]
        - summary["raw_corpus_cer_percent"]
    )

    summary["wer_delta_pp"] = (
        summary["corpus_wer_percent"]
        - summary["raw_corpus_wer_percent"]
    )

    return summary


def generate_figures(summary, background_summary):
    """Generate preprocessing accuracy comparison figures."""

    plots = [
        (
            "corpus_cer_percent",
            "Corpus CER (%)",
            "Preprocessing OCR Accuracy — CER",
            "preprocessing_ocr_cer.png",
        ),
        (
            "corpus_wer_percent",
            "Corpus WER (%)",
            "Preprocessing OCR Accuracy — WER",
            "preprocessing_ocr_wer.png",
        ),
        (
            "cer_delta_pp",
            "CER Change (Percentage Points)",
            "CER Change Relative to Raw Baseline",
            "preprocessing_ocr_cer_delta.png",
        ),
        (
            "mean_estimated_pipeline_ms",
            "Estimated Pipeline Latency (ms)",
            "Preprocessing and OCR Latency",
            "preprocessing_ocr_latency.png",
        ),
    ]

    for column, ylabel, title, filename in plots:

        pivot = summary.pivot(
            index="preprocessing",
            columns="psm",
            values=column,
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(16, 7),
            rot=45,
        )

        if column == "cer_delta_pp":
            ax.axhline(0, linewidth=1)

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Preprocessing Preset")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(title="PSM")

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
        ).reindex(
            columns=["plain", "noisy", "texture"]
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(16, 7),
            rot=45,
        )

        ax.set_title(
            f"PSM {psm}: CER by Background Group"
        )

        ax.set_ylabel("Corpus CER (%)")
        ax.set_xlabel("Preprocessing Preset")
        ax.grid(axis="y", alpha=0.25)

        fig = ax.get_figure()
        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR
            / f"preprocessing_background_psm_{psm}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


def main():
    """Run the pilot preprocessing OCR experiment."""

    print("=" * 70)
    print("PERSIAN VISION OCR")
    print("PILOT PREPROCESSING ACCURACY EVALUATION")
    print("=" * 70)

    if len(PIPELINE_PRESETS) != EXPECTED_PRESETS:
        raise RuntimeError(
            "Unexpected preprocessing preset count."
        )

    samples = load_pilot_samples()

    verify_checksum(
        BASELINE_PATH,
        EXPECTED_BASELINE_SHA256,
        "Historical baseline",
    )

    engine = TesseractOCR()

    version = engine.get_version()

    if "fas" not in engine.get_languages():
        raise RuntimeError(
            "Persian OCR model is unavailable."
        )

    model_path = (
        engine.tessdata_path / "fas.traineddata"
    )

    model_hash = verify_checksum(
        model_path,
        EXPECTED_MODEL_SHA256,
        "Persian language model",
    )

    print(f"OCR engine: {version}")
    print(f"Pilot images: {len(samples)}")
    print(f"Preprocessing presets: {len(PIPELINE_PRESETS)}")
    print(f"PSM modes: {PSM_MODES}")
    print(f"Expected records: {EXPECTED_RECORDS}")
    print("Text normalization: DISABLED")

    start = perf_counter()

    report = evaluate_samples(
        engine,
        samples,
    )

    validate_results(report)

    comparison = compare_historical_baseline(
        report
    )

    report = add_paired_differences(report)

    summary = build_summary(
        report,
        ["psm", "preprocessing"],
    )

    background_summary = build_summary(
        report,
        [
            "psm",
            "preprocessing",
            "background_group",
        ],
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_tables = {
        "preprocessing_ocr_results.csv": report,
        "preprocessing_ocr_summary.csv": summary,
        "preprocessing_ocr_background_summary.csv":
            background_summary,
        "historical_baseline_comparison.csv":
            comparison,
    }

    for filename, table in output_tables.items():

        table.to_csv(
            OUTPUT_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

    generate_figures(
        summary,
        background_summary,
    )

    verify_checksum(
        PILOT_PATH,
        EXPECTED_PILOT_SHA256,
        "Final pilot manifest",
    )

    verify_checksum(
        BASELINE_PATH,
        EXPECTED_BASELINE_SHA256,
        "Final historical baseline",
    )

    verify_checksum(
        model_path,
        EXPECTED_MODEL_SHA256,
        "Final Persian model",
    )

    elapsed_seconds = perf_counter() - start

    settings = {
        "experiment":
            "Pilot preprocessing OCR evaluation",

        "dataset_partition": "pilot",
        "unique_images": len(samples),
        "observations": len(report),
        "psm_modes": PSM_MODES,
        "oem": 1,
        "language": "fas",
        "engine_version": str(version),
        "normalization": False,

        "pilot_sha256":
            EXPECTED_PILOT_SHA256,

        "model_sha256": model_hash,

        "baseline_sha256":
            EXPECTED_BASELINE_SHA256,

        "ocr_repetitions": OCR_REPETITIONS,
        "ocr_warmup_repetitions": 1,

        "preprocessing_repetitions":
            PREPROCESSING_REPETITIONS,

        "random_seed": RANDOM_SEED,

        "execution_order":
            "Randomized preset and PSM order per image",

        "accuracy_prediction":
            "First timed OCR run",

        "primary_metric": "Corpus CER",

        "paired_baseline":
            "P00_raw from current experiment",

        "pipeline_latency":
            "Sum of separate median preprocessing "
            "and OCR latencies",

        "historical_prediction_matches": int(
            comparison["prediction_match"].sum()
        ),

        "consistent_predictions": int(
            report["prediction_consistent"].sum()
        ),

        "warmup_consistent_predictions": int(
            report["warmup_consistent"].sum()
        ),

        "experiment_elapsed_seconds":
            elapsed_seconds,

        "presets": {
            name: config.to_dict()
            for name, config in PIPELINE_PRESETS.items()
        },
    }

    with (
        OUTPUT_DIR
        / "preprocessing_ocr_configurations.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            settings,
            file,
            indent=4,
            ensure_ascii=False,
        )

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

    ranked = summary.sort_values([
        "psm",
        "corpus_cer_percent",
        "corpus_wer_percent",
        "mean_estimated_pipeline_ms",
    ])

    print("\nPREPROCESSING OCR SUMMARY")
    print("-" * 70)

    print(
        ranked[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nTOP FIVE CONFIGURATIONS PER PSM")
    print("-" * 70)

    print(
        ranked.groupby("psm")
        .head(5)[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nEXPERIMENT VALIDATION")
    print("-" * 70)

    print(f"Total observations: {len(report)}")
    print(f"Summary groups: {len(summary)}")

    print(
        f"Background groups: "
        f"{len(background_summary)}"
    )

    print(
        f"Consistent predictions: "
        f"{report['prediction_consistent'].sum()}"
        f"/{len(report)}"
    )

    print(
        f"Warm-up consistent predictions: "
        f"{report['warmup_consistent'].sum()}"
        f"/{len(report)}"
    )

    print(f"Elapsed seconds: {elapsed_seconds:.2f}")

    print(f"\nStatistics: {OUTPUT_DIR}")
    print(f"Figures: {FIGURE_DIR}")

    print(
        "\nPREPROCESSING OCR EVALUATION "
        "COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()