
"""
Persian Vision OCR
Full pilot baseline OCR evaluation.

Author: Amirhossein Goudarzi
"""

import hashlib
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

from src.metrics import (
    calculate_ocr_metrics,
    prepare_evaluation_text,
)


PSM_MODES = [6, 7, 13]
REPETITIONS = 3

PILOT_PATH = (
    PROCESSED_DATA_DIR / "splits" / "pilot.csv"
)

EXPECTED_PILOT_SHA256 = (
    "ccd9ccaddf0eb1b8a05547342fdc53d36"
    "b0c10285b408697869d1a30586554c8"
)

EXPECTED_MODEL_SHA256 = (
    "db1c0a91208aff00d3cf1ed2c1d23f764"
    "19afd5f024688b4f71adc3f2ce4a505"
)

STATISTICS_DIR = (
    RESULTS_ROOT / "statistics" / "baseline"
)

FIGURES_DIR = (
    RESULTS_ROOT / "figures" / "baseline"
)


def sha256_file(path):
    """Calculate the SHA-256 checksum of a file."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def aggregate_metrics(report, group_columns):
    """Aggregate OCR metrics for experimental groups."""

    records = []

    for keys, group in report.groupby(group_columns):

        if not isinstance(keys, tuple):
            keys = (keys,)

        record = dict(zip(group_columns, keys))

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

        record.update({
            "images": len(group),

            "reference_characters": ref_chars,
            "reference_words": ref_words,

            "character_errors": char_errors,
            "word_errors": word_errors,

            "corpus_cer_percent": (
                100 * char_errors / ref_chars
            ),

            "corpus_wer_percent": (
                100 * word_errors / ref_words
            ),

            "macro_cer_percent": float(
                group["cer_percent"].mean()
            ),

            "macro_wer_percent": float(
                group["wer_percent"].mean()
            ),

            "mean_processing_ms": float(
                group["processing_ms"].mean()
            ),

            "median_processing_ms": float(
                group["processing_ms"].median()
            ),

            "empty_predictions": int(
                group["empty_prediction"].sum()
            ),

            "empty_prediction_percent": float(
                group["empty_prediction"].mean() * 100
            ),

            "exact_matches": int(
                group["exact_match"].sum()
            ),

            "exact_match_percent": float(
                group["exact_match"].mean() * 100
            ),

            "consistent_predictions": int(
                group["prediction_consistent"].sum()
            ),

            "character_substitutions": int(
                group["character_substitutions"].sum()
            ),

            "character_deletions": int(
                group["character_deletions"].sum()
            ),

            "character_insertions": int(
                group["character_insertions"].sum()
            ),

            "word_substitutions": int(
                group["word_substitutions"].sum()
            ),

            "word_deletions": int(
                group["word_deletions"].sum()
            ),

            "word_insertions": int(
                group["word_insertions"].sum()
            ),
        })

        records.append(record)

    return pd.DataFrame(records)


def save_figures(summary, background_summary):
    """Generate comparative baseline charts."""

    labels = [
        f"PSM {psm}"
        for psm in summary["psm"]
    ]

    x = np.arange(len(labels))
    width = 0.35

    figure, axis = plt.subplots(figsize=(9, 6))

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
    axis.set_title("Full Pilot OCR Baseline")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)

    figure.tight_layout()

    figure.savefig(
        FIGURES_DIR / "baseline_error_rates.png",
        dpi=300,
    )

    plt.close(figure)

    # Background-level CER.
    pivot = background_summary.pivot(
        index="background_group",
        columns="psm",
        values="corpus_cer_percent",
    )

    pivot = pivot.reindex(
        ["plain", "noisy", "texture"]
    )

    axis = pivot.plot(
        kind="bar",
        figsize=(10, 6),
        rot=0,
    )

    axis.set_ylabel("Corpus CER (%)")
    axis.set_xlabel("Background Group")
    axis.set_title("OCR CER by Background Group")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(title="PSM")

    figure = axis.get_figure()
    figure.tight_layout()

    figure.savefig(
        FIGURES_DIR / "baseline_background_cer.png",
        dpi=300,
    )

    plt.close(figure)

    # OCR latency.
    figure, axis = plt.subplots(figsize=(9, 5))

    axis.bar(
        labels,
        summary["mean_processing_ms"],
        color="#3976AF",
    )

    axis.set_ylabel("OCR Latency (ms)")
    axis.set_title("Baseline OCR Processing Time")
    axis.grid(axis="y", alpha=0.25)

    figure.tight_layout()

    figure.savefig(
        FIGURES_DIR / "baseline_latency.png",
        dpi=300,
    )

    plt.close(figure)

    # Character error composition.
    figure, axis = plt.subplots(figsize=(9, 6))

    bottom = np.zeros(len(summary))

    for column, label, color in [
        ("character_substitutions", "Substitutions", "#3976AF"),
        ("character_deletions", "Deletions", "#D97706"),
        ("character_insertions", "Insertions", "#94A3B8"),
    ]:

        values = summary[column].to_numpy()

        axis.bar(
            labels,
            values,
            bottom=bottom,
            label=label,
            color=color,
        )

        bottom += values

    axis.set_ylabel("Character Error Count")
    axis.set_title("Character-Level Error Composition")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)

    figure.tight_layout()

    figure.savefig(
        FIGURES_DIR / "baseline_character_errors.png",
        dpi=300,
    )

    plt.close(figure)


def main():

    print("=" * 60)
    print("PERSIAN VISION OCR")
    print("Full Pilot Baseline Evaluation")
    print("=" * 60)

    STATISTICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Verify the frozen pilot manifest.
    pilot_checksum = sha256_file(PILOT_PATH)

    if pilot_checksum != EXPECTED_PILOT_SHA256:
        raise RuntimeError(
            "Pilot manifest checksum mismatch."
        )

    print("Pilot SHA-256: PASSED")

    engine = TesseractOCR()

    version = engine.get_version()

    languages = engine.get_languages()

    if "fas" not in languages:
        raise RuntimeError(
            "Persian language model is unavailable."
        )

    model_path = (
        engine.tessdata_path / "fas.traineddata"
    )

    model_checksum = sha256_file(model_path)

    if model_checksum != EXPECTED_MODEL_SHA256:
        raise RuntimeError(
            "Persian model checksum mismatch."
        )

    print("Persian model SHA-256: PASSED")
    print(f"Engine: {version}")
    print(f"Languages: {languages}")

    pilot = pd.read_csv(PILOT_PATH)

    if len(pilot) != 100:
        raise ValueError(
            "Expected 100 pilot images."
        )

    if pilot["image_id"].duplicated().any():
        raise ValueError(
            "Duplicate pilot image IDs."
        )

    expected_distribution = {
        "plain": 50,
        "noisy": 40,
        "texture": 10,
    }

    actual_distribution = (
        pilot["background_group"]
        .value_counts()
        .to_dict()
    )

    if actual_distribution != expected_distribution:
        raise RuntimeError(
            "Unexpected pilot background distribution."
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
        raise RuntimeError(
            "Missing pilot image paths."
        )

    records = []

    print(f"Pilot images: {len(samples)}")
    print(f"PSM modes: {PSM_MODES}")

    for index, (_, row) in enumerate(
        samples.iterrows(),
        start=1,
    ):

        image_id = int(row["image_id"])

        image = load_image(
            row["image_path"]
        )

        original = image.copy()

        processed = preprocess_image(
            image,
            get_preset("P00_raw"),
        )

        if not np.array_equal(
            image,
            processed,
        ):
            raise RuntimeError(
                "Raw baseline was modified."
            )

        reference = row["ground_truth"]

        for psm in PSM_MODES:

            config = OCRConfig(psm=psm)

            # Warm-up execution.
            engine.recognize(
                processed,
                config,
            )

            # Timed recognition repetitions.
            results = [
                engine.recognize(
                    processed,
                    config,
                )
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

            exact_match = (
                prepare_evaluation_text(reference)
                == prepare_evaluation_text(prediction)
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

                "preprocessing": "P00_raw",

                "reference": reference,
                "prediction": prediction,

                "processing_ms": latency,
                "prediction_consistent": consistent,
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

        if index % 10 == 0:

            print(
                f"Processed {index} / "
                f"{len(samples)} pilot images"
            )

    report = pd.DataFrame(records)

    expected_records = (
        len(samples) * len(PSM_MODES)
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
        STATISTICS_DIR / "baseline_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    groupings = {
        "baseline_summary.csv": ["psm"],

        "baseline_background_summary.csv": [
            "psm", "background_group"
        ],

        "baseline_font_summary.csv": [
            "psm", "font"
        ],

        "baseline_font_size_summary.csv": [
            "psm", "font_size"
        ],

        "baseline_distortion_summary.csv": [
            "psm", "distortion"
        ],

        "baseline_blur_summary.csv": [
            "psm", "blur"
        ],
    }

    summaries = {}

    for filename, columns in groupings.items():

        summary = aggregate_metrics(
            report,
            columns,
        )

        summary.to_csv(
            STATISTICS_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

        summaries[filename] = summary

    overall = summaries["baseline_summary.csv"]

    background = summaries[
        "baseline_background_summary.csv"
    ]

    empty_predictions = report.loc[
        report["empty_prediction"]
    ]

    empty_predictions.to_csv(
        STATISTICS_DIR / "baseline_empty_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    settings = {
        "engine_version": version,
        "language": "fas",
        "model_sha256": model_checksum,
        "pilot_sha256": pilot_checksum,
        "dataset_partition": "pilot",
        "image_count": len(samples),
        "psm_modes": PSM_MODES,
        "oem": 1,
        "preprocessing": "P00_raw",
        "preprocessing_config": (
            get_preset("P00_raw").to_dict()
        ),
        "normalization": False,
        "timeout_seconds": 30,
        "timed_repetitions": REPETITIONS,
        "warmup_repetitions": 1,
        "accuracy_prediction": "first_timed_run",
    }

    with (
        STATISTICS_DIR / "baseline_configurations.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            settings,
            file,
            indent=4,
        )

    save_figures(
        overall,
        background,
    )

    summary_columns = [
        "psm",
        "images",
        "reference_characters",
        "reference_words",
        "character_errors",
        "word_errors",
        "corpus_cer_percent",
        "corpus_wer_percent",
        "mean_processing_ms",
        "empty_predictions",
        "exact_matches",
        "consistent_predictions",
    ]

    print("\nBaseline Summary")
    print("-" * 60)

    print(
        overall[summary_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nBackground-Level Summary")
    print("-" * 60)

    print(
        background[[
            "psm",
            "background_group",
            "images",
            "corpus_cer_percent",
            "corpus_wer_percent",
            "empty_predictions",
        ]]
        .round(4)
        .to_string(index=False)
    )

    print("\nIntegrity Checks")
    print("-" * 60)

    print("Pilot checksum: PASSED")
    print("Persian model checksum: PASSED")
    print("Pilot distribution: PASSED")
    print("Raw baseline preservation: PASSED")
    print("Original image preservation: PASSED")
    print("Record count validation: PASSED")

    print(f"\nAnalyzed images: {len(samples)}")

    print(
        f"Experimental records: {len(report)}"
    )

    print(
        "Consistent predictions: "
        f"{report['prediction_consistent'].sum()}"
        f" / {len(report)}"
    )

    print("\nBASELINE EVALUATION STATUS: COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
