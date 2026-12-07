"""Evaluate shortlisted OCR configurations on the development subset."""

import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, RESULTS_ROOT
from src.dataset import load_dataset
from src.preprocessing import load_image
from src.pipeline import preprocess_image
from src.presets import get_preset
from src.resizing import upscale_image
from src.ocr import OCRConfig, TesseractOCR
from src.metrics import (
    calculate_ocr_metrics,
    prepare_evaluation_text,
)

from scripts.evaluate_preprocessing_ocr import (
    verify_checksum,
    EXPECTED_MODEL_SHA256,
    add_paired_differences,
)


DEVELOPMENT_PATH = (
    PROCESSED_DATA_DIR / "splits" / "development.csv"
)

PILOT_PATH = (
    PROCESSED_DATA_DIR / "splits" / "pilot.csv"
)

OUTPUT_DIR = (
    RESULTS_ROOT / "statistics" / "development"
)

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

EXPECTED_DEVELOPMENT_SHA256 = (
    "3522645412201d69678800618cdea7a5d"
    "c0698e6b994ea6a8c7ba6ccf7da3af3"
)

CONFIGURATIONS = [
    "P00_raw",
    "P01_grayscale",
    "P02_gaussian",
    "P03_median",
    "P04_bilateral",
    "P06_clahe",
    "P07_fixed",
    "P08_otsu",
    "U01_cubic_2x",
    "U02_cubic_3x",
]

PSM_MODES = [6, 7]

SCALES = {
    "U01_cubic_2x": 2,
    "U02_cubic_3x": 3,
}

EXPECTED_IMAGES = 1000
EXPECTED_RECORDS = 20000
RANDOM_SEED = 42

EXPECTED_DISTRIBUTION = {
    "plain": 502,
    "noisy": 398,
    "texture": 100,
}


def write_json_atomic(path, data):
    """Write JSON without leaving incomplete checkpoints."""

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def load_development_samples():
    """Load and validate the frozen development subset."""

    verify_checksum(
        DEVELOPMENT_PATH,
        EXPECTED_DEVELOPMENT_SHA256,
        "Development manifest",
    )

    manifest = pd.read_csv(
        DEVELOPMENT_PATH,
        keep_default_na=False,
    )

    if len(manifest) != EXPECTED_IMAGES:
        raise RuntimeError("Incorrect development size.")

    if manifest["image_id"].duplicated().any():
        raise RuntimeError("Duplicate development IDs.")

    distribution = (
        manifest["background_group"]
        .value_counts()
        .to_dict()
    )

    if distribution != EXPECTED_DISTRIBUTION:
        raise RuntimeError(
            "Unexpected background distribution."
        )

    pilot = pd.read_csv(PILOT_PATH)

    overlap = set(manifest["image_id"]) & set(
        pilot["image_id"]
    )

    if overlap:
        raise RuntimeError("Pilot-development overlap.")

    dataset = load_dataset()

    samples = manifest[
        ["image_id", "background_group"]
    ].merge(
        dataset,
        on="image_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not samples["_merge"].eq("both").all():
        raise RuntimeError("Missing development records.")

    if samples["image_path"].isna().any():
        raise RuntimeError("Missing image paths.")

    if samples["ground_truth"].str.strip().eq("").any():
        raise RuntimeError("Empty reference annotation.")

    print("Development distribution: PASSED")
    print("Pilot-development separation: PASSED")

    return samples.drop(
        columns="_merge"
    ).sort_values("image_id")


def get_settings(engine):
    """Record experimental settings and checkpoint identity."""

    source_files = [
        Path(__file__),
        Path("src/config.py"),
        Path("src/dataset.py"),
        Path("src/preprocessing.py"),
        Path("src/pipeline.py"),
        Path("src/presets.py"),
        Path("src/resizing.py"),
        Path("src/ocr.py"),
        Path("src/metrics.py"),
        Path("scripts/evaluate_preprocessing_ocr.py"),
    ]

    return {
        "experiment": "Development configuration screening",
        "dataset_partition": "development",
        "development_sha256": EXPECTED_DEVELOPMENT_SHA256,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "engine_version": str(engine.get_version()),
        "opencv_version": cv2.__version__,
        "configurations": CONFIGURATIONS,
        "preprocessing_parameters": {
            name: get_preset(name).to_dict()
            for name in CONFIGURATIONS
            if name not in SCALES
        },
        "scales": SCALES,
        "interpolation": "INTER_CUBIC",
        "psm_modes": PSM_MODES,
        "language": "fas",
        "oem": 1,
        "normalization": False,
        "ocr_repetitions": 1,
        "warmup_repetitions": 0,
        "random_seed": RANDOM_SEED,
        "primary_metric": "Corpus CER",
        "source_sha256": {
            path.as_posix(): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in source_files
        },
    }


def initialize_checkpoints(settings):
    """Prevent incompatible experiments from sharing checkpoints."""

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    settings_path = OUTPUT_DIR / "run_settings.json"

    serialized = json.dumps(
        settings,
        sort_keys=True,
        ensure_ascii=False,
    )

    fingerprint = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()

    current = {
        "fingerprint": fingerprint,
        "settings": settings,
    }

    if settings_path.exists():

        previous = json.loads(
            settings_path.read_text(
                encoding="utf-8"
            )
        )

        if previous["fingerprint"] != fingerprint:
            raise RuntimeError(
                "Experiment configuration changed. "
                "Archive the previous development "
                "directory before starting a new run."
            )

    else:
        if list(CHECKPOINT_DIR.glob("*.json")):
            raise RuntimeError(
                "Checkpoints exist without run settings."
            )

        write_json_atomic(
            settings_path,
            current,
        )

    return fingerprint


def prepare_image(image, name):
    """Apply one shortlisted image configuration."""

    if name in SCALES:
        return upscale_image(
            image,
            SCALES[name],
        )

    return preprocess_image(
        image,
        get_preset(name),
    )


def evaluate_image(engine, row):
    """Evaluate every configuration for one development image."""

    image_id = int(row["image_id"])

    image = load_image(row["image_path"])
    original = image.copy()

    reference = row["ground_truth"]

    rng = random.Random(
        RANDOM_SEED + image_id
    )

    names = CONFIGURATIONS.copy()
    rng.shuffle(names)

    records = []

    for name in names:

        start = perf_counter()

        processed = prepare_image(
            image,
            name,
        )

        preprocessing_ms = (
            perf_counter() - start
        ) * 1000

        scale = SCALES.get(name, 1)

        expected_shape = (
            image.shape[0] * scale,
            image.shape[1] * scale,
        )

        if processed.shape[:2] != expected_shape:
            raise RuntimeError("Invalid image dimensions.")

        if processed.dtype != np.uint8:
            raise RuntimeError("Invalid image data type.")

        if name == "P00_raw":
            if not np.array_equal(image, processed):
                raise RuntimeError("Raw image modified.")

        modes = PSM_MODES.copy()
        rng.shuffle(modes)

        for psm in modes:

            config = OCRConfig(psm=psm)

            result = engine.recognize(
                processed,
                config,
            )

            prediction = result.text

            metrics = calculate_ocr_metrics(
                reference,
                prediction,
            )

            records.append({
                "image_id": image_id,
                "background_group": row["background_group"],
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
                "reference": reference,
                "prediction": prediction,
                "preprocessing_ms": preprocessing_ms,
                "processing_ms": float(result.processing_ms),
                "estimated_pipeline_ms": (
                    preprocessing_ms + result.processing_ms
                ),
                "exact_match": (
                    prepare_evaluation_text(reference)
                    ==
                    prepare_evaluation_text(prediction)
                ),
                **metrics,
            })

        if not np.array_equal(image, original):
            raise RuntimeError("Original image modified.")

    return records


def validate_image_records(records, row):
    """Validate a completed image checkpoint."""

    image_id = int(row["image_id"])

    expected = {
        (name, psm)
        for name in CONFIGURATIONS
        for psm in PSM_MODES
    }

    actual = {
        (record["preprocessing"], record["psm"])
        for record in records
    }

    if len(records) != len(expected):
        raise RuntimeError("Incomplete image checkpoint.")

    if actual != expected:
        raise RuntimeError("Invalid checkpoint coverage.")

    for record in records:

        if record["image_id"] != image_id:
            raise RuntimeError("Checkpoint image ID mismatch.")

        if record["reference"] != row["ground_truth"]:
            raise RuntimeError("Checkpoint reference mismatch.")

        if record["background_group"] != row["background_group"]:
            raise RuntimeError("Checkpoint metadata mismatch.")

        for unit in ["character", "word"]:

            total = (
                record[f"{unit}_substitutions"]
                + record[f"{unit}_deletions"]
                + record[f"{unit}_insertions"]
            )

            if total != record[f"{unit}_errors"]:
                raise RuntimeError("Invalid error totals.")


def evaluate_samples(engine, samples, fingerprint):
    """Evaluate or resume the development experiment."""

    all_records = []

    reused_images = 0
    new_images = 0

    for index, (_, row) in enumerate(
        samples.iterrows(),
        start=1,
    ):

        image_id = int(row["image_id"])

        checkpoint = (
            CHECKPOINT_DIR / f"{image_id:05d}.json"
        )

        if checkpoint.exists():

            saved = json.loads(
                checkpoint.read_text(
                    encoding="utf-8"
                )
            )

            if saved["fingerprint"] != fingerprint:
                raise RuntimeError(
                    "Incompatible checkpoint."
                )

            records = saved["records"]

            validate_image_records(records, row)

            reused_images += 1

        else:

            records = evaluate_image(
                engine,
                row,
            )

            validate_image_records(records, row)

            write_json_atomic(
                checkpoint,
                {
                    "fingerprint": fingerprint,
                    "records": records,
                },
            )

            new_images += 1

        all_records.extend(records)

        if index % 20 == 0:

            print(
                f"Images: {index}/{len(samples)}"
                f" | New: {new_images}"
                f" | Resumed: {reused_images}"
                f" | Records: {len(all_records)}",
                flush=True,
            )

    print(f"New images: {new_images}")
    print(f"Resumed images: {reused_images}")

    return pd.DataFrame(all_records)


def validate_report(report, samples):
    """Verify complete paired experimental coverage."""

    if len(report) != EXPECTED_RECORDS:
        raise RuntimeError("Incorrect record count.")

    if report.duplicated([
        "image_id",
        "preprocessing",
        "psm",
    ]).any():
        raise RuntimeError("Duplicate observations.")

    if set(report["image_id"]) != set(samples["image_id"]):
        raise RuntimeError("Incorrect image coverage.")

    groups = report.groupby([
        "psm",
        "preprocessing",
    ]).size()

    if len(groups) != 20:
        raise RuntimeError("Incorrect configuration count.")

    if not groups.eq(EXPECTED_IMAGES).all():
        raise RuntimeError("Incomplete experimental groups.")

    print("Experimental coverage: PASSED")


def summarize(report, columns):
    """Calculate corpus metrics without claiming repeatability."""

    records = []

    for keys, group in report.groupby(columns):

        if not isinstance(keys, tuple):
            keys = (keys,)

        record = dict(zip(columns, keys))

        char_count = int(
            group["reference_characters"].sum()
        )

        word_count = int(
            group["reference_words"].sum()
        )

        char_errors = int(
            group["character_errors"].sum()
        )

        word_errors = int(
            group["word_errors"].sum()
        )

        raw_char_errors = int(
            group["raw_character_errors"].sum()
        )

        raw_word_errors = int(
            group["raw_word_errors"].sum()
        )

        delta = group["character_error_delta"]

        record.update({
            "images": len(group),
            "reference_characters": char_count,
            "reference_words": word_count,
            "character_errors": char_errors,
            "word_errors": word_errors,
            "corpus_cer_percent": 100 * char_errors / char_count,
            "corpus_wer_percent": 100 * word_errors / word_count,
            "raw_corpus_cer_percent": 100 * raw_char_errors / char_count,
            "raw_corpus_wer_percent": 100 * raw_word_errors / word_count,
            "cer_delta_pp": (
                100 * (char_errors - raw_char_errors)
                / char_count
            ),
            "wer_delta_pp": (
                100 * (word_errors - raw_word_errors)
                / word_count
            ),
            "macro_cer_percent": float(
                group["cer_percent"].mean()
            ),
            "macro_wer_percent": float(
                group["wer_percent"].mean()
            ),
            "cer_improved_images": int((delta < 0).sum()),
            "cer_unchanged_images": int((delta == 0).sum()),
            "cer_worsened_images": int((delta > 0).sum()),
            "empty_predictions": int(
                group["empty_prediction"].sum()
            ),
            "exact_matches": int(
                group["exact_match"].sum()
            ),
            "mean_preprocessing_ms": float(
                group["preprocessing_ms"].mean()
            ),
            "mean_ocr_ms": float(
                group["processing_ms"].mean()
            ),
            "mean_estimated_pipeline_ms": float(
                group["estimated_pipeline_ms"].mean()
            ),
        })

        for unit in ["character", "word"]:
            for operation in [
                "substitutions",
                "deletions",
                "insertions",
            ]:
                key = f"{unit}_{operation}"

                record[key] = int(
                    group[key].sum()
                )

        records.append(record)

    return pd.DataFrame(records)


def main():

    print("=" * 70)
    print("PERSIAN OCR — DEVELOPMENT SCREENING")
    print("=" * 70)

    samples = load_development_samples()

    engine = TesseractOCR()

    model_path = (
        engine.tessdata_path / "fas.traineddata"
    )

    verify_checksum(
        model_path,
        EXPECTED_MODEL_SHA256,
        "Persian model",
    )

    if "fas" not in engine.get_languages():
        raise RuntimeError("Persian model unavailable.")

    settings = get_settings(engine)

    fingerprint = initialize_checkpoints(
        settings
    )

    print(f"Engine: {engine.get_version()}")
    print(f"Development images: {len(samples)}")
    print(f"Configurations: {len(CONFIGURATIONS)}")
    print(f"Expected observations: {EXPECTED_RECORDS}")
    print("Checkpoint support: ENABLED")
    print("Text normalization: DISABLED")

    start = perf_counter()

    report = evaluate_samples(
        engine,
        samples,
        fingerprint,
    )

    validate_report(report, samples)

    report = add_paired_differences(report)

    report = report.sort_values([
        "image_id",
        "psm",
        "preprocessing",
    ])

    summary = summarize(
        report,
        ["psm", "preprocessing"],
    )

    background_summary = summarize(
        report,
        ["psm", "preprocessing", "background_group"],
    )

    noise_summary = summarize(
        report,
        ["psm", "preprocessing", "background_type"],
    )

    tables = {
        "development_results.csv": report,
        "development_summary.csv": summary,
        "development_background_summary.csv":
            background_summary,
        "development_noise_summary.csv":
            noise_summary,
    }

    for filename, table in tables.items():

        table.to_csv(
            OUTPUT_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

    verify_checksum(
        DEVELOPMENT_PATH,
        EXPECTED_DEVELOPMENT_SHA256,
        "Final development manifest",
    )

    verify_checksum(
        model_path,
        EXPECTED_MODEL_SHA256,
        "Final Persian model",
    )

    elapsed = perf_counter() - start

    final_report = {
        "fingerprint": fingerprint,
        "settings": settings,
        "observations": len(report),
        "unique_images": int(
            report["image_id"].nunique()
        ),
        "summary_groups": len(summary),
        "background_groups": len(background_summary),
        "current_session_seconds": elapsed,
        "repeatability_tested": False,
        "latency_policy":
            "Single-run exploratory latency",
        "status": "completed",
    }

    write_json_atomic(
        OUTPUT_DIR / "development_report.json",
        final_report,
    )

    columns = [
        "psm",
        "preprocessing",
        "corpus_cer_percent",
        "corpus_wer_percent",
        "cer_delta_pp",
        "cer_improved_images",
        "cer_worsened_images",
        "empty_predictions",
        "mean_estimated_pipeline_ms",
    ]

    ranked = summary.sort_values(
        "corpus_cer_percent"
    )

    print("\nDEVELOPMENT SUMMARY")

    print(
        ranked[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nTOP FIVE CONFIGURATIONS")

    print(
        ranked.head(5)[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nVALIDATION")
    print(f"Observations: {len(report)}")
    print(f"Summary groups: {len(summary)}")
    print(f"Background groups: {len(background_summary)}")
    print(f"Current session seconds: {elapsed:.2f}")
    print(f"Results: {OUTPUT_DIR}")

    print("\nDEVELOPMENT SCREENING COMPLETED")


if __name__ == "__main__":
    main()