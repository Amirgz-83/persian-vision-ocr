"""Frozen held-out evaluation of the Persian Vision OCR system."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, RESULTS_ROOT
from src.dataset import load_dataset
from src.preprocessing import load_image
from src.resizing import upscale_image
from src.ocr import OCRConfig, TesseractOCR
from src.metrics import (
    calculate_ocr_metrics,
    prepare_evaluation_text,
)
from src.normalization import normalize_text
from src.normalization_presets import get_normalization_preset

from scripts.evaluate_preprocessing_ocr import (
    benchmark_ocr,
    verify_checksum,
)

from scripts.evaluate_development import write_json_atomic

from scripts.evaluate_normalization import prefix_metrics
from scripts.evaluate_ablation import summarize


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROTOCOL_PATH = (
    PROJECT_ROOT / "configs" / "final_experiment.json"
)

TEST_PATH = (
    PROCESSED_DATA_DIR / "splits" / "test.csv"
)

OUTPUT_DIR = (
    RESULTS_ROOT / "statistics" / "final_test"
)

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

EXPECTED_PROTOCOL_SHA256 = (
    "6cda9630729276f783c346038b6881c04"
    "c35cb04bdfe6163cc198a6be79854a6"
)

EXPECTED_PILOT_SHA256 = (
    "ccd9ccaddf0eb1b8a05547342fdc53d36"
    "b0c10285b408697869d1a30586554c8"
)

EXPECTED_DEVELOPMENT_SHA256 = (
    "3522645412201d69678800618cdea7a5d"
    "c0698e6b994ea6a8c7ba6ccf7da3af3"
)

CONDITION_NAMES = [
    "A_baseline",
    "B_image_only",
    "C_text_only",
    "D_combined",
]

EXPECTED_IMAGES = 3000
EXPECTED_RECORDS = 12000


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_protocol():
    """Read and validate the committed frozen protocol."""

    verify_checksum(
        PROTOCOL_PATH,
        EXPECTED_PROTOCOL_SHA256,
        "Frozen protocol",
    )

    protocol = json.loads(
        PROTOCOL_PATH.read_text(encoding="utf-8")
    )

    if protocol["status"] != "frozen_before_test":
        raise RuntimeError("Protocol is not frozen.")

    if protocol["expected_test_images"] != EXPECTED_IMAGES:
        raise RuntimeError("Unexpected test size.")

    if set(protocol["conditions"]) != set(CONDITION_NAMES):
        raise RuntimeError("Invalid experimental conditions.")

    settings = protocol["normalization"].copy()
    preset = settings.pop("selected_preset")

    if settings != get_normalization_preset(preset).to_dict():
        raise RuntimeError("Normalization configuration changed.")

    benchmark = protocol["benchmark"]

    if benchmark["ocr_timed_repetitions"] != 3:
        raise RuntimeError("Unexpected OCR repetition count.")

    if benchmark["ocr_warmup_repetitions"] != 1:
        raise RuntimeError("Unexpected warm-up count.")

    print("Frozen configuration: PASSED")

    return protocol


def initialize_engine(protocol):
    """Validate the OCR engine and Persian model."""

    engine = TesseractOCR()

    settings = protocol["ocr"]

    version = str(engine.get_version())

    if version != settings["version"]:
        raise RuntimeError(
            f"OCR version mismatch: {version}"
        )

    if settings["language"] not in engine.get_languages():
        raise RuntimeError("Persian model unavailable.")

    model_path = (
        engine.tessdata_path / "fas.traineddata"
    )

    verify_checksum(
        model_path,
        settings["model_sha256"],
        "Persian model",
    )

    print(f"OCR engine: {version}")

    return engine, model_path


def load_test_samples(protocol):
    """Load held-out samples without modifying split manifests."""

    verify_checksum(
        TEST_PATH,
        protocol["test_manifest_sha256"],
        "Test manifest",
    )

    manifest = pd.read_csv(
        TEST_PATH,
        keep_default_na=False,
    )

    if len(manifest) != EXPECTED_IMAGES:
        raise RuntimeError("Incorrect test sample count.")

    if manifest["image_id"].duplicated().any():
        raise RuntimeError("Duplicate test image IDs.")

    distribution = (
        manifest["background_group"]
        .value_counts()
        .to_dict()
    )

    if distribution != protocol[
        "expected_background_distribution"
    ]:
        raise RuntimeError("Incorrect test distribution.")

    test_ids = set(manifest["image_id"])

    for name, checksum in [
        ("pilot", EXPECTED_PILOT_SHA256),
        ("development", EXPECTED_DEVELOPMENT_SHA256),
    ]:
        path = (
            PROCESSED_DATA_DIR / "splits" / f"{name}.csv"
        )

        verify_checksum(
            path,
            checksum,
            f"{name} manifest",
        )

        other = pd.read_csv(path)

        if test_ids & set(other["image_id"]):
            raise RuntimeError(
                f"Test overlap with {name}."
            )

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
        raise RuntimeError("Missing test records.")

    if samples["image_path"].isna().any():
        raise RuntimeError("Missing test images.")

    if samples["ground_truth"].str.strip().eq("").any():
        raise RuntimeError("Empty reference annotation.")

    print("Test distribution: PASSED")
    print("Split separation: PASSED")

    return samples.drop(
        columns="_merge"
    ).sort_values("image_id")


def get_run_settings(protocol, engine):
    """Create a reproducible experiment identity."""

    source_files = [
        "scripts/evaluate_final_test.py",
        "scripts/evaluate_preprocessing_ocr.py",
        "scripts/evaluate_development.py",
        "scripts/evaluate_normalization.py",
        "scripts/evaluate_ablation.py",
        "src/config.py",
        "src/dataset.py",
        "src/preprocessing.py",
        "src/pipeline.py",
        "src/presets.py",
        "src/resizing.py",
        "src/ocr.py",
        "src/metrics.py",
        "src/normalization.py",
        "src/normalization_presets.py",
    ]

    return {
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "protocol": protocol,
        "python_version": sys.version,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "engine_version": str(engine.get_version()),
        "source_sha256": {
            name: sha256_file(PROJECT_ROOT / name)
            for name in source_files
        },
    }


def initialize_run(settings):
    """Initialize fingerprint-protected checkpoints."""

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    serialized = json.dumps(
        settings,
        ensure_ascii=False,
        sort_keys=True,
    )

    fingerprint = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()

    path = OUTPUT_DIR / "run_settings.json"

    if path.exists():

        saved = json.loads(
            path.read_text(encoding="utf-8")
        )

        if saved["fingerprint"] != fingerprint:
            raise RuntimeError(
                "Experiment fingerprint changed. "
                "Do not mix incompatible test runs."
            )

    else:

        if list(CHECKPOINT_DIR.glob("*.json")):
            raise RuntimeError(
                "Checkpoints exist without run settings."
            )

        write_json_atomic(
            path,
            {
                "fingerprint": fingerprint,
                "settings": settings,
            },
        )

    return fingerprint


def benchmark_operation(operation, repetitions):
    """Measure median latency and check output consistency."""

    expected = operation()

    durations = []

    for _ in range(repetitions):

        start = perf_counter()

        result = operation()

        durations.append(
            (perf_counter() - start) * 1000
        )

        if isinstance(expected, np.ndarray):
            equal = np.array_equal(expected, result)
        else:
            equal = expected == result

        if not equal:
            raise RuntimeError(
                "Operation output is inconsistent."
            )

    return expected, float(np.median(durations))


def evaluate_image(engine, row, protocol):
    """Evaluate the four frozen conditions for one image."""

    image_id = int(row["image_id"])

    image = load_image(row["image_path"])
    original = image.copy()

    if image.shape[:2] != (50, 700):
        raise RuntimeError("Unexpected source dimensions.")

    reference_original = row["ground_truth"]

    reference = prepare_evaluation_text(
        reference_original
    )

    ocr_settings = protocol["ocr"]

    ocr_config = OCRConfig(
        language=ocr_settings["language"],
        oem=ocr_settings["oem"],
        psm=ocr_settings["psm"],
        timeout=ocr_settings["timeout_seconds"],
    )

    benchmark = protocol["benchmark"]

    image_names = [
        protocol["preprocessing"]["baseline"],
        protocol["preprocessing"]["selected"],
    ]

    seed = protocol["statistical_analysis"]["random_seed"]

    rng = random.Random(seed + image_id)

    rng.shuffle(image_names)

    predictions = {}

    for name in image_names:

        scale = (
            1 if name == "P00_raw"
            else protocol["preprocessing"]["scale"]
        )

        processed, preprocessing_ms = benchmark_operation(
            lambda: upscale_image(image, scale),
            benchmark["preprocessing_timed_repetitions"],
        )

        if processed.shape[:2] != (
            50 * scale, 700 * scale
        ):
            raise RuntimeError("Incorrect output dimensions.")

        if processed.dtype != np.uint8:
            raise RuntimeError("Incorrect image type.")

        if scale == 1 and not np.array_equal(
            image, processed
        ):
            raise RuntimeError("Raw image modified.")

        (
            prediction,
            ocr_ms,
            consistent,
            warmup_consistent,
        ) = benchmark_ocr(
            engine,
            processed,
            ocr_config,
        )

        predictions[name] = {
            "prediction": prediction,
            "preprocessing_ms": preprocessing_ms,
            "ocr_ms": ocr_ms,
            "prediction_consistent": consistent,
            "warmup_consistent": warmup_consistent,
        }

    if not np.array_equal(image, original):
        raise RuntimeError("Original image modified.")

    records = []

    for condition in CONDITION_NAMES:

        condition_settings = protocol[
            "conditions"
        ][condition]

        prep_name = condition_settings["preprocessing"]
        norm_name = condition_settings["normalization"]

        saved = predictions[prep_name]

        prediction_original = saved["prediction"]

        prediction = prepare_evaluation_text(
            prediction_original
        )

        config = get_normalization_preset(norm_name)

        normalized_reference = normalize_text(
            reference,
            config,
        )

        if norm_name == "N00_raw":

            normalized_prediction = prediction
            normalization_ms = 0.0

        else:

            (
                normalized_prediction,
                normalization_ms,
            ) = benchmark_operation(
                lambda: normalize_text(
                    prediction,
                    config,
                ),
                benchmark[
                    "normalization_timed_repetitions"
                ],
            )

        for before, after in [
            (reference, normalized_reference),
            (prediction, normalized_prediction),
        ]:

            if before.count("\u200c") != after.count("\u200c"):
                raise RuntimeError("ZWNJ preservation failed.")

            if normalize_text(after, config) != after:
                raise RuntimeError("Idempotence failed.")

        if not normalized_reference.strip():
            raise RuntimeError("Empty normalized reference.")

        raw = calculate_ocr_metrics(
            reference,
            prediction,
        )

        prediction_only = calculate_ocr_metrics(
            reference,
            normalized_prediction,
        )

        symmetric = calculate_ocr_metrics(
            normalized_reference,
            normalized_prediction,
        )

        if norm_name == "N00_raw":

            if raw != prediction_only or raw != symmetric:
                raise RuntimeError("Raw metric identity failed.")

        records.append({
            "image_id": image_id,
            "condition": condition,
            "background_group": row["background_group"],
            "background_type": row["background"],
            "font": row["font"],
            "font_size": int(row["font_size"]),
            "distortion": row["distortion"],
            "blur": row["blur"],
            "psm": ocr_config.psm,
            "preprocessing": prep_name,
            "preset": norm_name,

            "reference_original": reference_original,
            "prediction_original": prediction_original,
            "reference_normalized": normalized_reference,
            "prediction_normalized": normalized_prediction,

            "reference_changed": (
                reference != normalized_reference
            ),

            "prediction_changed": (
                prediction != normalized_prediction
            ),

            "raw_exact_match": (
                reference == prediction
            ),

            "prediction_only_exact_match": (
                reference == normalized_prediction
            ),

            "symmetric_exact_match": (
                normalized_reference == normalized_prediction
            ),

            "preprocessing_ms": saved["preprocessing_ms"],
            "ocr_ms": saved["ocr_ms"],
            "normalization_ms": normalization_ms,

            "estimated_combined_ms": (
                saved["preprocessing_ms"]
                + saved["ocr_ms"]
                + normalization_ms
            ),

            "prediction_consistent": (
                saved["prediction_consistent"]
            ),

            "warmup_consistent": (
                saved["warmup_consistent"]
            ),

            **prefix_metrics(raw, "raw"),

            **prefix_metrics(
                prediction_only,
                "prediction_only",
            ),

            **prefix_metrics(
                symmetric,
                "symmetric",
            ),
        })

    return records


def validate_checkpoint(records, row, protocol):
    """Validate a complete paired image checkpoint."""

    if len(records) != 4:
        raise RuntimeError("Incomplete checkpoint.")

    if {r["condition"] for r in records} != set(
        CONDITION_NAMES
    ):
        raise RuntimeError("Incorrect checkpoint conditions.")

    indexed = {
        record["condition"]: record
        for record in records
    }

    for record in records:

        if record["image_id"] != int(row["image_id"]):
            raise RuntimeError("Incorrect image ID.")

        if record["reference_original"] != row["ground_truth"]:
            raise RuntimeError("Reference annotation mismatch.")

        if record["background_group"] != row["background_group"]:
            raise RuntimeError("Background metadata mismatch.")

        condition = protocol["conditions"][
            record["condition"]
        ]

        if record["preprocessing"] != condition["preprocessing"]:
            raise RuntimeError("Preprocessing mismatch.")

        if record["preset"] != condition["normalization"]:
            raise RuntimeError("Normalization mismatch.")

        if record["psm"] != protocol["ocr"]["psm"]:
            raise RuntimeError("PSM mismatch.")

        for unit in ["characters", "words"]:

            if record[f"raw_reference_{unit}"] != (
                record[f"prediction_only_reference_{unit}"]
            ):
                raise RuntimeError(
                    "Primary reference denominator changed."
                )

        for prefix in [
            "raw",
            "prediction_only",
            "symmetric",
        ]:

            for unit in ["character", "word"]:

                errors = sum(
                    record[f"{prefix}_{unit}_{operation}"]
                    for operation in [
                        "substitutions",
                        "deletions",
                        "insertions",
                    ]
                )

                if errors != record[
                    f"{prefix}_{unit}_errors"
                ]:
                    raise RuntimeError(
                        "Incorrect metric decomposition."
                    )

    for first, second in [
        ("A_baseline", "C_text_only"),
        ("B_image_only", "D_combined"),
    ]:

        if indexed[first]["prediction_original"] != (
            indexed[second]["prediction_original"]
        ):
            raise RuntimeError(
                "Ablation OCR prediction reuse failed."
            )


def evaluate_samples(engine, samples, protocol, fingerprint):
    """Evaluate or resume the held-out experiment."""

    all_records = []

    new_images = 0
    resumed_images = 0

    for index, (_, row) in enumerate(
        samples.iterrows(),
        start=1,
    ):

        image_id = int(row["image_id"])

        path = (
            CHECKPOINT_DIR / f"{image_id:05d}.json"
        )

        image_hash = sha256_file(
            Path(row["image_path"])
        )

        if path.exists():

            saved = json.loads(
                path.read_text(encoding="utf-8")
            )

            if saved["fingerprint"] != fingerprint:
                raise RuntimeError("Checkpoint mismatch.")

            if saved["image_sha256"] != image_hash:
                raise RuntimeError("Source image changed.")

            records = saved["records"]

            validate_checkpoint(
                records, row, protocol
            )

            resumed_images += 1

        else:

            records = evaluate_image(
                engine, row, protocol
            )

            validate_checkpoint(
                records, row, protocol
            )

            write_json_atomic(
                path,
                {
                    "fingerprint": fingerprint,
                    "image_sha256": image_hash,
                    "records": records,
                },
            )

            new_images += 1

        all_records.extend(records)

        if index % 50 == 0:

            print(
                f"Images: {index}/{len(samples)}"
                f" | New: {new_images}"
                f" | Resumed: {resumed_images}"
                f" | Records: {len(all_records)}",
                flush=True,
            )

    print(f"New images: {new_images}")
    print(f"Resumed images: {resumed_images}")

    return pd.DataFrame(all_records)


def validate_report(report, samples):
    """Verify final experimental coverage."""

    if len(report) != EXPECTED_RECORDS:
        raise RuntimeError("Incorrect final record count.")

    if report.duplicated([
        "image_id", "condition"
    ]).any():
        raise RuntimeError("Duplicate final observations.")

    if set(report["image_id"]) != set(samples["image_id"]):
        raise RuntimeError("Incorrect image coverage.")

    groups = report.groupby("condition").size()

    if len(groups) != 4:
        raise RuntimeError("Incorrect condition count.")

    if not groups.eq(EXPECTED_IMAGES).all():
        raise RuntimeError("Incomplete experimental conditions.")

    for unit in ["characters", "words"]:

        column = f"prediction_only_reference_{unit}"

        if not report.groupby("image_id")[
            column
        ].nunique().eq(1).all():
            raise RuntimeError(
                "Paired reference denominator mismatch."
            )

    print("Experimental coverage: PASSED")
    print("Reference denominator integrity: PASSED")
    print("Checkpoint validation: PASSED")


def paired_comparisons(report):
    """Calculate descriptive paired character-error changes."""

    pivot = report.pivot(
        index="image_id",
        columns="condition",
        values="prediction_only_character_errors",
    )

    comparisons = {
        "B_vs_A": ("B_image_only", "A_baseline"),
        "C_vs_A": ("C_text_only", "A_baseline"),
        "D_vs_A": ("D_combined", "A_baseline"),
        "D_vs_B": ("D_combined", "B_image_only"),
    }

    records = []

    for name, (current, baseline) in comparisons.items():

        delta = pivot[current] - pivot[baseline]

        records.append({
            "comparison": name,
            "images": len(delta),
            "improved": int((delta < 0).sum()),
            "unchanged": int((delta == 0).sum()),
            "worsened": int((delta > 0).sum()),
            "character_error_delta": int(delta.sum()),
        })

    return pd.DataFrame(records)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the frozen protocol and OCR engine only.",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("PERSIAN OCR — FINAL HELD-OUT EVALUATION")
    print("=" * 70)

    protocol = load_protocol()

    engine, model_path = initialize_engine(protocol)

    if args.validate_only:

        print("PRE-FLIGHT VALIDATION: PASSED")
        print("No test images processed.")

        return

    if (OUTPUT_DIR / "final_test_report.json").exists():
        raise RuntimeError(
            "A completed test report already exists. "
            "Preserve the completed experiment."
        )

    samples = load_test_samples(protocol)

    settings = get_run_settings(protocol, engine)

    fingerprint = initialize_run(settings)

    print(f"Test images: {len(samples)}")
    print(f"Expected observations: {EXPECTED_RECORDS}")
    print("Checkpoint support: ENABLED")
    print("Parameter tuning: DISABLED")

    start = perf_counter()

    report = evaluate_samples(
        engine,
        samples,
        protocol,
        fingerprint,
    )

    validate_report(report, samples)

    report = report.sort_values([
        "image_id", "condition"
    ])

    summary = summarize(
        report,
        ["condition"],
    )

    background_summary = summarize(
        report,
        ["condition", "background_group"],
    )

    noise_summary = summarize(
        report,
        ["condition", "background_type"],
    )

    paired = paired_comparisons(report)

    tables = {
        "final_test_results.csv": report,
        "final_test_summary.csv": summary,
        "final_test_background_summary.csv":
            background_summary,
        "final_test_noise_summary.csv":
            noise_summary,
        "final_test_paired_comparisons.csv":
            paired,
    }

    for filename, table in tables.items():

        table.to_csv(
            OUTPUT_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

    verify_checksum(
        PROTOCOL_PATH,
        EXPECTED_PROTOCOL_SHA256,
        "Final protocol",
    )

    verify_checksum(
        TEST_PATH,
        protocol["test_manifest_sha256"],
        "Final test manifest",
    )

    verify_checksum(
        model_path,
        protocol["ocr"]["model_sha256"],
        "Final Persian model",
    )

    elapsed = perf_counter() - start

    final_report = {
        "experiment": "Frozen held-out test evaluation",
        "status": "completed",
        "dataset_partition": "test",
        "fingerprint": fingerprint,
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "settings": settings,
        "unique_images": len(samples),
        "observations": len(report),
        "summary_groups": len(summary),
        "background_groups": len(background_summary),
        "primary_evaluation_policy": "prediction_only",
        "secondary_evaluation_policy": "symmetric",
        "parameter_tuning": False,
        "consistent_ocr_predictions": int(
            report.loc[
                report["condition"].isin([
                    "A_baseline", "B_image_only"
                ]),
                "prediction_consistent",
            ].sum()
        ),
        "warmup_consistent_ocr_predictions": int(
            report.loc[
                report["condition"].isin([
                    "A_baseline", "B_image_only"
                ]),
                "warmup_consistent",
            ].sum()
        ),
        "current_session_seconds": elapsed,
        "output_sha256": {
            filename: sha256_file(
                OUTPUT_DIR / filename
            )
            for filename in tables
        },
        "statistical_inference_completed": False,
    }

    write_json_atomic(
        OUTPUT_DIR / "final_test_report.json",
        final_report,
    )

    columns = [
        "condition",
        "images",
        "prediction_only_corpus_cer_percent",
        "prediction_only_corpus_wer_percent",
        "symmetric_corpus_cer_percent",
        "symmetric_corpus_wer_percent",
        "prediction_only_empty_predictions",
        "prediction_only_exact_matches",
        "mean_estimated_combined_ms",
    ]

    print("\nFINAL HELD-OUT TEST SUMMARY")

    print(
        summary[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nPAIRED COMPARISONS")

    print(paired.to_string(index=False))

    print("\nVALIDATION")
    print(f"Observations: {len(report)}")
    print(f"Summary groups: {len(summary)}")
    print(f"Background groups: {len(background_summary)}")

    print(
        "Consistent OCR predictions: "
        f"{final_report['consistent_ocr_predictions']}/6000"
    )

    print(
        "Warm-up consistent OCR predictions: "
        f"{final_report['warmup_consistent_ocr_predictions']}/6000"
    )

    print(f"Session seconds: {elapsed:.2f}")
    print(f"Results: {OUTPUT_DIR}")

    print("\nFINAL HELD-OUT EVALUATION COMPLETED")


if __name__ == "__main__":
    main()