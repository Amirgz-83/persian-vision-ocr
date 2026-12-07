"""Evaluate Persian text normalization on saved pilot OCR outputs."""

import hashlib
import json
import math
import unicodedata
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd

from src.config import RESULTS_ROOT
from src.metrics import calculate_ocr_metrics
from src.normalization import normalize_text
from src.normalization_presets import NORMALIZATION_PRESETS

from scripts.analyze_unicode import validate_baseline


BASELINE_PATH = (
    RESULTS_ROOT
    / "statistics"
    / "baseline"
    / "baseline_results.csv"
)

OUTPUT_DIR = (
    RESULTS_ROOT / "statistics" / "normalization"
)

FIGURE_DIR = (
    RESULTS_ROOT / "figures" / "normalization"
)

EXPECTED_SOURCE_HASH = (
    "996ef4d0be770d2091e716bf270247608"
    "aec46ecc8f3a6674128f124f459b547"
)

EXPECTED_ROWS = 4200
TIMING_REPETITIONS = 20

METRIC_COUNTS = [
    "reference_characters",
    "prediction_characters",
    "reference_words",
    "prediction_words",
    "character_errors",
    "character_substitutions",
    "character_deletions",
    "character_insertions",
    "word_errors",
    "word_substitutions",
    "word_deletions",
    "word_insertions",
]

METRIC_RATES = [
    "cer",
    "wer",
    "cer_percent",
    "wer_percent",
]


def calculate_sha256(path):
    """Return the SHA-256 checksum of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_text(text):
    """Apply the existing baseline evaluation text policy."""
    return text.rstrip("\r\n")


def load_baseline():
    """Load and validate the original pilot OCR results."""

    if not BASELINE_PATH.is_file():
        raise FileNotFoundError(BASELINE_PATH)

    source_hash = calculate_sha256(BASELINE_PATH)

    if source_hash != EXPECTED_SOURCE_HASH:
        raise RuntimeError(
            "Baseline SHA-256 checksum does not match."
        )

    df = pd.read_csv(
        BASELINE_PATH,
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype={
            "reference": str,
            "prediction": str,
        },
    )

    validate_baseline(df)

    print("Baseline SHA-256 verification: PASSED")

    return df


def verify_raw_metrics(row, metrics):
    """Check that recomputed raw metrics match saved results."""

    for key in METRIC_COUNTS:
        if int(row[key]) != int(metrics[key]):
            raise RuntimeError(
                f"Raw metric mismatch: "
                f"image={row['image_id']}, "
                f"psm={row['psm']}, metric={key}"
            )

    for key in METRIC_RATES:
        if not math.isclose(
            float(row[key]),
            float(metrics[key]),
            rel_tol=1e-6,
            abs_tol=1e-6,
        ):
            raise RuntimeError(
                f"Raw rate mismatch: "
                f"image={row['image_id']}, "
                f"psm={row['psm']}, metric={key}"
            )


def benchmark_normalization(text, config):
    """Measure mean prediction normalization latency."""

    expected = normalize_text(text, config)

    start = perf_counter()

    for _ in range(TIMING_REPETITIONS):
        result = normalize_text(text, config)

    elapsed_ms = (
        (perf_counter() - start)
        * 1000
        / TIMING_REPETITIONS
    )

    if result != expected:
        raise RuntimeError(
            "Normalization output is inconsistent."
        )

    return expected, elapsed_ms


def prefix_metrics(metrics, prefix):
    """Prefix metric names to preserve evaluation conditions."""

    return {
        f"{prefix}_{key}": value
        for key, value in metrics.items()
    }


def evaluate_observations(df):
    """Evaluate every OCR observation and normalization preset."""

    records = []

    for index, row in enumerate(
        df.to_dict("records"),
        start=1,
    ):
        reference = prepare_text(row["reference"])
        prediction = prepare_text(row["prediction"])

        raw_metrics = calculate_ocr_metrics(
            reference,
            prediction,
        )

        verify_raw_metrics(row, raw_metrics)

        for preset_name, config in NORMALIZATION_PRESETS.items():

            normalized_reference = normalize_text(
                reference,
                config,
            )

            normalized_prediction, latency_ms = (
                benchmark_normalization(
                    prediction,
                    config,
                )
            )

            if not normalized_reference.strip():
                raise RuntimeError(
                    "Normalization produced an empty reference."
                )

            if normalize_text(
                normalized_reference,
                config,
            ) != normalized_reference:
                raise RuntimeError(
                    "Reference idempotence check failed."
                )

            if normalize_text(
                normalized_prediction,
                config,
            ) != normalized_prediction:
                raise RuntimeError(
                    "Prediction idempotence check failed."
                )

            symmetric_metrics = calculate_ocr_metrics(
                normalized_reference,
                normalized_prediction,
            )

            prediction_only_metrics = calculate_ocr_metrics(
                reference,
                normalized_prediction,
            )

            if preset_name == "N00_raw":
                if normalized_reference != reference:
                    raise RuntimeError(
                        "Raw reference changed."
                    )

                if normalized_prediction != prediction:
                    raise RuntimeError(
                        "Raw prediction changed."
                    )

                if symmetric_metrics != raw_metrics:
                    raise RuntimeError(
                        "Raw symmetric metrics changed."
                    )

                if prediction_only_metrics != raw_metrics:
                    raise RuntimeError(
                        "Raw prediction-only metrics changed."
                    )

            record = {
                "image_id": row["image_id"],
                "background_group": row["background_group"],
                "background_type": row["background_type"],
                "font": row["font"],
                "font_size": row["font_size"],
                "distortion": row["distortion"],
                "blur": row["blur"],
                "psm": row["psm"],
                "preset": preset_name,
                "reference_original": row["reference"],
                "prediction_original": row["prediction"],
                "reference_evaluation": reference,
                "prediction_evaluation": prediction,
                "reference_normalized": normalized_reference,
                "prediction_normalized": normalized_prediction,
                "reference_changed": (
                    normalized_reference != reference
                ),
                "prediction_changed": (
                    normalized_prediction != prediction
                ),
                "reference_length_delta": (
                    len(normalized_reference) - len(reference)
                ),
                "prediction_length_delta": (
                    len(normalized_prediction) - len(prediction)
                ),
                "reference_zwnj_before": reference.count("\u200c"),
                "reference_zwnj_after": (
                    normalized_reference.count("\u200c")
                ),
                "prediction_zwnj_before": prediction.count("\u200c"),
                "prediction_zwnj_after": (
                    normalized_prediction.count("\u200c")
                ),
                "raw_exact_match": reference == prediction,
                "symmetric_exact_match": (
                    normalized_reference == normalized_prediction
                ),
                "prediction_only_exact_match": (
                    reference == normalized_prediction
                ),
                "normalization_ms": latency_ms,
                "ocr_ms": row["processing_ms"],
            }

            record.update(
                prefix_metrics(raw_metrics, "raw")
            )

            record.update(
                prefix_metrics(
                    symmetric_metrics,
                    "symmetric",
                )
            )

            record.update(
                prefix_metrics(
                    prediction_only_metrics,
                    "prediction_only",
                )
            )

            record["symmetric_cer_delta_pp"] = (
                symmetric_metrics["cer_percent"]
                - raw_metrics["cer_percent"]
            )

            record["symmetric_wer_delta_pp"] = (
                symmetric_metrics["wer_percent"]
                - raw_metrics["wer_percent"]
            )

            record["prediction_only_cer_delta_pp"] = (
                prediction_only_metrics["cer_percent"]
                - raw_metrics["cer_percent"]
            )

            record["prediction_only_wer_delta_pp"] = (
                prediction_only_metrics["wer_percent"]
                - raw_metrics["wer_percent"]
            )

            records.append(record)

        if index % 50 == 0:
            print(
                f"Processed {index}/{len(df)} "
                "baseline observations"
            )

    return pd.DataFrame(records)


def validate_results(results):
    """Validate experimental coverage and metric integrity."""

    if len(results) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_ROWS} observations, "
            f"received {len(results)}."
        )

    keys = [
        "image_id",
        "psm",
        "preset",
    ]

    if results.duplicated(keys).any():
        raise RuntimeError(
            "Duplicate experimental observations."
        )

    group_sizes = results.groupby(
        ["psm", "preset"]
    ).size()

    if len(group_sizes) != 42:
        raise RuntimeError(
            "Unexpected number of experimental groups."
        )

    if not group_sizes.eq(100).all():
        raise RuntimeError(
            "Incomplete experimental groups."
        )

    for prefix in [
        "raw",
        "symmetric",
        "prediction_only",
    ]:
        for unit in ["character", "word"]:

            calculated_errors = (
                results[f"{prefix}_{unit}_substitutions"]
                + results[f"{prefix}_{unit}_deletions"]
                + results[f"{prefix}_{unit}_insertions"]
            )

            if not calculated_errors.eq(
                results[f"{prefix}_{unit}_errors"]
            ).all():
                raise RuntimeError(
                    f"Invalid {prefix} {unit} error totals."
                )

    for name, config in NORMALIZATION_PRESETS.items():

        if config.zwnj_mode == "preserve":
            subset = results[
                results["preset"] == name
            ]

            if not subset[
                "reference_zwnj_before"
            ].eq(
                subset["reference_zwnj_after"]
            ).all():
                raise RuntimeError(
                    f"Reference ZWNJ changed in {name}."
                )

            if not subset[
                "prediction_zwnj_before"
            ].eq(
                subset["prediction_zwnj_after"]
            ).all():
                raise RuntimeError(
                    f"Prediction ZWNJ changed in {name}."
                )

    print("Experimental coverage: PASSED")
    print("Metric decomposition: PASSED")
    print("ZWNJ preservation policy: PASSED")


def aggregate_metrics(results, group_columns):
    """Calculate corpus-level metrics for experimental groups."""

    records = []

    grouped = results.groupby(
        group_columns,
        sort=True,
    )

    for group_keys, group in grouped:

        if not isinstance(group_keys, tuple):
            group_keys = (group_keys,)

        record = dict(
            zip(group_columns, group_keys)
        )

        record["observations"] = len(group)

        for prefix in [
            "raw",
            "symmetric",
            "prediction_only",
        ]:
            for key in METRIC_COUNTS:

                record[f"{prefix}_{key}"] = int(
                    group[f"{prefix}_{key}"].sum()
                )

            character_errors = record[
                f"{prefix}_character_errors"
            ]

            word_errors = record[
                f"{prefix}_word_errors"
            ]

            reference_characters = record[
                f"{prefix}_reference_characters"
            ]

            reference_words = record[
                f"{prefix}_reference_words"
            ]

            record[f"{prefix}_corpus_cer_percent"] = (
                character_errors
                / reference_characters
                * 100
            )

            record[f"{prefix}_corpus_wer_percent"] = (
                word_errors
                / reference_words
                * 100
            )

            record[f"{prefix}_macro_cer_percent"] = (
                group[f"{prefix}_cer_percent"].mean()
            )

            record[f"{prefix}_macro_wer_percent"] = (
                group[f"{prefix}_wer_percent"].mean()
            )

            record[f"{prefix}_exact_matches"] = int(
                group[f"{prefix}_exact_match"].sum()
            )

            record[f"{prefix}_empty_predictions"] = int(
                group[f"{prefix}_empty_prediction"].sum()
            )

        record["symmetric_cer_delta_pp"] = (
            record["symmetric_corpus_cer_percent"]
            - record["raw_corpus_cer_percent"]
        )

        record["symmetric_wer_delta_pp"] = (
            record["symmetric_corpus_wer_percent"]
            - record["raw_corpus_wer_percent"]
        )

        record["prediction_only_cer_delta_pp"] = (
            record["prediction_only_corpus_cer_percent"]
            - record["raw_corpus_cer_percent"]
        )

        record["prediction_only_wer_delta_pp"] = (
            record["prediction_only_corpus_wer_percent"]
            - record["raw_corpus_wer_percent"]
        )

        record["symmetric_character_error_delta"] = (
            record["symmetric_character_errors"]
            - record["raw_character_errors"]
        )

        record["reference_length_delta"] = (
            record["symmetric_reference_characters"]
            - record["raw_reference_characters"]
        )

        record["reference_word_delta"] = (
            record["symmetric_reference_words"]
            - record["raw_reference_words"]
        )

        record["references_changed"] = int(
            group["reference_changed"].sum()
        )

        record["predictions_changed"] = int(
            group["prediction_changed"].sum()
        )

        delta = group["symmetric_cer_delta_pp"]

        record["cer_improved_images"] = int(
            (delta < -1e-9).sum()
        )

        record["cer_worsened_images"] = int(
            (delta > 1e-9).sum()
        )

        record["cer_unchanged_images"] = int(
            (delta.abs() <= 1e-9).sum()
        )

        record["mean_normalization_ms"] = (
            group["normalization_ms"].mean()
        )

        record["median_normalization_ms"] = (
            group["normalization_ms"].median()
        )

        records.append(record)

    return pd.DataFrame(records)


def generate_figures(summary):
    """Generate comparative normalization figures."""

    for metric in ["cer", "wer"]:

        value_column = (
            f"symmetric_corpus_{metric}_percent"
        )

        pivot = summary.pivot(
            index="preset",
            columns="psm",
            values=value_column,
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(15, 7),
            rot=45,
        )

        ax.set_title(
            f"Symmetric Normalization: "
            f"Corpus {metric.upper()}"
        )

        ax.set_xlabel("Normalization Preset")
        ax.set_ylabel(f"{metric.upper()} (%)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(title="PSM")

        fig = ax.get_figure()
        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR / f"normalization_{metric}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

    pivot = summary.pivot(
        index="preset",
        columns="psm",
        values="symmetric_cer_delta_pp",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(15, 7),
        rot=45,
    )

    ax.axhline(0, linewidth=1)

    ax.set_title(
        "Change in Corpus CER After Normalization"
    )

    ax.set_ylabel("CER Change (Percentage Points)")
    ax.set_xlabel("Normalization Preset")
    ax.grid(axis="y", alpha=0.25)

    fig = ax.get_figure()
    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "normalization_cer_delta.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    subset = summary[
        summary["psm"] == 6
    ].set_index("preset")

    columns = [
        "raw_corpus_cer_percent",
        "symmetric_corpus_cer_percent",
        "prediction_only_corpus_cer_percent",
    ]

    ax = subset[columns].plot(
        kind="bar",
        figsize=(15, 7),
        rot=45,
    )

    ax.set_title(
        "PSM 6: Comparison of Evaluation Policies"
    )

    ax.set_ylabel("Corpus CER (%)")
    ax.set_xlabel("Normalization Preset")
    ax.legend(
        [
            "Raw",
            "Symmetric",
            "Prediction Only",
        ]
    )
    ax.grid(axis="y", alpha=0.25)

    fig = ax.get_figure()
    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / "normalization_evaluation_policies.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    """Run the comparative pilot normalization experiment."""

    print("=" * 70)
    print("PERSIAN OCR NORMALIZATION EVALUATION")
    print("=" * 70)

    df = load_baseline()

    print(f"Baseline observations: {len(df)}")
    print(f"Normalization presets: {len(NORMALIZATION_PRESETS)}")
    print(f"Expected observations: {EXPECTED_ROWS}")

    results = evaluate_observations(df)

    validate_results(results)

    summary = aggregate_metrics(
        results,
        ["psm", "preset"],
    )

    background_summary = aggregate_metrics(
        results,
        ["psm", "preset", "background_group"],
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        OUTPUT_DIR / "normalization_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        OUTPUT_DIR / "normalization_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    background_summary.to_csv(
        OUTPUT_DIR
        / "normalization_background_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    generate_figures(summary)

    source_hash_after = calculate_sha256(
        BASELINE_PATH
    )

    if source_hash_after != EXPECTED_SOURCE_HASH:
        raise RuntimeError(
            "Original baseline file was modified."
        )

    report = {
        "experiment": "Pilot normalization evaluation",
        "source_file": BASELINE_PATH.name,
        "source_sha256": EXPECTED_SOURCE_HASH,
        "source_preserved": True,
        "unicode_database": unicodedata.unidata_version,
        "dataset_split": "pilot",
        "unique_images": 100,
        "baseline_observations": len(df),
        "psm_modes": [6, 7, 13],
        "normalization_presets": len(
            NORMALIZATION_PRESETS
        ),
        "total_observations": len(results),
        "evaluation_policies": [
            "raw",
            "symmetric",
            "prediction_only",
        ],
        "ocr_reexecuted": False,
        "prediction_timing_repetitions": (
            TIMING_REPETITIONS
        ),
        "evaluation_text_policy": (
            "Strip trailing CR and LF before normalization"
        ),
        "primary_metric": "Corpus CER",
        "presets": {
            name: config.to_dict()
            for name, config
            in NORMALIZATION_PRESETS.items()
        },
    }

    with (
        OUTPUT_DIR
        / "normalization_experiment_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4,
        )

    display_columns = [
        "psm",
        "preset",
        "raw_corpus_cer_percent",
        "symmetric_corpus_cer_percent",
        "symmetric_cer_delta_pp",
        "raw_corpus_wer_percent",
        "symmetric_corpus_wer_percent",
        "prediction_only_corpus_cer_percent",
        "reference_length_delta",
        "mean_normalization_ms",
    ]

    print("\nNORMALIZATION EXPERIMENT SUMMARY")
    print("-" * 70)

    print(
        summary[display_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nEXPERIMENT VALIDATION")
    print("-" * 70)
    print(f"Total observations: {len(results)}")
    print(f"Summary groups: {len(summary)}")
    print(
        f"Background groups: "
        f"{len(background_summary)}"
    )
    print("Raw baseline reproduction: PASSED")
    print("Normalization idempotence: PASSED")
    print("Source preservation: PASSED")

    print(f"\nStatistics directory: {OUTPUT_DIR}")
    print(f"Figures directory: {FIGURE_DIR}")

    print(
        "\nNORMALIZATION EVALUATION "
        "COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()