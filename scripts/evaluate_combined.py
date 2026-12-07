"""Evaluate combined preprocessing and Persian text normalization."""

import hashlib
import json
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd

from src.config import RESULTS_ROOT
from src.metrics import (
    calculate_ocr_metrics,
    prepare_evaluation_text,
)
from src.normalization import normalize_text
from src.normalization_presets import (
    get_normalization_preset,
)

from scripts.evaluate_normalization import (
    verify_raw_metrics,
    prefix_metrics,
    aggregate_metrics,
)


SOURCE_PATH = (
    RESULTS_ROOT
    / "statistics"
    / "development"
    / "development_results.csv"
)

OUTPUT_DIR = (
    RESULTS_ROOT / "statistics" / "combined"
)

FIGURE_DIR = (
    RESULTS_ROOT / "figures" / "combined"
)

NORMALIZATION_NAMES = [
    "N00_raw",
    "N10_conservative",
    "N11_conservative_digits",
    "N12_standard",
    "N13_extended",
]

EXPECTED_SOURCE_ROWS = 20000
EXPECTED_ROWS = 100000


def sha256_file(path):
    """Calculate the SHA-256 checksum of a file."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_source():
    """Load and validate saved development OCR outputs."""

    df = pd.read_csv(
        SOURCE_PATH,
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype={
            "reference": str,
            "prediction": str,
        },
    )

    if len(df) != EXPECTED_SOURCE_ROWS:
        raise RuntimeError("Incorrect source row count.")

    if df["image_id"].nunique() != 1000:
        raise RuntimeError("Incorrect image count.")

    if df.duplicated([
        "image_id",
        "psm",
        "preprocessing",
    ]).any():
        raise RuntimeError("Duplicate observations.")

    groups = df.groupby([
        "psm",
        "preprocessing",
    ]).size()

    if len(groups) != 20:
        raise RuntimeError("Incorrect configuration count.")

    if not groups.eq(1000).all():
        raise RuntimeError("Incomplete source groups.")

    if set(df["psm"]) != {6, 7}:
        raise RuntimeError("Unexpected PSM modes.")

    if not df["language"].eq("fas").all():
        raise RuntimeError("Unexpected OCR language.")

    if not df["oem"].eq(1).all():
        raise RuntimeError("Unexpected OEM configuration.")

    if not df.groupby("image_id")[
        "reference"
    ].nunique().eq(1).all():
        raise RuntimeError("Inconsistent reference annotations.")

    print("Source validation: PASSED")

    return df


def evaluate(df):
    """Evaluate every saved prediction under each text policy."""

    records = []

    for index, row in enumerate(
        df.to_dict("records"),
        start=1,
    ):

        reference = prepare_evaluation_text(
            row["reference"]
        )

        prediction = prepare_evaluation_text(
            row["prediction"]
        )

        raw = calculate_ocr_metrics(
            reference,
            prediction,
        )

        verify_raw_metrics(row, raw)

        for name in NORMALIZATION_NAMES:

            config = get_normalization_preset(name)

            normalized_reference = normalize_text(
                reference,
                config,
            )

            start = perf_counter()

            normalized_prediction = normalize_text(
                prediction,
                config,
            )

            normalization_ms = (
                perf_counter() - start
            ) * 1000

            if not normalized_reference.strip():
                raise RuntimeError("Empty normalized reference.")

            if normalize_text(
                normalized_reference,
                config,
            ) != normalized_reference:
                raise RuntimeError("Reference idempotence failed.")

            if normalize_text(
                normalized_prediction,
                config,
            ) != normalized_prediction:
                raise RuntimeError("Prediction idempotence failed.")

            if reference.count("\u200c") != (
                normalized_reference.count("\u200c")
            ):
                raise RuntimeError("Reference ZWNJ changed.")

            if prediction.count("\u200c") != (
                normalized_prediction.count("\u200c")
            ):
                raise RuntimeError("Prediction ZWNJ changed.")

            symmetric = calculate_ocr_metrics(
                normalized_reference,
                normalized_prediction,
            )

            prediction_only = calculate_ocr_metrics(
                reference,
                normalized_prediction,
            )

            if name == "N00_raw":

                if symmetric != raw:
                    raise RuntimeError("Raw metrics changed.")

                if prediction_only != raw:
                    raise RuntimeError("Raw prediction metrics changed.")

            record = {
                "image_id": row["image_id"],
                "background_group": row["background_group"],
                "background_type": row["background_type"],
                "font": row["font"],
                "font_size": row["font_size"],
                "distortion": row["distortion"],
                "blur": row["blur"],
                "psm": row["psm"],
                "preprocessing": row["preprocessing"],
                "preset": name,

                "reference_changed": (
                    normalized_reference != reference
                ),

                "prediction_changed": (
                    normalized_prediction != prediction
                ),

                "raw_exact_match": (
                    reference == prediction
                ),

                "symmetric_exact_match": (
                    normalized_reference
                    == normalized_prediction
                ),

                "prediction_only_exact_match": (
                    reference == normalized_prediction
                ),

                "normalization_ms": normalization_ms,

                "image_pipeline_ms": row[
                    "estimated_pipeline_ms"
                ],

                "estimated_combined_ms": (
                    row["estimated_pipeline_ms"]
                    + normalization_ms
                ),

                **prefix_metrics(raw, "raw"),

                **prefix_metrics(
                    symmetric,
                    "symmetric",
                ),

                **prefix_metrics(
                    prediction_only,
                    "prediction_only",
                ),
            }

            for metric in ["cer", "wer"]:

                record[f"symmetric_{metric}_delta_pp"] = (
                    symmetric[f"{metric}_percent"]
                    - raw[f"{metric}_percent"]
                )

                record[f"prediction_only_{metric}_delta_pp"] = (
                    prediction_only[f"{metric}_percent"]
                    - raw[f"{metric}_percent"]
                )

            records.append(record)

        if index % 1000 == 0:

            print(
                f"Processed {index}/{len(df)} "
                f"| Records: {len(records)}",
                flush=True,
            )

    return pd.DataFrame(records)


def validate_results(results):
    """Verify complete paired experimental coverage."""

    if len(results) != EXPECTED_ROWS:
        raise RuntimeError("Incorrect result count.")

    keys = [
        "image_id",
        "psm",
        "preprocessing",
        "preset",
    ]

    if results.duplicated(keys).any():
        raise RuntimeError("Duplicate combined observations.")

    groups = results.groupby([
        "psm",
        "preprocessing",
        "preset",
    ]).size()

    if len(groups) != 100:
        raise RuntimeError("Incorrect group count.")

    if not groups.eq(1000).all():
        raise RuntimeError("Incomplete experimental groups.")

    for prefix in [
        "raw",
        "symmetric",
        "prediction_only",
    ]:
        for unit in ["character", "word"]:

            total = (
                results[f"{prefix}_{unit}_substitutions"]
                + results[f"{prefix}_{unit}_deletions"]
                + results[f"{prefix}_{unit}_insertions"]
            )

            if not total.eq(
                results[f"{prefix}_{unit}_errors"]
            ).all():
                raise RuntimeError("Invalid metric decomposition.")

    print("Experimental coverage: PASSED")
    print("Metric decomposition: PASSED")
    print("Raw metric reproduction: PASSED")
    print("Idempotence and ZWNJ preservation: PASSED")


def generate_figures(summary):
    """Compare normalization policies for the leading image settings."""

    subset = summary[
        (summary["psm"] == 7)
        & summary["preprocessing"].isin([
            "P00_raw",
            "U01_cubic_2x",
            "U02_cubic_3x",
        ])
    ]

    for metric in ["cer", "wer"]:

        pivot = subset.pivot(
            index="preset",
            columns="preprocessing",
            values=f"symmetric_corpus_{metric}_percent",
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(12, 6),
            rot=20,
        )

        ax.set_title(
            f"Combined OCR Evaluation — {metric.upper()}"
        )

        ax.set_ylabel(f"{metric.upper()} (%)")
        ax.set_xlabel("Normalization preset")
        ax.grid(axis="y", alpha=0.25)

        fig = ax.get_figure()
        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR / f"combined_{metric}.png",
            dpi=300,
        )

        plt.close(fig)

    subset = summary[
        (summary["psm"] == 7)
        & (
            summary["preprocessing"]
            == "U01_cubic_2x"
        )
    ].set_index("preset")

    columns = [
        "raw_corpus_cer_percent",
        "symmetric_corpus_cer_percent",
        "prediction_only_corpus_cer_percent",
    ]

    ax = subset[columns].plot(
        kind="bar",
        figsize=(11, 6),
        rot=20,
    )

    ax.set_title("Evaluation Policy Comparison")
    ax.set_ylabel("Corpus CER (%)")

    ax.legend([
        "Raw",
        "Symmetric",
        "Prediction only",
    ])

    ax.grid(axis="y", alpha=0.25)

    fig = ax.get_figure()
    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "combined_policies.png",
        dpi=300,
    )

    plt.close(fig)


def main():

    print("=" * 70)
    print("PERSIAN OCR — COMBINED EVALUATION")
    print("=" * 70)

    source_hash = sha256_file(SOURCE_PATH)

    df = load_source()

    print(f"Source SHA-256: {source_hash}")
    print(f"Source observations: {len(df)}")
    print(f"Expected evaluations: {EXPECTED_ROWS}")
    print("OCR re-execution: DISABLED")

    start = perf_counter()

    results = evaluate(df)

    validate_results(results)

    summary = aggregate_metrics(
        results,
        ["psm", "preprocessing", "preset"],
    )

    background_summary = aggregate_metrics(
        results,
        [
            "psm",
            "preprocessing",
            "preset",
            "background_group",
        ],
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    tables = {
        "combined_results.csv": results,
        "combined_summary.csv": summary,
        "combined_background_summary.csv":
            background_summary,
    }

    for filename, table in tables.items():

        table.to_csv(
            OUTPUT_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

    generate_figures(summary)

    if sha256_file(SOURCE_PATH) != source_hash:
        raise RuntimeError("Development source changed.")

    report = {
        "experiment": "Combined OCR development evaluation",
        "dataset_partition": "development",
        "source_sha256": source_hash,
        "source_preserved": True,
        "unique_images": 1000,
        "source_observations": len(df),
        "combined_observations": len(results),
        "summary_groups": len(summary),
        "background_groups": len(background_summary),
        "ocr_reexecuted": False,
        "normalization_presets": {
            name: get_normalization_preset(name).to_dict()
            for name in NORMALIZATION_NAMES
        },
        "evaluation_policies": [
            "raw",
            "symmetric",
            "prediction_only",
        ],
        "elapsed_seconds": perf_counter() - start,
    }

    with (
        OUTPUT_DIR / "combined_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(report, file, indent=4)

    columns = [
        "psm",
        "preprocessing",
        "preset",
        "raw_corpus_cer_percent",
        "symmetric_corpus_cer_percent",
        "prediction_only_corpus_cer_percent",
        "symmetric_corpus_wer_percent",
        "symmetric_cer_delta_pp",
        "cer_improved_images",
        "cer_worsened_images",
    ]

    selected = summary[
        summary["preprocessing"].isin([
            "P00_raw",
            "U01_cubic_2x",
        ])
    ]

    print("\nRAW AND UPSCALED CONFIGURATIONS")

    print(
        selected[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nTOP 10 SYMMETRIC RESULTS — DESCRIPTIVE ONLY")

    print(
        summary.sort_values(
            "symmetric_corpus_cer_percent"
        ).head(10)[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nVALIDATION")
    print(f"Observations: {len(results)}")
    print(f"Summary groups: {len(summary)}")
    print(f"Background groups: {len(background_summary)}")
    print("Source preservation: PASSED")
    print(f"Statistics: {OUTPUT_DIR}")
    print(f"Figures: {FIGURE_DIR}")
    print("\nCOMBINED EVALUATION COMPLETED")


if __name__ == "__main__":
    main()