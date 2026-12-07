"""Factorial ablation analysis of Persian OCR components."""

import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import RESULTS_ROOT


SOURCE_PATH = (
    RESULTS_ROOT / "statistics" / "combined"
    / "combined_results.csv"
)

OUTPUT_DIR = (
    RESULTS_ROOT / "statistics" / "ablation"
)

FIGURE_DIR = (
    RESULTS_ROOT / "figures" / "ablation"
)

POLICIES = [
    "N10_conservative",
    "N11_conservative_digits",
    "N12_standard",
    "N13_extended",
]

PSM_MODES = [6, 7]

CONDITIONS = {
    "A_baseline": ("P00_raw", "N00_raw"),
    "B_image_only": ("U01_cubic_2x", "N00_raw"),
    "C_text_only": ("P00_raw", None),
    "D_combined": ("U01_cubic_2x", None),
}


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source():
    df = pd.read_csv(
        SOURCE_PATH,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    if len(df) != 100000:
        raise RuntimeError("Unexpected source size.")

    if df["image_id"].nunique() != 1000:
        raise RuntimeError("Unexpected image count.")

    keys = [
        "image_id", "psm",
        "preprocessing", "preset",
    ]

    if df.duplicated(keys).any():
        raise RuntimeError("Duplicate observations.")

    groups = df.groupby(
        ["psm", "preprocessing", "preset"]
    ).size()

    if len(groups) != 100 or not groups.eq(1000).all():
        raise RuntimeError("Incomplete source coverage.")

    return df


def collect_conditions(df):
    records = []

    for psm in PSM_MODES:
        for policy in POLICIES:
            for condition, (prep, norm) in CONDITIONS.items():

                selected_policy = (
                    policy if norm is None else norm
                )

                subset = df[
                    (df["psm"] == psm)
                    & (df["preprocessing"] == prep)
                    & (df["preset"] == selected_policy)
                ].copy()

                if len(subset) != 1000:
                    raise RuntimeError("Incomplete ablation group.")

                subset["condition"] = condition
                subset["ablation_policy"] = policy

                records.append(subset)

    return pd.concat(records, ignore_index=True)


def validate_conditions(df):
    if len(df) != 32000:
        raise RuntimeError("Incorrect ablation size.")

    keys = [
        "image_id", "psm",
        "ablation_policy", "condition",
    ]

    if df.duplicated(keys).any():
        raise RuntimeError("Duplicate ablation records.")

    groups = df.groupby(
        ["psm", "ablation_policy", "condition"]
    ).size()

    if len(groups) != 32 or not groups.eq(1000).all():
        raise RuntimeError("Incomplete ablation conditions.")

    for column in [
        "raw_reference_characters",
        "raw_reference_words",
    ]:
        if not df.groupby("image_id")[
            column
        ].nunique().eq(1).all():
            raise RuntimeError("Reference denominator mismatch.")

    for unit in ["characters", "words"]:
        if not df[
            f"raw_reference_{unit}"
        ].eq(
            df[f"prediction_only_reference_{unit}"]
        ).all():
            raise RuntimeError("Prediction-only reference changed.")

    print("Ablation coverage: PASSED")
    print("Reference denominator validation: PASSED")


def summarize(df, grouping):
    records = []

    for keys, group in df.groupby(grouping):

        if not isinstance(keys, tuple):
            keys = (keys,)

        record = dict(zip(grouping, keys))
        record["images"] = len(group)

        for prefix in [
            "raw",
            "prediction_only",
            "symmetric",
        ]:
            for metric, unit in [
                ("cer", "character"),
                ("wer", "word"),
            ]:
                errors = int(
                    group[f"{prefix}_{unit}_errors"].sum()
                )

                denominator = int(
                    group[
                        f"{prefix}_reference_{unit}s"
                    ].sum()
                )

                record[f"{prefix}_{unit}_errors"] = errors

                record[
                    f"{prefix}_reference_{unit}s"
                ] = denominator

                record[
                    f"{prefix}_corpus_{metric}_percent"
                ] = 100 * errors / denominator

            record[f"{prefix}_empty_predictions"] = int(
                group[f"{prefix}_empty_prediction"].sum()
            )

            record[f"{prefix}_exact_matches"] = int(
                group[f"{prefix}_exact_match"].sum()
            )

        delta = (
            group["prediction_only_character_errors"]
            - group["raw_character_errors"]
        )

        record["text_improved_images"] = int(
            (delta < 0).sum()
        )

        record["text_unchanged_images"] = int(
            (delta == 0).sum()
        )

        record["text_worsened_images"] = int(
            (delta > 0).sum()
        )

        record["references_changed"] = int(
            group["reference_changed"].sum()
        )

        record["predictions_changed"] = int(
            group["prediction_changed"].sum()
        )

        record["mean_estimated_combined_ms"] = float(
            group["estimated_combined_ms"].mean()
        )

        records.append(record)

    return pd.DataFrame(records)


def calculate_component_effects(summary):
    records = []

    for (psm, policy), group in summary.groupby(
        ["psm", "ablation_policy"]
    ):
        indexed = group.set_index("condition")

        record = {
            "psm": psm,
            "ablation_policy": policy,
        }

        for metric in ["cer", "wer"]:

            column = (
                f"prediction_only_corpus_{metric}_percent"
            )

            a = float(indexed.loc["A_baseline", column])
            b = float(indexed.loc["B_image_only", column])
            c = float(indexed.loc["C_text_only", column])
            d = float(indexed.loc["D_combined", column])

            record.update({
                f"A_{metric}": a,
                f"B_{metric}": b,
                f"C_{metric}": c,
                f"D_{metric}": d,

                f"image_effect_{metric}_pp": b - a,

                f"text_effect_raw_{metric}_pp": c - a,

                f"text_effect_upscaled_{metric}_pp": d - b,

                f"combined_effect_{metric}_pp": d - a,

                f"interaction_{metric}_pp": (
                    d - b - c + a
                ),

                f"relative_{metric}_reduction_percent": (
                    100 * (a - d) / a
                ),
            })

        records.append(record)

    return pd.DataFrame(records)


def paired_image_analysis(df):
    records = []

    for (psm, policy), group in df.groupby(
        ["psm", "ablation_policy"]
    ):
        pivot = group.pivot(
            index="image_id",
            columns="condition",
            values="prediction_only_character_errors",
        )

        comparisons = {
            "B_vs_A": ("B_image_only", "A_baseline"),
            "C_vs_A": ("C_text_only", "A_baseline"),
            "D_vs_B": ("D_combined", "B_image_only"),
            "D_vs_A": ("D_combined", "A_baseline"),
        }

        for name, (current, baseline) in comparisons.items():

            delta = pivot[current] - pivot[baseline]

            records.append({
                "psm": psm,
                "ablation_policy": policy,
                "comparison": name,
                "images": len(delta),
                "improved": int((delta < 0).sum()),
                "unchanged": int((delta == 0).sum()),
                "worsened": int((delta > 0).sum()),
                "character_error_delta": int(delta.sum()),
            })

    return pd.DataFrame(records)


def generate_figures(summary):
    order = list(CONDITIONS)

    subset = summary[
        (summary["psm"] == 7)
        & (
            summary["ablation_policy"]
            == "N12_standard"
        )
    ].set_index("condition").reindex(order)

    for metric in ["cer", "wer"]:

        values = subset[
            f"prediction_only_corpus_{metric}_percent"
        ]

        fig, ax = plt.subplots(figsize=(9, 6))

        bars = ax.bar(
            ["Baseline", "Image only", "Text only", "Combined"],
            values,
        )

        ax.bar_label(
            bars,
            fmt="%.3f%%",
            padding=4,
        )

        ax.set_ylim(
            0,
            float(values.max()) * 1.18,
        )

        ax.set_ylabel(f"Corpus {metric.upper()} (%)")
        ax.set_title(
            f"Ablation Study — PSM 7 — {metric.upper()}"
        )
        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR / f"ablation_{metric}.png",
            dpi=300,
        )

        plt.close(fig)


def main():
    print("=" * 70)
    print("PERSIAN OCR — ABLATION STUDY")
    print("=" * 70)

    source_hash = sha256_file(SOURCE_PATH)

    source = load_source()

    results = collect_conditions(source)

    validate_conditions(results)

    summary = summarize(
        results,
        ["psm", "ablation_policy", "condition"],
    )

    background_summary = summarize(
        results,
        [
            "psm",
            "ablation_policy",
            "condition",
            "background_group",
        ],
    )

    effects = calculate_component_effects(summary)

    paired = paired_image_analysis(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    tables = {
        "ablation_summary.csv": summary,
        "ablation_background_summary.csv": background_summary,
        "ablation_component_effects.csv": effects,
        "ablation_paired_comparisons.csv": paired,
    }

    for filename, table in tables.items():
        table.to_csv(
            OUTPUT_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

    generate_figures(summary)

    if sha256_file(SOURCE_PATH) != source_hash:
        raise RuntimeError("Source file changed.")

    report = {
        "experiment": "Development factorial ablation",
        "dataset_partition": "development",
        "source_sha256": source_hash,
        "unique_images": 1000,
        "ablation_records": len(results),
        "summary_groups": len(summary),
        "background_groups": len(background_summary),
        "normalization_policies": POLICIES,
        "primary_evaluation_policy": "prediction_only",
        "ocr_reexecuted": False,
        "normalization_reexecuted": False,
        "source_preserved": True,
    }

    (OUTPUT_DIR / "ablation_report.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    columns = [
        "psm",
        "ablation_policy",
        "A_cer",
        "B_cer",
        "C_cer",
        "D_cer",
        "image_effect_cer_pp",
        "text_effect_upscaled_cer_pp",
        "interaction_cer_pp",
        "relative_cer_reduction_percent",
    ]

    print("\nCOMPONENT EFFECTS")

    print(
        effects[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nPSM 7 — NORMALIZATION EFFECT AFTER UPSCALING")

    selected = paired[
        (paired["psm"] == 7)
        & (paired["comparison"] == "D_vs_B")
    ]

    print(selected.to_string(index=False))

    print("\nPSM 7 — COMBINED CONFIGURATIONS")

    selected = summary[
        (summary["psm"] == 7)
        & (summary["condition"] == "D_combined")
    ]

    columns = [
        "ablation_policy",
        "prediction_only_corpus_cer_percent",
        "prediction_only_corpus_wer_percent",
        "symmetric_corpus_cer_percent",
        "text_improved_images",
        "text_worsened_images",
        "prediction_only_empty_predictions",
        "prediction_only_exact_matches",
    ]

    print(
        selected[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nVALIDATION")
    print(f"Ablation records: {len(results)}")
    print(f"Summary groups: {len(summary)}")
    print(f"Background groups: {len(background_summary)}")
    print("Source preservation: PASSED")
    print(f"Statistics: {OUTPUT_DIR}")
    print(f"Figures: {FIGURE_DIR}")
    print("\nABLATION STUDY COMPLETED")


if __name__ == "__main__":
    main()