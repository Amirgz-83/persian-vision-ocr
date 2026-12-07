"""Statistical analysis of the frozen Persian OCR evaluation."""

import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import RESULTS_ROOT
from scripts.evaluate_final_test import load_protocol


SOURCE_DIR = RESULTS_ROOT / "statistics" / "final_test"

OUTPUT_DIR = RESULTS_ROOT / "statistics" / "final_analysis"

FIGURE_DIR = RESULTS_ROOT / "figures" / "final_analysis"

SOURCE_PATH = SOURCE_DIR / "final_test_results.csv"

REPORT_PATH = SOURCE_DIR / "final_test_report.json"

CONDITIONS = [
    "A_baseline",
    "B_image_only",
    "C_text_only",
    "D_combined",
]

COMPARISONS = {
    "B_vs_A": ("B_image_only", "A_baseline"),
    "C_vs_A": ("C_text_only", "A_baseline"),
    "D_vs_A": ("D_combined", "A_baseline"),
    "D_vs_B": ("D_combined", "B_image_only"),
}

PRIMARY_COMPARISONS = [
    "B_vs_A",
    "C_vs_A",
    "D_vs_A",
]

BATCH_SIZE = 200


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_results(protocol):
    """Validate the completed held-out experiment."""

    report = json.loads(
        REPORT_PATH.read_text(encoding="utf-8")
    )

    if report["status"] != "completed":
        raise RuntimeError("Test evaluation incomplete.")

    if report["dataset_partition"] != "test":
        raise RuntimeError("Incorrect dataset partition.")

    if report["parameter_tuning"]:
        raise RuntimeError("Test parameter tuning detected.")

    for filename, checksum in report["output_sha256"].items():

        if sha256_file(SOURCE_DIR / filename) != checksum:
            raise RuntimeError(
                f"Output checksum mismatch: {filename}"
            )

    df = pd.read_csv(
        SOURCE_PATH,
        encoding="utf-8-sig",
        keep_default_na=False,
    )

    expected_images = protocol["expected_test_images"]

    if len(df) != expected_images * 4:
        raise RuntimeError("Incorrect observation count.")

    if df.duplicated(["image_id", "condition"]).any():
        raise RuntimeError("Duplicate observations.")

    if set(df["condition"]) != set(CONDITIONS):
        raise RuntimeError("Incorrect conditions.")

    coverage = df.groupby("image_id")["condition"].nunique()

    if len(coverage) != expected_images:
        raise RuntimeError("Incorrect image count.")

    if not coverage.eq(4).all():
        raise RuntimeError("Incomplete image pairs.")

    for column in [
        "background_group",
        "prediction_only_reference_characters",
        "prediction_only_reference_words",
    ]:

        if not df.groupby("image_id")[column].nunique().eq(1).all():
            raise RuntimeError(
                f"Paired metadata mismatch: {column}"
            )

    baseline = df[df["condition"] == "A_baseline"]

    distribution = (
        baseline["background_group"]
        .value_counts()
        .to_dict()
    )

    if distribution != protocol[
        "expected_background_distribution"
    ]:
        raise RuntimeError("Background distribution mismatch.")

    print("Source checksums: PASSED")
    print("Paired experimental coverage: PASSED")
    print("Reference denominator integrity: PASSED")

    return df, report


def prepare_arrays(df, metric):
    """Prepare aligned per-image errors and reference lengths."""

    if metric == "cer":
        error_column = "prediction_only_character_errors"
        length_column = "prediction_only_reference_characters"
    else:
        error_column = "prediction_only_word_errors"
        length_column = "prediction_only_reference_words"

    errors = df.pivot(
        index="image_id",
        columns="condition",
        values=error_column,
    ).sort_index()

    metadata = (
        df[df["condition"] == "A_baseline"]
        .set_index("image_id")
        .reindex(errors.index)
    )

    lengths = metadata[length_column].to_numpy(
        dtype=np.int64
    )

    backgrounds = metadata["background_group"].to_numpy()

    if np.any(lengths <= 0):
        raise RuntimeError("Invalid reference lengths.")

    arrays = errors[CONDITIONS].to_numpy(
        dtype=np.int64
    )

    if np.any(arrays < 0):
        raise RuntimeError("Negative error counts.")

    return arrays, lengths, backgrounds


def corpus_rate(errors, lengths):
    return 100 * errors.sum() / lengths.sum()


def stratified_bootstrap(
    arrays,
    lengths,
    backgrounds,
    iterations,
    seed,
):
    """Resample complete image pairs within background groups."""

    rng = np.random.default_rng(seed)

    strata = [
        np.flatnonzero(backgrounds == group)
        for group in np.unique(backgrounds)
    ]

    samples = np.empty(
        (iterations, arrays.shape[1]),
        dtype=np.float64,
    )

    for start in range(0, iterations, BATCH_SIZE):

        batch = min(BATCH_SIZE, iterations - start)

        error_sums = np.zeros(
            (batch, arrays.shape[1]),
            dtype=np.int64,
        )

        length_sums = np.zeros(
            batch,
            dtype=np.int64,
        )

        for indices in strata:

            drawn = rng.choice(
                indices,
                size=(batch, len(indices)),
                replace=True,
            )

            length_sums += lengths[drawn].sum(axis=1)

            error_sums += arrays[drawn].sum(axis=1)

        samples[start:start + batch] = (
            100 * error_sums / length_sums[:, None]
        )

    return samples


def paired_permutation(
    current,
    baseline,
    lengths,
    iterations,
    seed,
):
    """Two-sided paired sign-flip permutation test."""

    rng = np.random.default_rng(seed)

    differences = current - baseline

    denominator = lengths.sum()

    observed = abs(
        100 * differences.sum() / denominator
    )

    extreme = 0

    for start in range(0, iterations, BATCH_SIZE):

        batch = min(BATCH_SIZE, iterations - start)

        signs = (
            rng.integers(
                0,
                2,
                size=(batch, len(differences)),
                dtype=np.int8,
            ) * 2 - 1
        )

        statistics = np.abs(
            100 * (signs * differences).sum(axis=1)
            / denominator
        )

        extreme += int(
            np.count_nonzero(
                statistics >= observed - 1e-12
            )
        )

    return (extreme + 1) / (iterations + 1)


def holm_adjust(p_values):
    """Holm step-down adjusted p-values."""

    values = np.asarray(p_values, dtype=float)

    order = np.argsort(values)

    ranked = values[order]

    multipliers = len(values) - np.arange(len(values))

    adjusted = np.maximum.accumulate(
        ranked * multipliers
    )

    adjusted = np.minimum(adjusted, 1.0)

    result = np.empty_like(adjusted)

    result[order] = adjusted

    return result


def confidence_interval(samples, confidence):
    alpha = 1 - confidence

    lower, upper = np.quantile(
        samples,
        [alpha / 2, 1 - alpha / 2],
    )

    return float(lower), float(upper)


def analyze_metric(df, metric, settings):

    arrays, lengths, backgrounds = prepare_arrays(
        df, metric
    )

    seed = settings["random_seed"]

    bootstrap = stratified_bootstrap(
        arrays,
        lengths,
        backgrounds,
        settings["bootstrap_iterations"],
        seed,
    )

    confidence = settings["confidence_level"]

    rates = []

    for index, condition in enumerate(CONDITIONS):

        rate = corpus_rate(
            arrays[:, index],
            lengths,
        )

        lower, upper = confidence_interval(
            bootstrap[:, index],
            confidence,
        )

        rates.append({
            "metric": metric,
            "condition": condition,
            "images": len(lengths),
            "errors": int(arrays[:, index].sum()),
            "reference_length": int(lengths.sum()),
            "rate_percent": rate,
            "ci_lower": lower,
            "ci_upper": upper,
        })

    comparisons = []

    for index, (name, pair) in enumerate(
        COMPARISONS.items()
    ):

        current, baseline = pair

        current_index = CONDITIONS.index(current)
        baseline_index = CONDITIONS.index(baseline)

        current_errors = arrays[:, current_index]
        baseline_errors = arrays[:, baseline_index]

        current_rate = corpus_rate(
            current_errors, lengths
        )

        baseline_rate = corpus_rate(
            baseline_errors, lengths
        )

        delta = current_rate - baseline_rate

        bootstrap_delta = (
            bootstrap[:, current_index]
            - bootstrap[:, baseline_index]
        )

        lower, upper = confidence_interval(
            bootstrap_delta,
            confidence,
        )

        relative_samples = (
            100 * (
                bootstrap[:, baseline_index]
                - bootstrap[:, current_index]
            )
            / bootstrap[:, baseline_index]
        )

        relative_lower, relative_upper = confidence_interval(
            relative_samples,
            confidence,
        )

        p_value = paired_permutation(
            current_errors,
            baseline_errors,
            lengths,
            settings["permutation_iterations"],
            seed + index,
        )

        differences = (
            current_errors - baseline_errors
        )

        comparisons.append({
            "metric": metric,
            "comparison": name,
            "images": len(lengths),
            "baseline_rate": baseline_rate,
            "current_rate": current_rate,
            "delta_pp": delta,
            "ci_lower_pp": lower,
            "ci_upper_pp": upper,
            "relative_reduction_percent": (
                100 * (baseline_rate - current_rate)
                / baseline_rate
            ),
            "relative_ci_lower": relative_lower,
            "relative_ci_upper": relative_upper,
            "p_value": p_value,
            "improved": int((differences < 0).sum()),
            "unchanged": int((differences == 0).sum()),
            "worsened": int((differences > 0).sum()),
            "error_delta": int(differences.sum()),
            "analysis_family": (
                "primary"
                if metric == "cer"
                and name in PRIMARY_COMPARISONS
                else "secondary_exploratory"
            ),
        })

    comparison_df = pd.DataFrame(comparisons)

    comparison_df["holm_adjusted_p"] = np.nan

    primary = (
        comparison_df["analysis_family"] == "primary"
    )

    if primary.any():

        adjusted = holm_adjust(
            comparison_df.loc[primary, "p_value"]
        )

        comparison_df.loc[
            primary, "holm_adjusted_p"
        ] = adjusted

    comparison_df["reject_primary_null"] = (
        primary
        & (
            comparison_df["holm_adjusted_p"]
            < settings["significance_level"]
        )
    )

    interaction = (
        bootstrap[:, 3]
        - bootstrap[:, 1]
        - bootstrap[:, 2]
        + bootstrap[:, 0]
    )

    interaction_lower, interaction_upper = (
        confidence_interval(
            interaction,
            confidence,
        )
    )

    observed_rates = (
        100 * arrays.sum(axis=0) / lengths.sum()
    )

    interaction_result = {
        "metric": metric,
        "interaction_pp": float(
            observed_rates[3]
            - observed_rates[1]
            - observed_rates[2]
            + observed_rates[0]
        ),
        "ci_lower_pp": interaction_lower,
        "ci_upper_pp": interaction_upper,
        "analysis_family": "secondary_exploratory",
    }

    return (
        pd.DataFrame(rates),
        comparison_df,
        interaction_result,
    )


def analyze_backgrounds(df, settings):
    """Exploratory analysis of background-dependent effects."""

    arrays, lengths, backgrounds = prepare_arrays(
        df, "cer"
    )

    records = []
    effects = {}

    for index, group in enumerate(
        ["plain", "noisy", "texture"]
    ):

        mask = backgrounds == group

        group_errors = arrays[mask]

        group_lengths = lengths[mask]

        group_backgrounds = backgrounds[mask]

        bootstrap = stratified_bootstrap(
            group_errors,
            group_lengths,
            group_backgrounds,
            settings["bootstrap_iterations"],
            settings["random_seed"] + 100 + index,
        )

        rates = (
            100 * group_errors.sum(axis=0)
            / group_lengths.sum()
        )

        effect = bootstrap[:, 1] - bootstrap[:, 0]

        effects[group] = (
            float(rates[1] - rates[0]),
            effect,
        )

        lower, upper = confidence_interval(
            effect,
            settings["confidence_level"],
        )

        records.append({
            "background_group": group,
            "images": int(mask.sum()),
            "baseline_cer": rates[0],
            "image_only_cer": rates[1],
            "text_only_cer": rates[2],
            "combined_cer": rates[3],
            "image_effect_pp": rates[1] - rates[0],
            "image_effect_ci_lower": lower,
            "image_effect_ci_upper": upper,
            "combined_effect_pp": rates[3] - rates[0],
        })

    contrasts = []

    for first, second in [
        ("noisy", "plain"),
        ("texture", "plain"),
        ("texture", "noisy"),
    ]:

        first_point, first_boot = effects[first]

        second_point, second_boot = effects[second]

        lower, upper = confidence_interval(
            first_boot - second_boot,
            settings["confidence_level"],
        )

        contrasts.append({
            "contrast": f"{first}_minus_{second}",
            "effect_difference_pp": (
                first_point - second_point
            ),
            "ci_lower_pp": lower,
            "ci_upper_pp": upper,
            "analysis_family": "secondary_exploratory",
        })

    return (
        pd.DataFrame(records),
        pd.DataFrame(contrasts),
    )


def analyze_latency(df):
    """Summarize estimated pipeline latency."""

    records = []

    for condition, group in df.groupby("condition"):

        latency = group["estimated_combined_ms"]

        records.append({
            "condition": condition,
            "images": len(group),
            "mean_ms": float(latency.mean()),
            "median_ms": float(latency.median()),
            "std_ms": float(latency.std()),
            "p95_ms": float(latency.quantile(0.95)),
            "empty_predictions": int(
                group["prediction_only_empty_prediction"].sum()
            ),
            "exact_matches": int(
                group["prediction_only_exact_match"].sum()
            ),
        })

    return pd.DataFrame(records)


def generate_figures(rates, comparisons, backgrounds):

    labels = [
        "Baseline",
        "Image only",
        "Text only",
        "Combined",
    ]

    for metric in ["cer", "wer"]:

        selected = (
            rates[rates["metric"] == metric]
            .set_index("condition")
            .reindex(CONDITIONS)
        )

        values = selected["rate_percent"].to_numpy()

        intervals = np.array([
            values - selected["ci_lower"].to_numpy(),
            selected["ci_upper"].to_numpy() - values,
        ])

        fig, ax = plt.subplots(figsize=(9, 6))

        bars = ax.bar(
            labels,
            values,
            yerr=intervals,
            capsize=5,
        )

        ax.bar_label(
            bars,
            fmt="%.2f%%",
            padding=12,
        )

        ax.set_ylim(
            0,
            selected["ci_upper"].max() * 1.2,
        )

        ax.set_ylabel(f"Corpus {metric.upper()} (%)")

        ax.set_title(
            f"Held-out {metric.upper()} with 95% Bootstrap CIs"
        )

        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR / f"final_{metric}_confidence.png",
            dpi=300,
        )

        plt.close(fig)

    selected = comparisons[
        comparisons["metric"] == "cer"
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    values = selected["delta_pp"].to_numpy()

    intervals = np.array([
        values - selected["ci_lower_pp"].to_numpy(),
        selected["ci_upper_pp"].to_numpy() - values,
    ])

    ax.errorbar(
        values,
        selected["comparison"],
        xerr=intervals,
        fmt="o",
        capsize=5,
    )

    ax.axvline(0, linestyle="--")

    ax.set_xlabel("CER Change (Percentage Points)")

    ax.set_title("Paired CER Effects with 95% Bootstrap CIs")

    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "final_cer_effects.png",
        dpi=300,
    )

    plt.close(fig)

    selected = backgrounds.set_index(
        "background_group"
    )

    ax = selected[
        [
            "baseline_cer",
            "image_only_cer",
            "combined_cer",
        ]
    ].plot(
        kind="bar",
        figsize=(10, 6),
        rot=0,
    )

    ax.set_ylabel("Corpus CER (%)")

    ax.set_title("Held-out Performance by Background")

    ax.legend([
        "Baseline",
        "Image only",
        "Combined",
    ])

    ax.grid(axis="y", alpha=0.25)

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "final_background_comparison.png",
        dpi=300,
    )

    plt.close(fig)


def main():

    print("=" * 70)
    print("PERSIAN OCR — FINAL STATISTICAL ANALYSIS")
    print("=" * 70)

    protocol = load_protocol()

    settings = protocol["statistical_analysis"]

    source_hash = sha256_file(SOURCE_PATH)

    df, original_report = load_results(protocol)

    print(
        f"Bootstrap iterations: "
        f"{settings['bootstrap_iterations']}"
    )

    print(
        f"Permutation iterations: "
        f"{settings['permutation_iterations']}"
    )

    all_rates = []
    all_comparisons = []
    interactions = []

    for metric in ["cer", "wer"]:

        print(
            f"Analyzing {metric.upper()}...",
            flush=True,
        )

        rates, comparisons, interaction = analyze_metric(
            df,
            metric,
            settings,
        )

        all_rates.append(rates)
        all_comparisons.append(comparisons)
        interactions.append(interaction)

    rates = pd.concat(
        all_rates,
        ignore_index=True,
    )

    comparisons = pd.concat(
        all_comparisons,
        ignore_index=True,
    )

    interaction_df = pd.DataFrame(interactions)

    print(
        "Analyzing background-dependent effects...",
        flush=True,
    )

    backgrounds, contrasts = analyze_backgrounds(
        df, settings
    )

    latency = analyze_latency(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    tables = {
        "final_metric_confidence_intervals.csv": rates,
        "final_statistical_comparisons.csv": comparisons,
        "final_interaction_effects.csv": interaction_df,
        "final_background_effects.csv": backgrounds,
        "final_background_contrasts.csv": contrasts,
        "final_latency_summary.csv": latency,
    }

    for filename, table in tables.items():

        table.to_csv(
            OUTPUT_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

    generate_figures(
        rates,
        comparisons,
        backgrounds,
    )

    if sha256_file(SOURCE_PATH) != source_hash:
        raise RuntimeError("Original test results changed.")

    report = {
        "experiment": "Final statistical analysis",
        "dataset_partition": "test",
        "unique_images": 3000,
        "source_sha256": source_hash,
        "source_preserved": True,
        "protocol_sha256": original_report[
            "protocol_sha256"
        ],
        "settings": settings,
        "primary_comparisons": PRIMARY_COMPARISONS,
        "primary_metric": "corpus_cer",
        "evaluation_policy": "prediction_only",
        "confidence_intervals": (
            "Paired stratified percentile bootstrap"
        ),
        "permutation_p_value": (
            "Two-sided Monte Carlo sign-flip test "
            "with plus-one correction"
        ),
        "secondary_analyses": [
            "WER comparisons",
            "D_vs_B",
            "factorial interaction",
            "background effect contrasts",
            "latency",
        ],
        "output_sha256": {
            filename: sha256_file(
                OUTPUT_DIR / filename
            )
            for filename in tables
        },
        "status": "completed",
    }

    (
        OUTPUT_DIR / "final_statistical_report.json"
    ).write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\nCONDITION CONFIDENCE INTERVALS")

    print(
        rates.round(6).to_string(index=False)
    )

    print("\nSTATISTICAL COMPARISONS")

    columns = [
        "metric",
        "comparison",
        "delta_pp",
        "ci_lower_pp",
        "ci_upper_pp",
        "relative_reduction_percent",
        "p_value",
        "holm_adjusted_p",
        "reject_primary_null",
    ]

    print(
        comparisons[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nFACTORIAL INTERACTION EFFECTS")

    print(
        interaction_df.round(6).to_string(index=False)
    )

    print("\nBACKGROUND-SPECIFIC EFFECTS")

    print(
        backgrounds.round(6).to_string(index=False)
    )

    print("\nBACKGROUND EFFECT CONTRASTS")

    print(
        contrasts.round(6).to_string(index=False)
    )

    print("\nLATENCY AND FAILURE ANALYSIS")

    print(
        latency.round(6).to_string(index=False)
    )

    print("\nVALIDATION")
    print("Source preservation: PASSED")
    print(f"Statistics: {OUTPUT_DIR}")
    print(f"Figures: {FIGURE_DIR}")

    print("\nFINAL STATISTICAL ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()