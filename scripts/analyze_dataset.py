
"""
Persian Vision OCR
Exploratory Data Analysis (EDA).

Author: Amirhossein Goudarzi

This script analyzes the IDPL-PFOD dataset and
generates reproducible statistical reports and
scientific visualizations.
"""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.config import RESULTS_ROOT
from src.dataset import load_annotations


FIGURES_DIR = RESULTS_ROOT / "figures" / "eda"
STATISTICS_DIR = RESULTS_ROOT / "statistics"


def configure_plot_style() -> None:
    """Configure consistent scientific plot formatting."""

    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def save_figure(fig, filename: str) -> None:
    """Save a figure and release its memory."""

    output_path = FIGURES_DIR / filename

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved figure: {filename}")


def plot_category_distribution(
    df: pd.DataFrame,
    column: str,
    title: str,
    filename: str,
    sort_by_index: bool = False,
) -> None:
    """Generate a categorical frequency chart."""

    counts = df[column].value_counts()

    if sort_by_index:
        counts = counts.sort_index()

    figure, axis = plt.subplots(figsize=(11, 6))

    bars = axis.bar(
        counts.index.astype(str),
        counts.values,
        color="#3976AF",
        edgecolor="white",
    )

    axis.set_title(title)
    axis.set_xlabel(column.replace("_", " ").title())
    axis.set_ylabel("Number of Images")

    axis.tick_params(axis="x", rotation=45)

    plt.setp(
        axis.get_xticklabels(),
        ha="right",
    )

    axis.grid(
        axis="y",
        alpha=0.25,
        linestyle="--",
    )

    axis.bar_label(
        bars,
        fmt="%d",
        padding=3,
        fontsize=8,
    )

    axis.margins(y=0.15)

    save_figure(figure, filename)

    counts.rename("count").to_csv(
        STATISTICS_DIR / f"{column}_distribution.csv",
        encoding="utf-8-sig",
    )


def plot_numeric_distribution(
    series: pd.Series,
    title: str,
    xlabel: str,
    filename: str,
) -> None:
    """Generate a histogram of numerical values."""

    figure, axis = plt.subplots(figsize=(10, 6))

    axis.hist(
        series,
        bins=30,
        color="#3976AF",
        edgecolor="white",
        alpha=0.9,
    )

    axis.axvline(
        series.mean(),
        color="#B45309",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {series.mean():.2f}",
    )

    axis.axvline(
        series.median(),
        color="#15803D",
        linestyle=":",
        linewidth=2,
        label=f"Median: {series.median():.2f}",
    )

    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Number of Images")

    axis.grid(
        axis="y",
        alpha=0.25,
        linestyle="--",
    )

    axis.legend()

    save_figure(figure, filename)


def plot_font_background_heatmap(
    df: pd.DataFrame,
) -> None:
    """Visualize font and background combinations."""

    table = pd.crosstab(
        df["font"],
        df["background"],
    )

    figure, axis = plt.subplots(figsize=(12, 10))

    heatmap = axis.imshow(
        table.values,
        cmap="Blues",
        aspect="auto",
    )

    axis.set_xticks(range(len(table.columns)))
    axis.set_yticks(range(len(table.index)))

    axis.set_xticklabels(
        table.columns,
        rotation=45,
        ha="right",
    )

    axis.set_yticklabels(table.index)

    axis.set_title(
        "Font and Background Distribution"
    )

    axis.set_xlabel("Background Type")
    axis.set_ylabel("Font and Style")

    maximum = table.values.max()

    for row in range(table.shape[0]):
        for column in range(table.shape[1]):

            value = table.iloc[row, column]

            text_color = (
                "white"
                if value > maximum * 0.55
                else "black"
            )

            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=8,
                color=text_color,
            )

    figure.colorbar(
        heatmap,
        ax=axis,
        label="Number of Images",
    )

    save_figure(
        figure,
        "font_background_heatmap.png",
    )

    table.to_csv(
        STATISTICS_DIR / "font_background_crosstab.csv",
        encoding="utf-8-sig",
    )


def calculate_statistics(
    df: pd.DataFrame,
) -> dict:
    """Calculate dataset summary statistics."""

    text_counts = df["ground_truth"].value_counts()

    repeated_groups = text_counts[text_counts > 1]

    summary = {
        "dataset_name": "IDPL-PFOD",
        "total_samples": int(len(df)),
        "unique_image_ids": int(
            df["image_id"].nunique()
        ),
        "unique_ground_truth_texts": int(
            df["ground_truth"].nunique()
        ),
        "repeated_text_groups": int(
            len(repeated_groups)
        ),
        "records_in_repeated_groups": int(
            repeated_groups.sum()
        ),
        "font_style_combinations": int(
            df["font"].nunique()
        ),
        "background_categories": int(
            df["background"].nunique()
        ),
        "font_sizes": int(
            df["font_size"].nunique()
        ),
        "character_length": {
            "minimum": int(
                df["text_length"].min()
            ),
            "maximum": int(
                df["text_length"].max()
            ),
            "mean": float(
                df["text_length"].mean()
            ),
            "median": float(
                df["text_length"].median()
            ),
            "standard_deviation": float(
                df["text_length"].std()
            ),
        },
        "word_count": {
            "minimum": int(
                df["word_count"].min()
            ),
            "maximum": int(
                df["word_count"].max()
            ),
            "mean": float(
                df["word_count"].mean()
            ),
            "median": float(
                df["word_count"].median()
            ),
            "total": int(
                df["word_count"].sum()
            ),
        },
    }

    return summary


def main() -> None:
    """Run exploratory dataset analysis."""

    print("=" * 60)
    print("PERSIAN VISION OCR")
    print("Exploratory Data Analysis")
    print("=" * 60)

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    STATISTICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    configure_plot_style()

    df = load_annotations()

    print(f"\nLoaded records: {len(df):,}")

    # Calculate text-related features.
    df["text_length"] = df["ground_truth"].str.len()

    df["word_count"] = (
        df["ground_truth"].str.split().str.len()
    )

    print("\nGenerating Scientific Figures")
    print("-" * 60)

    plot_category_distribution(
        df,
        "font",
        "Font and Style Distribution",
        "font_distribution.png",
    )

    plot_category_distribution(
        df,
        "background",
        "Background Type Distribution",
        "background_distribution.png",
    )

    plot_category_distribution(
        df,
        "font_size",
        "Font Size Distribution",
        "font_size_distribution.png",
        sort_by_index=True,
    )

    plot_category_distribution(
        df,
        "distortion",
        "Distortion Type Distribution",
        "distortion_distribution.png",
    )

    plot_category_distribution(
        df,
        "blur",
        "Blur Distribution",
        "blur_distribution.png",
    )

    plot_numeric_distribution(
        df["text_length"],
        "Ground-Truth Character Length Distribution",
        "Number of Characters",
        "text_length_distribution.png",
    )

    plot_numeric_distribution(
        df["word_count"],
        "Ground-Truth Word Count Distribution",
        "Number of Words",
        "word_count_distribution.png",
    )

    plot_font_background_heatmap(df)

    summary = calculate_statistics(df)

    summary_path = (
        STATISTICS_DIR / "dataset_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nDataset Summary")
    print("-" * 60)

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False,
        )
    )

    print("\nBackground Distribution")
    print("-" * 60)
    print(
        df["background"].value_counts().to_string()
    )

    print("\nDistortion Distribution")
    print("-" * 60)
    print(
        df["distortion"].value_counts().to_string()
    )

    print("\nBlur Distribution")
    print("-" * 60)
    print(
        df["blur"].value_counts().to_string()
    )

    print(f"\nFigures directory: {FIGURES_DIR}")
    print(f"Statistics directory: {STATISTICS_DIR}")

    print("\nEDA STATUS: COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
