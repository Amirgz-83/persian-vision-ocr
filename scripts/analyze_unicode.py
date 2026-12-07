"""Analyze Unicode characteristics of saved Persian OCR predictions."""

import hashlib
import json
import unicodedata
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd

from src.config import RESULTS_ROOT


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

EXPECTED_PSMS = {6, 7, 13}
EXPECTED_IMAGES = 100
EXPECTED_ROWS = 300


SPECIAL_CHARACTERS = {
    "\u0643": "Arabic Kaf",
    "\u06A9": "Persian Kaf",
    "\u064A": "Arabic Yeh",
    "\u06CC": "Persian Yeh",
    "\u0649": "Alef Maksura",
    "\u200C": "Zero Width Non-Joiner",
    "\u200D": "Zero Width Joiner",
    "\u200E": "Left-to-Right Mark",
    "\u200F": "Right-to-Left Mark",
    "\uFEFF": "Zero Width No-Break Space",
    "\u00A0": "Non-Breaking Space",
    "\u0640": "Arabic Tatweel",
    "\u0020": "Space",
    "\u0009": "Tab",
    "\u000A": "Line Feed",
    "\u000D": "Carriage Return",
}


def calculate_sha256(path):
    """Return the SHA-256 checksum of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_text(text):
    """Remove trailing line endings without normalizing text."""
    return text.rstrip("\r\n")


def load_baseline():
    """Load saved OCR observations without replacing empty strings."""
    if not BASELINE_PATH.is_file():
        raise FileNotFoundError(BASELINE_PATH)

    return pd.read_csv(
        BASELINE_PATH,
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype={
            "reference": str,
            "prediction": str,
        },
    )


def validate_baseline(df):
    """Validate the structure of the saved pilot experiment."""
    required_columns = {
        "image_id",
        "psm",
        "reference",
        "prediction",
        "oem",
        "language",
        "preprocessing",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if len(df) != EXPECTED_ROWS:
        raise ValueError("Unexpected observation count.")

    if df["image_id"].nunique() != EXPECTED_IMAGES:
        raise ValueError("Unexpected unique image count.")

    if set(df["psm"]) != EXPECTED_PSMS:
        raise ValueError("Unexpected PSM configurations.")

    if df.duplicated(["image_id", "psm"]).any():
        raise ValueError("Duplicate image-PSM observations.")

    if set(df["oem"]) != {1}:
        raise ValueError("Unexpected OCR engine mode.")

    if set(df["language"]) != {"fas"}:
        raise ValueError("Unexpected OCR language.")

    if set(df["preprocessing"]) != {"P00_raw"}:
        raise ValueError("Unexpected preprocessing configuration.")

    for psm in EXPECTED_PSMS:
        subset = df[df["psm"] == psm]

        if len(subset) != EXPECTED_IMAGES:
            raise ValueError(f"Invalid sample count for PSM {psm}.")

    reference_counts = (
        df.groupby("image_id")["reference"].nunique()
    )

    if not reference_counts.eq(1).all():
        raise ValueError("Inconsistent reference texts.")

    if df["reference"].str.strip().eq("").any():
        raise ValueError("Empty reference text detected.")

    print("Baseline integrity validation: PASSED")


def build_text_groups(df):
    """Build non-duplicated reference and separate prediction groups."""
    references = (
        df.drop_duplicates("image_id")
        .sort_values("image_id")["reference"]
        .tolist()
    )

    groups = {
        "reference": references,
    }

    for psm in sorted(EXPECTED_PSMS):
        groups[f"psm_{psm}"] = (
            df[df["psm"] == psm]
            .sort_values("image_id")["prediction"]
            .tolist()
        )

    return groups


def classify_character(char):
    """Classify a character for descriptive Unicode analysis."""
    codepoint = ord(char)

    if char == "\u200C":
        return "ZWNJ"

    if char == "\u200D":
        return "ZWJ"

    if char == "\u0640":
        return "Tatweel"

    if char.isspace():
        return "Whitespace"

    if 0x06F0 <= codepoint <= 0x06F9:
        return "Persian digits"

    if 0x0660 <= codepoint <= 0x0669:
        return "Arabic-Indic digits"

    if 0x0030 <= codepoint <= 0x0039:
        return "ASCII digits"

    category = unicodedata.category(char)

    if category.startswith("M"):
        return "Combining marks"

    if category.startswith("P"):
        return "Punctuation"

    if category.startswith("C"):
        return "Control and format"

    if category.startswith("L"):
        return "Letters"

    if category.startswith("N"):
        return "Other numbers"

    return "Other"


def display_character(char):
    """Return a readable representation of invisible characters."""
    if char in SPECIAL_CHARACTERS:
        return SPECIAL_CHARACTERS[char]

    category = unicodedata.category(char)

    if char.isspace() or category.startswith(("C", "M")):
        return f"U+{ord(char):04X}"

    return char


def analyze_group(group_name, texts):
    """Calculate Unicode frequencies and group-level statistics."""
    prepared = [prepare_text(text) for text in texts]

    frequencies = Counter(
        char
        for text in prepared
        for char in text
    )

    categories = Counter()

    for char, count in frequencies.items():
        categories[classify_character(char)] += count

    total_characters = sum(frequencies.values())

    frequency_rows = []

    for char, count in frequencies.most_common():
        frequency_rows.append(
            {
                "group": group_name,
                "character": display_character(char),
                "codepoint": f"U+{ord(char):04X}",
                "unicode_name": unicodedata.name(
                    char, "UNKNOWN"
                ),
                "unicode_category": unicodedata.category(char),
                "analysis_category": classify_character(char),
                "count": count,
                "percentage": (
                    count / total_characters * 100
                    if total_characters
                    else 0.0
                ),
            }
        )

    category_rows = []

    for category, count in sorted(categories.items()):
        category_rows.append(
            {
                "group": group_name,
                "category": category,
                "count": count,
                "percentage": (
                    count / total_characters * 100
                    if total_characters
                    else 0.0
                ),
            }
        )

    special_rows = []

    for char, label in SPECIAL_CHARACTERS.items():
        special_rows.append(
            {
                "group": group_name,
                "character_name": label,
                "codepoint": f"U+{ord(char):04X}",
                "evaluation_text_count": frequencies.get(
                    char, 0
                ),
                "original_text_count": sum(
                    text.count(char) for text in texts
                ),
            }
        )

    summary = {
        "group": group_name,
        "documents": len(texts),
        "original_characters": sum(map(len, texts)),
        "evaluation_characters": total_characters,
        "unique_characters": len(frequencies),
        "empty_texts": sum(
            not text.strip() for text in prepared
        ),
        "nfc_changed_documents": sum(
            unicodedata.normalize("NFC", text) != text
            for text in prepared
        ),
        "arabic_kaf": frequencies.get("\u0643", 0),
        "persian_kaf": frequencies.get("\u06A9", 0),
        "arabic_yeh": frequencies.get("\u064A", 0),
        "persian_yeh": frequencies.get("\u06CC", 0),
        "zwnj": frequencies.get("\u200C", 0),
        "persian_digits": categories.get("Persian digits", 0),
        "arabic_digits": categories.get(
            "Arabic-Indic digits", 0
        ),
        "ascii_digits": categories.get("ASCII digits", 0),
        "combining_marks": categories.get("Combining marks", 0),
        "whitespace": categories.get("Whitespace", 0),
    }

    if sum(categories.values()) != total_characters:
        raise RuntimeError("Character count mismatch.")

    return (
        frequency_rows,
        category_rows,
        special_rows,
        summary,
    )


def generate_figures(summary_df):
    """Generate descriptive Unicode analysis figures."""
    groups = summary_df["group"].tolist()

    # Compare total character counts.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        groups,
        summary_df["evaluation_characters"],
    )

    ax.set_title("Evaluation Character Counts")
    ax.set_ylabel("Number of Characters")
    ax.set_xlabel("Text Group")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "unicode_character_counts.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Compare Arabic and Persian character variants.
    columns = [
        "arabic_kaf",
        "persian_kaf",
        "arabic_yeh",
        "persian_yeh",
    ]

    ax = summary_df.set_index("group")[columns].plot(
        kind="bar",
        figsize=(11, 6),
        rot=0,
    )

    ax.set_title("Arabic and Persian Character Variants")
    ax.set_ylabel("Character Frequency")
    ax.set_xlabel("Text Group")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Character Variant")

    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "arabic_persian_variants.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Compare numeral representations.
    digit_columns = [
        "persian_digits",
        "arabic_digits",
        "ascii_digits",
    ]

    ax = summary_df.set_index("group")[digit_columns].plot(
        kind="bar",
        figsize=(10, 5),
        rot=0,
    )

    ax.set_title("Unicode Digit Representations")
    ax.set_ylabel("Digit Frequency")
    ax.set_xlabel("Text Group")
    ax.grid(axis="y", alpha=0.25)

    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "unicode_digit_variants.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Compare documents affected by NFC normalization.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        groups,
        summary_df["nfc_changed_documents"],
    )

    ax.set_title("Documents Affected by NFC Normalization")
    ax.set_ylabel("Number of Documents")
    ax.set_xlabel("Text Group")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "nfc_affected_documents.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    """Run Unicode analysis using saved baseline observations."""
    print("=" * 70)
    print("PERSIAN OCR UNICODE CHARACTER ANALYSIS")
    print("=" * 70)

    source_hash_before = calculate_sha256(BASELINE_PATH)

    df = load_baseline()
    validate_baseline(df)

    print(f"Source observations: {len(df)}")
    print(f"Unique images: {df['image_id'].nunique()}")
    print(f"Unicode database: {unicodedata.unidata_version}")

    groups = build_text_groups(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    all_frequencies = []
    all_categories = []
    all_special = []
    all_summaries = []

    for group_name, texts in groups.items():
        (
            frequencies,
            categories,
            special,
            summary,
        ) = analyze_group(group_name, texts)

        all_frequencies.extend(frequencies)
        all_categories.extend(categories)
        all_special.extend(special)
        all_summaries.append(summary)

    frequency_df = pd.DataFrame(all_frequencies)
    category_df = pd.DataFrame(all_categories)
    special_df = pd.DataFrame(all_special)
    summary_df = pd.DataFrame(all_summaries)

    frequency_df.to_csv(
        OUTPUT_DIR / "unicode_character_frequencies.csv",
        index=False,
        encoding="utf-8-sig",
    )

    category_df.to_csv(
        OUTPUT_DIR / "unicode_category_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    special_df.to_csv(
        OUTPUT_DIR / "unicode_special_characters.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary_df.to_csv(
        OUTPUT_DIR / "unicode_group_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    generate_figures(summary_df)

    source_hash_after = calculate_sha256(BASELINE_PATH)

    if source_hash_before != source_hash_after:
        raise RuntimeError("Source baseline file was modified.")

    report = {
        "source_file": BASELINE_PATH.name,
        "source_sha256": source_hash_before,
        "source_preserved": True,
        "source_observations": len(df),
        "unique_images": int(df["image_id"].nunique()),
        "unicode_database_version": unicodedata.unidata_version,
        "reference_documents": len(groups["reference"]),
        "prediction_documents": 300,
        "reference_deduplication": "One reference per image ID",
        "evaluation_text_policy": "Strip trailing CR and LF",
        "normalization_applied_to_source": False,
        "groups": all_summaries,
    }

    with (
        OUTPUT_DIR / "unicode_analysis_report.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\nUNICODE GROUP SUMMARY")
    print("-" * 70)
    print(summary_df.to_string(index=False))

    print("\nARABIC-PERSIAN CHARACTER VARIANTS")
    print("-" * 70)

    print(
        summary_df[
            [
                "group",
                "arabic_kaf",
                "persian_kaf",
                "arabic_yeh",
                "persian_yeh",
                "zwnj",
                "combining_marks",
            ]
        ].to_string(index=False)
    )

    print("\nSOURCE FILE SHA-256")
    print(source_hash_before)

    print("\nSource preservation: PASSED")
    print("Unicode frequency integrity: PASSED")
    print(f"Statistics directory: {OUTPUT_DIR}")
    print(f"Figures directory: {FIGURE_DIR}")
    print("\nUNICODE ANALYSIS COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()