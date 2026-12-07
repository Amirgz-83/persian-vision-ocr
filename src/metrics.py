
"""
Persian Vision OCR
Character-level and word-level evaluation metrics.

Author: Amirhossein Goudarzi
"""

import jiwer


def prepare_evaluation_text(text: str) -> str:
    """Remove terminal line-ending characters only."""

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    return text.rstrip("\r\n")


def calculate_ocr_metrics(
    reference: str,
    prediction: str,
) -> dict:
    """Calculate character and word recognition errors."""

    reference = prepare_evaluation_text(reference)
    prediction = prepare_evaluation_text(prediction)

    if not reference.strip():
        raise ValueError(
            "Reference text must not be empty."
        )

    char_transform = jiwer.Compose([
        jiwer.ReduceToListOfListOfChars()
    ])

    char_result = jiwer.process_characters(
        reference,
        prediction,
        reference_transform=char_transform,
        hypothesis_transform=char_transform,
    )

    # Define words using whitespace tokenization.
    reference_words = " ".join(reference.split())
    prediction_words = " ".join(prediction.split())

    word_result = jiwer.process_words(
        reference_words,
        prediction_words,
    )

    char_errors = (
        char_result.substitutions
        + char_result.deletions
        + char_result.insertions
    )

    word_errors = (
        word_result.substitutions
        + word_result.deletions
        + word_result.insertions
    )

    return {
        "cer": float(char_result.cer),
        "wer": float(word_result.wer),

        "cer_percent": float(
            char_result.cer * 100
        ),

        "wer_percent": float(
            word_result.wer * 100
        ),

        "reference_characters": len(reference),

        "prediction_characters": len(prediction),

        "reference_words": len(reference.split()),

        "prediction_words": len(prediction.split()),

        "character_errors": char_errors,

        "character_substitutions": (
            char_result.substitutions
        ),

        "character_deletions": (
            char_result.deletions
        ),

        "character_insertions": (
            char_result.insertions
        ),

        "word_errors": word_errors,

        "word_substitutions": (
            word_result.substitutions
        ),

        "word_deletions": (
            word_result.deletions
        ),

        "word_insertions": (
            word_result.insertions
        ),

        "empty_prediction": not bool(
            prediction.strip()
        ),
    }

