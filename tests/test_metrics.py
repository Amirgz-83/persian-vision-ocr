
"""
Persian Vision OCR
Tests for OCR evaluation metrics.

Author: Amirhossein Goudarzi
"""

import pytest

from src.metrics import (
    prepare_evaluation_text,
    calculate_ocr_metrics,
)


def test_perfect_recognition():

    result = calculate_ocr_metrics(
        "سلام دنیا",
        "سلام دنیا",
    )

    assert result["cer"] == 0
    assert result["wer"] == 0


def test_single_character_substitution():

    result = calculate_ocr_metrics(
        "سلام",
        "سالم",
    )

    assert result["character_errors"] == 2

    assert result["cer"] == pytest.approx(
        0.5
    )


def test_character_deletion():

    result = calculate_ocr_metrics(
        "سلام",
        "سلا",
    )

    assert result["character_deletions"] == 1

    assert result["cer"] == pytest.approx(
        0.25
    )


def test_character_insertion():

    result = calculate_ocr_metrics(
        "سلام",
        "سلامم",
    )

    assert result["character_insertions"] == 1

    assert result["cer"] == pytest.approx(
        0.25
    )


def test_word_error_rate():

    result = calculate_ocr_metrics(
        "سلام دنیا",
        "سلام ایران",
    )

    assert result["wer"] == pytest.approx(
        0.5
    )


def test_empty_prediction():

    result = calculate_ocr_metrics(
        "سلام دنیا",
        "",
    )

    assert result["cer"] == 1.0
    assert result["wer"] == 1.0
    assert result["empty_prediction"] is True


def test_empty_reference_rejected():

    with pytest.raises(ValueError):

        calculate_ocr_metrics(
            "",
            "سلام",
        )


def test_terminal_newline_removed():

    assert prepare_evaluation_text(
        "سلام\r\n"
    ) == "سلام"


def test_internal_spaces_preserved():

    result = calculate_ocr_metrics(
        "سلام دنیا",
        "سلامدنیا",
    )

    assert result["character_errors"] == 1


def test_unicode_variations_preserved():

    result = calculate_ocr_metrics(
        "كتاب",
        "کتاب",
    )

    assert result["character_errors"] == 1

    assert result["cer"] == pytest.approx(
        0.25
    )


def test_zwnj_preserved():

    result = calculate_ocr_metrics(
        "می\u200cرود",
        "میرود",
    )

    assert result["character_errors"] == 1


def test_error_rate_can_exceed_one():

    result = calculate_ocr_metrics(
        "ا",
        "ابجد",
    )

    assert result["cer"] > 1.0
