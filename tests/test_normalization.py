"""Unit tests for configurable Persian text normalization."""

import json
from dataclasses import FrozenInstanceError

from src.normalization import NormalizationConfig

import pytest

from src.normalization import (
    NormalizationConfig,
    normalize_nfc,
    map_arabic_persian,
    normalize_digits,
    remove_arabic_diacritics,
    normalize_spaces,
    handle_zwnj,
    remove_tatweel,
    remove_directional_marks,
    normalize_text,
)


# Configuration validation


def test_default_configuration():
    config = NormalizationConfig()

    assert config.unicode_nfc is True
    assert config.map_arabic_persian is True
    assert config.digit_mode == "none"
    assert config.remove_diacritics is False
    assert config.normalize_whitespace is False
    assert config.zwnj_mode == "preserve"
    assert config.remove_tatweel is False
    assert config.remove_directional_marks is False


@pytest.mark.parametrize(
    "mode",
    ["none", "persian", "ascii"],
)
def test_valid_digit_modes(mode):
    config = NormalizationConfig(digit_mode=mode)

    assert config.digit_mode == mode


@pytest.mark.parametrize(
    "mode",
    ["preserve", "remove", "space"],
)
def test_valid_zwnj_modes(mode):
    config = NormalizationConfig(zwnj_mode=mode)

    assert config.zwnj_mode == mode


@pytest.mark.parametrize(
    "mode",
    ["invalid", "", "english", None],
)
def test_invalid_digit_modes(mode):
    with pytest.raises(ValueError):
        NormalizationConfig(digit_mode=mode)


@pytest.mark.parametrize(
    "mode",
    ["invalid", "", "delete", None],
)
def test_invalid_zwnj_modes(mode):
    with pytest.raises(ValueError):
        NormalizationConfig(zwnj_mode=mode)


@pytest.mark.parametrize(
    "field",
    [
        "unicode_nfc",
        "map_arabic_persian",
        "remove_diacritics",
        "normalize_whitespace",
        "remove_tatweel",
        "remove_directional_marks",
    ],
)
def test_invalid_boolean_fields(field):
    with pytest.raises(TypeError):
        NormalizationConfig(**{field: "true"})


def test_configuration_is_immutable():
    config = NormalizationConfig()

    with pytest.raises(FrozenInstanceError):
        config.digit_mode = "ascii"


def test_configuration_dictionary_roundtrip():
    config = NormalizationConfig(
        digit_mode="persian",
        remove_diacritics=True,
        normalize_whitespace=True,
        remove_directional_marks=True,
    )

    restored = NormalizationConfig.from_dict(
        config.to_dict()
    )

    assert restored == config


def test_configuration_json_roundtrip():
    config = NormalizationConfig(
        digit_mode="ascii",
        zwnj_mode="space",
        remove_tatweel=True,
    )

    serialized = json.dumps(config.to_dict())
    restored = NormalizationConfig.from_dict(
        json.loads(serialized)
    )

    assert restored == config


# Unicode NFC normalization


@pytest.mark.parametrize(
    "source, expected",
    [
        ("e\u0301", "\u00e9"),
        ("\u0627\u0653", "\u0622"),
        ("ASCII text", "ASCII text"),
        ("", ""),
    ],
)
def test_unicode_nfc(source, expected):
    assert normalize_nfc(source) == expected


# Arabic-Persian character mapping


@pytest.mark.parametrize(
    "source, expected",
    [
        ("\u0643", "\u06a9"),
        ("\u064a", "\u06cc"),
        ("\u0643\u064a", "\u06a9\u06cc"),
        ("\u06a9\u06cc", "\u06a9\u06cc"),
        ("\u0649", "\u0649"),
        ("ABC 123", "ABC 123"),
        ("", ""),
    ],
)
def test_arabic_persian_mapping(source, expected):
    assert map_arabic_persian(source) == expected


# Digit normalization


@pytest.mark.parametrize(
    "source, mode, expected",
    [
        ("0123456789", "persian", "۰۱۲۳۴۵۶۷۸۹"),
        ("٠١٢٣٤٥٦٧٨٩", "persian", "۰۱۲۳۴۵۶۷۸۹"),
        ("۰۱۲۳۴۵۶۷۸۹", "persian", "۰۱۲۳۴۵۶۷۸۹"),
        ("۰۱۲۳۴۵۶۷۸۹", "ascii", "0123456789"),
        ("٠١٢٣٤٥٦٧٨٩", "ascii", "0123456789"),
        ("0123456789", "ascii", "0123456789"),
        ("1۲٣", "persian", "۱۲۳"),
        ("1۲٣", "ascii", "123"),
        ("1۲٣", "none", "1۲٣"),
        ("A12-B", "persian", "A۱۲-B"),
        ("", "persian", ""),
    ],
)
def test_digit_normalization(source, mode, expected):
    assert normalize_digits(source, mode) == expected


def test_invalid_digit_operation():
    with pytest.raises(ValueError):
        normalize_digits("123", "invalid")


# Diacritic removal


@pytest.mark.parametrize(
    "mark",
    [chr(value) for value in range(0x064B, 0x0653)],
)
def test_remove_selected_diacritics(mark):
    assert remove_arabic_diacritics("م" + mark) == "م"


def test_preserve_non_arabic_combining_mark():
    assert remove_arabic_diacritics("e\u0301") == "e\u0301"


def test_preserve_arabic_hamza():
    text = "\u0627\u0654"

    assert remove_arabic_diacritics(text) == text


# Whitespace normalization


@pytest.mark.parametrize(
    "source, expected",
    [
        ("  one  two  ", "one two"),
        ("one\ntwo", "one two"),
        ("one\ttwo", "one two"),
        ("one\r\ntwo", "one two"),
        ("one\u00a0two", "one two"),
        (" \n\t ", ""),
        ("", ""),
        ("می\u200cروم", "می\u200cروم"),
    ],
)
def test_whitespace_normalization(source, expected):
    assert normalize_spaces(source) == expected


# Zero-width non-joiner handling


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("preserve", "می\u200cروم"),
        ("remove", "میروم"),
        ("space", "می روم"),
    ],
)
def test_zwnj_handling(mode, expected):
    assert handle_zwnj("می\u200cروم", mode) == expected


def test_invalid_zwnj_operation():
    with pytest.raises(ValueError):
        handle_zwnj("text", "invalid")


def test_preserve_zero_width_joiner():
    text = "A\u200dB"

    assert handle_zwnj(text, "remove") == text


# Tatweel handling


def test_remove_tatweel():
    assert remove_tatweel("س\u0640لام") == "سلام"


def test_tatweel_preserves_other_characters():
    text = "می\u200cروم"

    assert remove_tatweel(text) == text


# Directional mark handling


@pytest.mark.parametrize(
    "source, expected",
    [
        ("A\u200eB", "AB"),
        ("A\u200fB", "AB"),
        ("A\u200eB\u200fC", "ABC"),
        ("می\u200cروم", "می\u200cروم"),
        ("A\u200dB", "A\u200dB"),
        ("A\u202eB", "A\u202eB"),
        ("", ""),
    ],
)
def test_directional_mark_removal(source, expected):
    assert remove_directional_marks(source) == expected


# Complete normalization pipeline


def test_default_normalization():
    text = "\u0643تاب \u064aك"

    assert normalize_text(text) == "کتاب یک"


def test_empty_text():
    assert normalize_text("") == ""


def test_default_preserves_optional_characters():
    text = "می\u200cروم 123 \u200eم\u0651\u0640"

    assert normalize_text(text) == text


def test_all_operations_disabled():
    config = NormalizationConfig(
        unicode_nfc=False,
        map_arabic_persian=False,
    )

    text = " \u0643 \u064a 123\n\u200c\u200e"

    assert normalize_text(text, config) == text


def test_combined_normalization():
    config = NormalizationConfig(
        digit_mode="persian",
        remove_diacritics=True,
        normalize_whitespace=True,
        remove_tatweel=True,
        remove_directional_marks=True,
    )

    text = "  \u0643تاب\u200e  123\nم\u0651\u0640تن  "

    assert normalize_text(text, config) == "کتاب ۱۲۳ متن"


def test_zwnj_space_before_whitespace_normalization():
    config = NormalizationConfig(
        zwnj_mode="space",
        normalize_whitespace=True,
    )

    text = "  می\u200c روم  "

    assert normalize_text(text, config) == "می روم"


def test_original_text_preserved():
    text = "\u0643تاب 123\u200e"
    original = text

    config = NormalizationConfig(
        digit_mode="persian",
        remove_directional_marks=True,
    )

    result = normalize_text(text, config)

    assert text == original
    assert result != original


@pytest.mark.parametrize(
    "text",
    [
        "\u0643تاب \u064aك",
        "123 ٤٥٦",
        "می\u200cروم",
        "  one\n two  ",
        "A\u200eB\u200fC",
        "م\u0651\u0640تن",
        "",
    ],
)
@pytest.mark.parametrize(
    "config",
    [
        NormalizationConfig(),
        NormalizationConfig(
            digit_mode="persian",
            normalize_whitespace=True,
            remove_directional_marks=True,
        ),
        NormalizationConfig(
            digit_mode="ascii",
            remove_diacritics=True,
            remove_tatweel=True,
            zwnj_mode="remove",
        ),
        NormalizationConfig(
            zwnj_mode="space",
            normalize_whitespace=True,
        ),
    ],
)
def test_normalization_idempotence(text, config):
    first = normalize_text(text, config)
    second = normalize_text(first, config)

    assert first == second


# Invalid input handling


@pytest.mark.parametrize(
    "value",
    [None, 123, 1.5, [], {}, b"text"],
)
def test_invalid_text_types(value):
    with pytest.raises(TypeError):
        normalize_text(value)


@pytest.mark.parametrize(
    "operation",
    [
        normalize_nfc,
        map_arabic_persian,
        normalize_digits,
        remove_arabic_diacritics,
        normalize_spaces,
        handle_zwnj,
        remove_tatweel,
        remove_directional_marks,
    ],
)
def test_operations_reject_non_string_input(operation):
    with pytest.raises(TypeError):
        operation(None)


def test_invalid_configuration_type():
    with pytest.raises(TypeError):
        normalize_text("text", {})

# Experimental normalization presets


from src.normalization_presets import (
    NORMALIZATION_PRESETS,
    get_normalization_preset,
)


def test_preset_count():
    assert len(NORMALIZATION_PRESETS) == 14


def test_preset_names_are_unique():
    names = list(NORMALIZATION_PRESETS)

    assert len(names) == len(set(names))


@pytest.mark.parametrize(
    "name",
    list(NORMALIZATION_PRESETS),
)
def test_preset_configuration_type(name):
    config = get_normalization_preset(name)

    assert isinstance(config, NormalizationConfig)


def test_unknown_preset():
    with pytest.raises(ValueError):
        get_normalization_preset("N99_invalid")


def test_raw_preset_preserves_text():
    text = "  \u0643تاب 123\u200c\u200e\n"

    config = get_normalization_preset("N00_raw")

    assert normalize_text(text, config) == text


@pytest.mark.parametrize(
    "name",
    list(NORMALIZATION_PRESETS),
)
def test_preset_idempotence(name):
    config = get_normalization_preset(name)

    text = " \u0643تاب\u200e 123\nمی\u200cروم م\u0651\u0640 "

    first = normalize_text(text, config)

    assert normalize_text(first, config) == first


def test_standard_preset_preserves_zwnj():
    config = get_normalization_preset("N12_standard")

    assert normalize_text("می\u200cروم", config) == "می\u200cروم"


def test_extended_preset_preserves_zwnj():
    config = get_normalization_preset("N13_extended")

    assert normalize_text("می\u200cروم", config) == "می\u200cروم"