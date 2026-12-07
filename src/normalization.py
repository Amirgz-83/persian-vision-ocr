"""Configurable Unicode normalization for Persian OCR text."""

import unicodedata
from dataclasses import asdict, dataclass


ARABIC_PERSIAN_MAP = str.maketrans(
    {
        "\u0643": "\u06A9",
        "\u064A": "\u06CC",
    }
)

ASCII_DIGITS = "0123456789"
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"

DIGIT_MAPS = {
    "persian": str.maketrans(
        ASCII_DIGITS + ARABIC_DIGITS,
        PERSIAN_DIGITS + PERSIAN_DIGITS,
    ),
    "ascii": str.maketrans(
        PERSIAN_DIGITS + ARABIC_DIGITS,
        ASCII_DIGITS + ASCII_DIGITS,
    ),
}

ARABIC_DIACRITICS = frozenset(
    chr(codepoint)
    for codepoint in range(0x064B, 0x0653)
)

DIRECTIONAL_MARKS = frozenset(
    {
        "\u200E",
        "\u200F",
    }
)


@dataclass(frozen=True)
class NormalizationConfig:
    """Define independently configurable normalization operations."""

    unicode_nfc: bool = True
    map_arabic_persian: bool = True
    digit_mode: str = "none"
    remove_diacritics: bool = False
    normalize_whitespace: bool = False
    zwnj_mode: str = "preserve"
    remove_tatweel: bool = False
    remove_directional_marks: bool = False

    def __post_init__(self):
        """Validate normalization configuration values."""

        if self.digit_mode not in {
            "none", "persian", "ascii"
        }:
            raise ValueError(
                f"Invalid digit mode: {self.digit_mode}"
            )

        if self.zwnj_mode not in {
            "preserve", "remove", "space"
        }:
            raise ValueError(
                f"Invalid ZWNJ mode: {self.zwnj_mode}"
            )

        boolean_fields = (
            "unicode_nfc",
            "map_arabic_persian",
            "remove_diacritics",
            "normalize_whitespace",
            "remove_tatweel",
            "remove_directional_marks",
        )

        for field in boolean_fields:
            if not isinstance(getattr(self, field), bool):
                raise TypeError(
                    f"{field} must be a boolean."
                )

    def to_dict(self):
        """Return a serializable configuration dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        """Reconstruct a configuration from a dictionary."""
        return cls(**data)


def validate_text(text):
    """Ensure the supplied value is a Unicode string."""

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")


def normalize_nfc(text):
    """Apply canonical Unicode NFC normalization."""

    validate_text(text)

    return unicodedata.normalize("NFC", text)


def map_arabic_persian(text):
    """Map selected Arabic letter variants to Persian letters."""

    validate_text(text)

    return text.translate(ARABIC_PERSIAN_MAP)


def normalize_digits(text, mode="persian"):
    """Normalize digit representation without changing numeric values."""

    validate_text(text)

    if mode == "none":
        return text

    if mode not in DIGIT_MAPS:
        raise ValueError(f"Invalid digit mode: {mode}")

    return text.translate(DIGIT_MAPS[mode])


def remove_arabic_diacritics(text):
    """Remove a conservative set of Arabic vowel marks."""

    validate_text(text)

    return "".join(
        char
        for char in text
        if char not in ARABIC_DIACRITICS
    )


def normalize_spaces(text):
    """Collapse whitespace and remove surrounding whitespace."""

    validate_text(text)

    return " ".join(text.split())


def handle_zwnj(text, mode="preserve"):
    """Apply an explicit zero-width non-joiner policy."""

    validate_text(text)

    if mode == "preserve":
        return text

    if mode == "remove":
        return text.replace("\u200C", "")

    if mode == "space":
        return text.replace("\u200C", " ")

    raise ValueError(f"Invalid ZWNJ mode: {mode}")


def remove_tatweel(text):
    """Remove Arabic elongation characters."""

    validate_text(text)

    return text.replace("\u0640", "")


def remove_directional_marks(text):
    """Remove explicitly selected LRM and RLM characters."""

    validate_text(text)

    return "".join(
        char
        for char in text
        if char not in DIRECTIONAL_MARKS
    )


def normalize_text(text, config=None):
    """Apply the configured Persian text normalization pipeline."""

    validate_text(text)

    if config is None:
        config = NormalizationConfig()

    if not isinstance(config, NormalizationConfig):
        raise TypeError(
            "config must be a NormalizationConfig instance."
        )

    result = text

    if config.unicode_nfc:
        result = normalize_nfc(result)

    if config.map_arabic_persian:
        result = map_arabic_persian(result)

    result = normalize_digits(
        result,
        mode=config.digit_mode,
    )

    if config.remove_diacritics:
        result = remove_arabic_diacritics(result)

    if config.remove_tatweel:
        result = remove_tatweel(result)

    if config.remove_directional_marks:
        result = remove_directional_marks(result)

    result = handle_zwnj(
        result,
        mode=config.zwnj_mode,
    )

    if config.normalize_whitespace:
        result = normalize_spaces(result)

    if config.unicode_nfc:
        result = normalize_nfc(result)

    return result