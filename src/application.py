"""Application service for Persian Vision OCR (no UI dependency)."""
from dataclasses import asdict, dataclass, field
from io import BytesIO
from time import perf_counter
from typing import Protocol

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.metrics import calculate_ocr_metrics
from src.normalization import normalize_text
from src.normalization_presets import get_normalization_preset
from src.ocr import OCRConfig, OCRResult, TesseractOCR
from src.pipeline import preprocess_image
from src.preprocessing import validate_image
from src.presets import get_preset
from src.resizing import upscale_image

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_INPUT_PIXELS = 4_000_000
MAX_PROCESSED_PIXELS = 16_000_000
MAX_REFERENCE_CHARACTERS = 20_000
UPSCALE_PRESETS = {"U01_cubic_2x": 2, "U02_cubic_3x": 3}
SUPPORTED_FORMATS = {"PNG", "JPEG", "TIFF", "BMP"}


class RecognitionEngine(Protocol):
    def recognize(self, image: np.ndarray, config: OCRConfig) -> OCRResult: ...


@dataclass(frozen=True)
class ApplicationConfig:
    preprocessing: str = "U01_cubic_2x"
    normalization: str = "N11_conservative_digits"
    ocr: OCRConfig = field(default_factory=OCRConfig)

    def validate(self) -> None:
        if self.preprocessing not in UPSCALE_PRESETS:
            get_preset(self.preprocessing)
        get_normalization_preset(self.normalization)
        if not isinstance(self.ocr, OCRConfig):
            raise TypeError("OCR settings must be OCRConfig.")
        self.ocr.validate()
        if self.ocr.language != "fas":
            raise ValueError("The application supports Persian (fas) only.")


RESEARCH_CONFIG = ApplicationConfig()


def _check_pixels(width: int, height: int, limit: int) -> None:
    if width <= 0 or height <= 0 or width * height > limit:
        raise ValueError(f"Image exceeds the allowed pixel limit ({limit:,}).")


def decode_image(data: bytes) -> np.ndarray:
    """Decode one image into uint8 grayscale or BGR; composite alpha on white."""
    if not isinstance(data, bytes):
        raise TypeError("Image upload must contain bytes.")
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Image must be nonempty and at most 20 MiB.")
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in SUPPORTED_FORMATS:
                raise ValueError("Unsupported image format.")
            _check_pixels(*source.size, MAX_INPUT_PIXELS)
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("Only single-frame images are supported.")
            if source.mode not in {"1", "L", "LA", "P", "RGB", "RGBA", "CMYK"}:
                raise ValueError("Unsupported image color mode or bit depth.")
            image = ImageOps.exif_transpose(source)
            if image.mode in {"1", "L"} and "transparency" not in image.info:
                result = np.array(image.convert("L"), dtype=np.uint8)
            else:
                rgba = image.convert("RGBA")
                white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = Image.alpha_composite(white, rgba).convert("RGB")
                result = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid, damaged, or oversized image.") from exc
    validate_image(result)
    return result


@dataclass(frozen=True)
class ApplicationResult:
    processed_image: np.ndarray
    raw_text: str
    normalized_text: str
    config: ApplicationConfig
    original_shape: tuple[int, ...]
    preprocessing_ms: float
    ocr_ms: float
    normalization_ms: float
    total_ms: float
    raw_metrics: dict | None
    normalized_metrics: dict | None

    @property
    def is_empty(self) -> bool:
        return not bool(self.raw_text.strip())

    def to_dict(self) -> dict:
        """Return JSON-ready metadata, excluding image pixels and reference text."""
        return {
            "config": asdict(self.config),
            "original_shape": list(self.original_shape),
            "processed_shape": list(self.processed_image.shape),
            "raw_text": self.raw_text,
            "normalized_text": self.normalized_text,
            "empty_prediction": self.is_empty,
            "timing_ms": {
                "preprocessing": self.preprocessing_ms,
                "ocr": self.ocr_ms,
                "normalization": self.normalization_ms,
                "total": self.total_ms,
            },
            "evaluation_policy": "prediction_only",
            "raw_metrics": self.raw_metrics,
            "normalized_metrics": self.normalized_metrics,
        }


class OCRApplication:
    """Coordinate preprocessing, OCR, normalization, and optional evaluation."""

    def __init__(self, engine: RecognitionEngine | None = None):
        self.engine = engine

    def run(self, image: np.ndarray, config: ApplicationConfig = RESEARCH_CONFIG,
            reference: str | None = None) -> ApplicationResult:
        started = perf_counter()
        validate_image(image)
        if not isinstance(config, ApplicationConfig):
            raise TypeError("Expected ApplicationConfig.")
        config.validate()
        height, width = image.shape[:2]
        _check_pixels(width, height, MAX_INPUT_PIXELS)
        scale = UPSCALE_PRESETS.get(config.preprocessing, 1)
        _check_pixels(width * scale, height * scale, MAX_PROCESSED_PIXELS)
        if reference is not None:
            if not isinstance(reference, str):
                raise TypeError("Reference must be a string or None.")
            if not reference.strip() or len(reference) > MAX_REFERENCE_CHARACTERS:
                raise ValueError("Reference must be nonblank and at most 20,000 characters.")

        start = perf_counter()
        if config.preprocessing in UPSCALE_PRESETS:
            processed = upscale_image(image, scale)
        else:
            processed = preprocess_image(image, get_preset(config.preprocessing))
        preprocessing_ms = (perf_counter() - start) * 1000

        if self.engine is None:
            self.engine = TesseractOCR()
        start = perf_counter()
        recognition = self.engine.recognize(processed, config.ocr)
        ocr_ms = (perf_counter() - start) * 1000

        start = perf_counter()
        normalized = normalize_text(recognition.text, get_normalization_preset(config.normalization))
        normalization_ms = (perf_counter() - start) * 1000
        raw_metrics = normalized_metrics = None
        if reference is not None:
            raw_metrics = calculate_ocr_metrics(reference, recognition.text)
            normalized_metrics = calculate_ocr_metrics(reference, normalized)

        return ApplicationResult(
            processed_image=processed, raw_text=recognition.text,
            normalized_text=normalized, config=config, original_shape=image.shape,
            preprocessing_ms=preprocessing_ms, ocr_ms=ocr_ms,
            normalization_ms=normalization_ms, total_ms=(perf_counter() - started) * 1000,
            raw_metrics=raw_metrics, normalized_metrics=normalized_metrics,
        )
