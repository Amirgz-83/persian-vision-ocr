"""Application service tests without an installed OCR engine."""
import json
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from src.application import ApplicationConfig, OCRApplication, RESEARCH_CONFIG, decode_image
from src.ocr import OCRConfig, OCRResult
from src.presets import PIPELINE_PRESETS
from src.normalization_presets import NORMALIZATION_PRESETS


class FakeEngine:
    def __init__(self, text="كتاب 123\n"):
        self.text = text
        self.calls = []

    def recognize(self, image, config):
        self.calls.append((image.copy(), config))
        return OCRResult(self.text, 1.0, config.language, config.oem, config.psm)


@pytest.fixture
def image():
    return np.full((50, 100, 3), 255, dtype=np.uint8)


def encode(image, fmt="PNG"):
    buffer = BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "TIFF", "BMP"])
def test_decode_formats(fmt):
    result = decode_image(encode(Image.new("RGB", (20, 10), (200, 30, 10)), fmt))
    assert result.shape == (10, 20, 3)
    assert result.dtype == np.uint8
    assert result[0, 0, 2] > result[0, 0, 0]


def test_decode_grayscale():
    assert decode_image(encode(Image.new("L", (20, 10)))).shape == (10, 20)


def test_decode_transparency():
    result = decode_image(encode(Image.new("RGBA", (10, 10), (0, 0, 0, 0))))
    assert np.all(result == 255)


@pytest.mark.parametrize("data", [b"", b"not an image", b"x" * (20 * 1024 * 1024 + 1)])
def test_bad_upload(data):
    with pytest.raises(ValueError):
        decode_image(data)


def test_reject_unsupported_format():
    with pytest.raises(ValueError):
        decode_image(encode(Image.new("RGB", (10, 10)), "GIF"))


def test_reject_large_image():
    with pytest.raises(ValueError):
        decode_image(encode(Image.new("L", (2001, 2000))))


def test_research_mode(image):
    engine = FakeEngine()
    original = image.copy()
    result = OCRApplication(engine).run(image, reference="کتاب ۱۲۳")
    assert result.config == RESEARCH_CONFIG
    assert result.processed_image.shape == (100, 200, 3)
    assert result.raw_text == "كتاب 123\n"
    assert result.normalized_text == "کتاب ۱۲۳\n"
    assert result.raw_metrics["cer"] > 0
    assert result.normalized_metrics["cer"] == 0
    assert result.normalized_metrics["wer"] == 0
    assert len(engine.calls) == 1
    assert engine.calls[0][1] == OCRConfig()
    assert np.array_equal(image, original)
    assert result.total_ms >= 0
    json.dumps(result.to_dict(), ensure_ascii=False, allow_nan=False)


@pytest.mark.parametrize("preset", list(PIPELINE_PRESETS) + ["U01_cubic_2x", "U02_cubic_3x"])
def test_preprocessing_presets(image, preset):
    result = OCRApplication(FakeEngine()).run(image, ApplicationConfig(preprocessing=preset))
    scale = {"U01_cubic_2x": 2, "U02_cubic_3x": 3}.get(preset, 1)
    assert result.processed_image.shape[:2] == (50 * scale, 100 * scale)
    assert result.raw_metrics is None
    assert result.normalized_metrics is None


@pytest.mark.parametrize("preset", list(NORMALIZATION_PRESETS))
def test_normalization_presets(image, preset):
    result = OCRApplication(FakeEngine()).run(image, ApplicationConfig(normalization=preset))
    assert result.raw_text == "كتاب 123\n"
    assert isinstance(result.normalized_text, str)


def test_empty_prediction(image):
    result = OCRApplication(FakeEngine("\n")).run(image, reference="سلام")
    assert result.is_empty
    assert result.normalized_metrics["cer"] == 1.0


@pytest.mark.parametrize("config", [ApplicationConfig(preprocessing="unknown"), ApplicationConfig(normalization="unknown"), ApplicationConfig(ocr=OCRConfig(psm=99)), ApplicationConfig(ocr=OCRConfig(language="eng"))])
def test_invalid_config(image, config):
    engine = FakeEngine()
    with pytest.raises(ValueError):
        OCRApplication(engine).run(image, config)
    assert not engine.calls


@pytest.mark.parametrize("reference", ["", "  ", "x" * 20001])
def test_invalid_reference(image, reference):
    with pytest.raises(ValueError):
        OCRApplication(FakeEngine()).run(image, reference=reference)


def test_processed_pixel_limit():
    with pytest.raises(ValueError):
        OCRApplication(FakeEngine()).run(np.zeros((1500, 1500), dtype=np.uint8), ApplicationConfig(preprocessing="U02_cubic_3x"))


def test_engine_failure_propagates(image):
    class BrokenEngine:
        def recognize(self, image, config):
            raise RuntimeError("OCR failed")
    with pytest.raises(RuntimeError, match="OCR failed"):
        OCRApplication(BrokenEngine()).run(image)
