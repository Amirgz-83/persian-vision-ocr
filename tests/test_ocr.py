
"""
Persian Vision OCR
Unit tests for OCR configuration and recognition.

Author: Amirhossein Goudarzi
"""
import os
import numpy as np
import pytest
import pytesseract
from src.ocr import (
    OCRConfig,
    OCRResult,
    TesseractOCR,
)


def test_default_ocr_config():

    config = OCRConfig()

    assert config.language == "fas"
    assert config.oem == 1
    assert config.psm == 7
    assert config.timeout == 30.0


@pytest.mark.parametrize(
    "psm",
    [6, 7, 13],
)
def test_supported_psm_modes(psm):

    config = OCRConfig(psm=psm)

    assert config.to_command() == (
        f"--oem 1 --psm {psm}"
    )


@pytest.mark.parametrize(
    "psm",
    [-1, 14, 100],
)
def test_invalid_psm_rejected(psm):

    with pytest.raises(ValueError):
        OCRConfig(psm=psm).validate()


def test_invalid_oem_rejected():

    with pytest.raises(ValueError):
        OCRConfig(oem=5).validate()


def test_invalid_timeout_rejected():

    with pytest.raises(ValueError):
        OCRConfig(timeout=0).validate()


def test_empty_language_rejected():

    with pytest.raises(ValueError):
        OCRConfig(language="").validate()


def test_empty_ocr_result():

    result = OCRResult(
        text="\n",
        processing_ms=10.0,
        language="fas",
        oem=1,
        psm=7,
    )

    assert result.is_empty is True


def test_nonempty_ocr_result():

    result = OCRResult(
        text="سلام\n",
        processing_ms=10.0,
        language="fas",
        oem=1,
        psm=7,
    )

    assert result.is_empty is False


def test_missing_executable(tmp_path):

    with pytest.raises(FileNotFoundError):

        TesseractOCR(
            executable=tmp_path / "missing.exe",
        )


def test_mock_recognition(
    tmp_path,
    monkeypatch,
):

    executable = tmp_path / "tesseract.exe"
    executable.touch()

    tessdata = tmp_path / "tessdata"
    tessdata.mkdir()

    monkeypatch.setattr(
        "pytesseract.pytesseract.tesseract_cmd",
        "tesseract",
    )

    def fake_recognition(
        image,
        lang,
        config,
        timeout,
    ):

        assert lang == "fas"
        assert "--psm 7" in config
        assert "--oem 1" in config
        assert "--tessdata-dir" not in config
        assert os.environ["TESSDATA_PREFIX"] == str(tessdata)

        assert timeout == 30.0
        assert image.shape == (50, 700)

        return "سلام دنیا\n"

    monkeypatch.setattr(
        "pytesseract.image_to_string",
        fake_recognition,
    )

    engine = TesseractOCR(
        executable=executable,
        tessdata_path=tessdata,
    )

    image = np.full(
        (50, 700),
        255,
        dtype=np.uint8,
    )

    result = engine.recognize(image)

    assert result.text == "سلام دنیا\n"
    assert result.is_empty is False
    assert result.processing_ms >= 0
    assert result.psm == 7



def test_mock_color_recognition(tmp_path, monkeypatch):
    """Verify recognition of three-channel BGR images."""

    executable = tmp_path / "tesseract.exe"
    executable.touch()

    tessdata = tmp_path / "tessdata"
    tessdata.mkdir()

    monkeypatch.setattr(
        "pytesseract.pytesseract.tesseract_cmd",
        "tesseract",
    )

    def fake_recognition(image, lang, config, timeout):

        assert image.shape == (50, 700, 3)
        assert image.dtype == np.uint8

        # Verify BGR-to-RGB conversion.
        assert image[0, 0].tolist() == [30, 20, 10]

        assert lang == "fas"
        assert "--oem 1" in config
        assert "--psm 7" in config
        assert "--tessdata-dir" not in config
        assert os.environ["TESSDATA_PREFIX"] == str(tessdata)

        return "سلام دنیا\n"

    monkeypatch.setattr(
        "pytesseract.image_to_string",
        fake_recognition,
    )

    engine = TesseractOCR(
        executable=executable,
        tessdata_path=tessdata,
    )

    image = np.zeros(
        (50, 700, 3),
        dtype=np.uint8,
    )

    image[0, 0] = [10, 20, 30]

    original = image.copy()

    result = engine.recognize(image)

    assert result.text == "سلام دنیا\n"
    assert result.is_empty is False

    np.testing.assert_array_equal(
        image,
        original,
    )


def test_tessdata_path_with_spaces(tmp_path, monkeypatch):
    """Verify support for language paths containing spaces."""

    executable = tmp_path / "tesseract.exe"
    executable.touch()

    tessdata = tmp_path / "language models"
    tessdata.mkdir()

    def fake_recognition(image, lang, config, timeout):

        assert os.environ["TESSDATA_PREFIX"] == str(tessdata)
        assert "--tessdata-dir" not in config

        return "سلام\n"

    monkeypatch.setattr(
        "pytesseract.image_to_string",
        fake_recognition,
    )

    engine = TesseractOCR(
        executable=executable,
        tessdata_path=tessdata,
    )

    image = np.full(
        (50, 700),
        255,
        dtype=np.uint8,
    )

    assert engine.recognize(image).text == "سلام\n"


def test_environment_restored(tmp_path, monkeypatch):
    """Verify restoration of previous runtime settings."""

    executable = tmp_path / "tesseract.exe"
    executable.touch()

    tessdata = tmp_path / "tessdata"
    tessdata.mkdir()

    monkeypatch.setenv(
        "TESSDATA_PREFIX",
        "original_value",
    )

    monkeypatch.setattr(
        "pytesseract.pytesseract.tesseract_cmd",
        "original_engine",
    )

    monkeypatch.setattr(
        "pytesseract.image_to_string",
        lambda *args, **kwargs: "سلام\n",
    )

    engine = TesseractOCR(
        executable=executable,
        tessdata_path=tessdata,
    )

    image = np.full(
        (50, 700),
        255,
        dtype=np.uint8,
    )

    engine.recognize(image)

    assert os.environ["TESSDATA_PREFIX"] == "original_value"

    assert (
        pytesseract.pytesseract.tesseract_cmd
        == "original_engine"
    )


def test_environment_restored_after_error(
    tmp_path,
    monkeypatch,
):
    """Verify cleanup even when recognition fails."""

    executable = tmp_path / "tesseract.exe"
    executable.touch()

    tessdata = tmp_path / "tessdata"
    tessdata.mkdir()

    monkeypatch.delenv(
        "TESSDATA_PREFIX",
        raising=False,
    )

    monkeypatch.setattr(
        "pytesseract.pytesseract.tesseract_cmd",
        "original_engine",
    )

    def fake_failure(*args, **kwargs):
        raise RuntimeError("Simulated OCR failure.")

    monkeypatch.setattr(
        "pytesseract.image_to_string",
        fake_failure,
    )

    engine = TesseractOCR(
        executable=executable,
        tessdata_path=tessdata,
    )

    image = np.full(
        (50, 700),
        255,
        dtype=np.uint8,
    )

    with pytest.raises(RuntimeError):
        engine.recognize(image)

    assert "TESSDATA_PREFIX" not in os.environ

    assert (
        pytesseract.pytesseract.tesseract_cmd
        == "original_engine"
    )
