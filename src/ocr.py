
"""
Persian Vision OCR
Tesseract recognition engine and configuration.

Author: Amirhossein Goudarzi
"""

import json
import os
import shutil

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter

import cv2
import numpy as np
import pytesseract

from src.preprocessing import validate_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_CONFIG_PATH = PROJECT_ROOT / "configs" / "local_config.json"

_ENGINE_LOCK = RLock()


@dataclass(frozen=True)
class OCRConfig:
    """Immutable Tesseract recognition settings."""

    language: str = "fas"
    oem: int = 1
    psm: int = 7
    timeout: float = 30.0

    def validate(self) -> None:
        """Validate recognition parameters."""

        if not isinstance(self.language, str):
            raise ValueError("Invalid language.")

        if not self.language.strip():
            raise ValueError("Language cannot be empty.")

        if type(self.oem) is not int:
            raise ValueError("OEM must be an integer.")

        if self.oem not in {0, 1, 2, 3}:
            raise ValueError("Unsupported OEM.")

        if type(self.psm) is not int:
            raise ValueError("PSM must be an integer.")

        if self.psm not in range(3, 14):
            raise ValueError("Unsupported recognition PSM.")

        if not np.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Timeout must be positive.")

    def to_command(self) -> str:
        """Return Tesseract recognition settings."""

        self.validate()

        return f"--oem {self.oem} --psm {self.psm}"


@dataclass(frozen=True)
class OCRResult:
    """Raw recognition result."""

    text: str
    processing_ms: float
    language: str
    oem: int
    psm: int

    @property
    def is_empty(self) -> bool:
        return not bool(self.text.strip())


class TesseractOCR:
    """Reusable Tesseract OCR interface."""

    def __init__(
        self,
        executable=None,
        tessdata_path=None,
    ):
        settings = {}

        if LOCAL_CONFIG_PATH.is_file():
            with LOCAL_CONFIG_PATH.open(
                "r",
                encoding="utf-8",
            ) as file:
                settings = json.load(file)

        executable = (
            executable
            or settings.get("tesseract_path")
            or shutil.which("tesseract")
        )

        if not executable:
            raise FileNotFoundError(
                "Tesseract executable was not found."
            )

        self.executable = Path(executable)

        if not self.executable.is_absolute():
            self.executable = PROJECT_ROOT / self.executable

        if not self.executable.is_file():
            raise FileNotFoundError(self.executable)

        tessdata_path = (
            tessdata_path
            or settings.get("tessdata_path")
            or self.executable.parent / "tessdata"
        )

        self.tessdata_path = Path(tessdata_path)

        if not self.tessdata_path.is_absolute():
            self.tessdata_path = PROJECT_ROOT / self.tessdata_path

        if not self.tessdata_path.is_dir():
            raise FileNotFoundError(self.tessdata_path)

    @contextmanager
    def _engine_context(self):
        """Temporarily configure the OCR runtime."""

        with _ENGINE_LOCK:

            previous_executable = (
                pytesseract.pytesseract.tesseract_cmd
            )

            previous_prefix = os.environ.get(
                "TESSDATA_PREFIX"
            )

            try:
                pytesseract.pytesseract.tesseract_cmd = str(
                    self.executable
                )

                os.environ["TESSDATA_PREFIX"] = str(
                    self.tessdata_path
                )

                yield

            finally:
                pytesseract.pytesseract.tesseract_cmd = (
                    previous_executable
                )

                if previous_prefix is None:
                    os.environ.pop(
                        "TESSDATA_PREFIX",
                        None,
                    )
                else:
                    os.environ["TESSDATA_PREFIX"] = (
                        previous_prefix
                    )

    def get_version(self) -> str:
        """Return installed engine version."""

        with self._engine_context():

            return str(
                pytesseract.get_tesseract_version(
                    cached=False
                )
            )

    def get_languages(self) -> list[str]:
        """Return available language identifiers."""

        with self._engine_context():

            return pytesseract.get_languages(
                cached=False
            )

    def recognize(
        self,
        image: np.ndarray,
        config: OCRConfig | None = None,
    ) -> OCRResult:
        """Recognize text without external normalization."""

        validate_image(image)

        if config is None:
            config = OCRConfig()

        config.validate()

        if image.ndim == 3:
            ocr_input = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB,
            )
        else:
            ocr_input = image

        command = config.to_command()

        with self._engine_context():

            start = perf_counter()

            prediction = pytesseract.image_to_string(
                ocr_input,
                lang=config.language,
                config=command,
                timeout=config.timeout,
            )

            elapsed_ms = (
                perf_counter() - start
            ) * 1000

        return OCRResult(
            text=prediction,
            processing_ms=elapsed_ms,
            language=config.language,
            oem=config.oem,
            psm=config.psm,
        )
