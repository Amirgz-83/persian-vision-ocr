
"""
Persian Vision OCR
Real-engine portability verification.

Author: Amirhossein Goudarzi
"""

import shutil

from pathlib import Path
from tempfile import TemporaryDirectory

from src.dataset import load_dataset
from src.preprocessing import load_image
from src.ocr import OCRConfig, TesseractOCR
from src.metrics import calculate_ocr_metrics


def main():

    engine = TesseractOCR()

    config = OCRConfig(
        language="fas",
        oem=1,
        psm=7,
    )

    dataset = load_dataset()

    row = dataset.loc[
        dataset["image_id"] == 21969
    ].iloc[0]

    image = load_image(row["image_path"])

    original_result = engine.recognize(
        image,
        config,
    )

    with TemporaryDirectory(
        prefix="persian ocr ",
    ) as temporary_directory:

        model_directory = (
            Path(temporary_directory)
            / "language models"
        )

        model_directory.mkdir()

        shutil.copy2(
            engine.tessdata_path / "fas.traineddata",
            model_directory / "fas.traineddata",
        )

        portable_engine = TesseractOCR(
            executable=engine.executable,
            tessdata_path=model_directory,
        )

        languages = portable_engine.get_languages()

        assert "fas" in languages
        assert " " in str(model_directory)

        portable_result = portable_engine.recognize(
            image,
            config,
        )

        assert not portable_result.is_empty

        assert (
            original_result.text
            == portable_result.text
        )

        metrics = calculate_ocr_metrics(
            row["ground_truth"],
            portable_result.text,
        )

        print(f"Engine: {portable_engine.get_version()}")
        print(f"Languages: {languages}")
        print("Path with spaces: PASSED")
        print("Prediction consistency: PASSED")

        print(
            f"CER: {metrics['cer_percent']:.6f}%"
        )

        print(
            f"WER: {metrics['wer_percent']:.6f}%"
        )

    print("Temporary directory cleanup: COMPLETED")
    print("OCR PORTABILITY STATUS: PASSED")


if __name__ == "__main__":
    main()
