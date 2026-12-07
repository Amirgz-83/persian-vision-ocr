
"""
Persian Vision OCR
First Persian text recognition experiment.

Author: Amirhossein Goudarzi
"""

import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR
from src.dataset import load_dataset
from src.preprocessing import load_image
from src.pipeline import preprocess_image
from src.presets import get_preset
from src.ocr import OCRConfig, TesseractOCR
from src.metrics import calculate_ocr_metrics


IMAGE_ID = 21969
PRESET_NAME = "P00_raw"


def main() -> None:
    """Perform the first Persian OCR experiment."""

    print("=" * 60)
    print("PERSIAN VISION OCR")
    print("First Persian Text Recognition")
    print("=" * 60)

    engine = TesseractOCR()

    config = OCRConfig(
        language="fas",
        oem=1,
        psm=7,
        timeout=30.0,
    )

    if config.language not in engine.get_languages():
        raise RuntimeError(
            "Persian language model is unavailable."
        )

    pilot = pd.read_csv(
        PROCESSED_DATA_DIR / "splits" / "pilot.csv"
    )

    if IMAGE_ID not in set(pilot["image_id"]):
        raise ValueError(
            "Selected image does not belong to pilot."
        )

    dataset = load_dataset()

    row = dataset.loc[
        dataset["image_id"] == IMAGE_ID
    ].iloc[0]

    image = load_image(row["image_path"])
    original = image.copy()

    processed = preprocess_image(
        image,
        get_preset(PRESET_NAME),
    )

    if not np.array_equal(image, processed):
        raise RuntimeError(
            "Raw baseline was modified."
        )

    result = engine.recognize(
        processed,
        config,
    )

    if not np.array_equal(image, original):
        raise RuntimeError(
            "Original image was modified."
        )

    reference = row["ground_truth"]
    prediction = result.text

    print(f"Engine: {engine.get_version()}")
    print(f"Image ID: {IMAGE_ID}")
    print(f"Background: {row['background']}")
    print(f"Font: {row['font']}")
    print(f"Font size: {row['font_size']}")
    print(f"Image shape: {image.shape}")
    print(f"Language: {config.language}")
    print(f"OCR config: {config.to_command()}")
    print(f"Preprocessing: {PRESET_NAME}")

    print("\nGround Truth")
    print("-" * 60)
    print(reference)

    print("\nRaw OCR Prediction")
    print("-" * 60)
    print(prediction)

    print("\nRaw Representation")
    print("-" * 60)
    print("Ground truth:", repr(reference))
    print("Prediction:", repr(prediction))

    print("\nRecognition Statistics")
    print("-" * 60)

    print(f"Ground truth length: {len(reference)}")
    print(f"Prediction length: {len(prediction)}")
    print(f"OCR latency: {result.processing_ms:.4f} ms")
    print(f"Empty prediction: {result.is_empty}")

    metrics = calculate_ocr_metrics(
        reference,
        prediction,
    )

    print("\nOCR Evaluation Metrics")
    print("-" * 60)

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.6f}")
        else:
            print(f"{name}: {value}")

    print("\nFIRST OCR EXECUTION: COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
