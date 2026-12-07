"""Verify the application service using a real Persian OCR engine."""

import json
from hashlib import sha256

import numpy as np

from src.application import (
    ApplicationConfig,
    OCRApplication,
    RESEARCH_CONFIG,
    decode_image,
)
from src.dataset import load_dataset
from src.ocr import TesseractOCR


def main():
    print("=" * 70)
    print("PERSIAN VISION OCR - APPLICATION INTEGRATION TEST")
    print("=" * 70)

    dataset = load_dataset()
    sample = dataset.loc[dataset["image_id"] == 21969].iloc[0]

    from pathlib import Path

    image_path = Path(sample["image_path"])
    reference = sample["ground_truth"]

    image_bytes = image_path.read_bytes()
    source_hash = sha256(image_bytes).hexdigest()

    image = decode_image(image_bytes)
    original = image.copy()

    engine = TesseractOCR()
    application = OCRApplication(engine=engine)

    baseline_config = ApplicationConfig(
        preprocessing="P00_raw",
        normalization="N00_raw",
    )

    baseline = application.run(
        image,
        config=baseline_config,
        reference=reference,
    )

    combined = application.run(
        image,
        config=RESEARCH_CONFIG,
        reference=reference,
    )

    assert np.array_equal(image, original)
    assert sha256(image_path.read_bytes()).hexdigest() == source_hash

    height, width = image.shape[:2]

    assert baseline.processed_image.shape[:2] == (height, width)
    assert combined.processed_image.shape[:2] == (
        height * 2,
        width * 2,
    )

    assert baseline.raw_text == baseline.normalized_text

    assert combined.raw_metrics is not None
    assert combined.normalized_metrics is not None

    assert combined.total_ms >= 0
    assert combined.preprocessing_ms >= 0
    assert combined.ocr_ms >= 0
    assert combined.normalization_ms >= 0

    print("\nENVIRONMENT")
    print("OCR engine:", engine.get_version())
    print("Image ID:", sample["image_id"])
    print("Original shape:", image.shape)
    print("Processed shape:", combined.processed_image.shape)

    print("\nBASELINE RESULT")
    print(json.dumps(
        baseline.to_dict(),
        ensure_ascii=True,
        indent=2,
    ))

    print("\nRESEARCH CONFIGURATION RESULT")
    print(json.dumps(
        combined.to_dict(),
        ensure_ascii=True,
        indent=2,
    ))

    print("\nVALIDATION")
    print("Input preservation: PASSED")
    print("Source file preservation: PASSED")
    print("Image dimensions: PASSED")
    print("Baseline normalization identity: PASSED")
    print("Metric availability: PASSED")
    print("Timing validation: PASSED")
    print("JSON serialization: PASSED")

    print("\nAPPLICATION INTEGRATION TEST COMPLETED")


if __name__ == "__main__":
    main()