
"""
Persian Vision OCR
First dataset image visualization.

Author: Amirhossein Goudarzi
"""

import cv2
import matplotlib.pyplot as plt

from src.config import RAW_DATA_DIR, RESULTS_ROOT


IMAGE_PATH = (
    RAW_DATA_DIR
    / "IDPL-PFOD"
    / "Badr"
    / "00001.tif"
)


def main() -> None:
    """Load and visualize a sample Persian text image."""

    print("=" * 60)
    print("PERSIAN VISION OCR")
    print("Sample Image Visualization")
    print("=" * 60)

    image = cv2.imread(
        str(IMAGE_PATH),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise RuntimeError(
            f"Unable to load image: {IMAGE_PATH}"
        )

    height, width, channels = image.shape

    print(f"Image: {IMAGE_PATH.name}")
    print(f"Width: {width} pixels")
    print(f"Height: {height} pixels")
    print(f"Channels: {channels}")
    print(f"Data type: {image.dtype}")
    print(f"Minimum pixel value: {image.min()}")
    print(f"Maximum pixel value: {image.max()}")

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    figure, axis = plt.subplots(figsize=(12, 3))

    axis.imshow(image_rgb)
    axis.set_title(
        "IDPL-PFOD Sample Image — Badr Font"
    )
    axis.axis("off")

    figure.tight_layout()

    output_dir = RESULTS_ROOT / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "first_dataset_sample.png"

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    print(f"\nFigure saved to: {output_path}")

    plt.show()


if __name__ == "__main__":
    main()

