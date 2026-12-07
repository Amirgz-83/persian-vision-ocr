"""Image resizing utilities for Persian OCR experiments."""

import cv2

from src.preprocessing import validate_image


def upscale_image(image, scale=2):
    """Upscale an image using bicubic interpolation."""

    validate_image(image)

    if type(scale) is not int:
        raise TypeError("Scale must be an integer.")

    if scale not in {1, 2, 3}:
        raise ValueError("Scale must be 1, 2, or 3.")

    if scale == 1:
        return image.copy()

    height, width = image.shape[:2]

    result = cv2.resize(
        image,
        (width * scale, height * scale),
        interpolation=cv2.INTER_CUBIC,
    )

    validate_image(result)

    return result