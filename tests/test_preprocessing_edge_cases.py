"""Regression tests for invalid image data and filtering parameters."""
import pytest
import numpy as np
from src.preprocessing import load_image, validate_kernel_size


def test_corrupt_image_rejected(tmp_path):
    path = tmp_path / 'corrupt.png'
    path.write_bytes(b'not an image')
    with pytest.raises(ValueError, match='Unable to read image'):
        load_image(path)


@pytest.mark.parametrize('value', [True, 3.0, '3', np.int64(3)])
def test_kernel_requires_builtin_integer(value):
    with pytest.raises(TypeError, match='Kernel size must be an integer'):
        validate_kernel_size(value)
