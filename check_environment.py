
"""
Persian Vision OCR
Environment verification script.

This script checks the Python environment and
the core dependencies required by the project.
"""

import sys
import platform
from importlib.metadata import version

import cv2
import numpy as np
import pandas as pd
import matplotlib
import PIL
import pytesseract
import jiwer
import pytest
import ipykernel


def main():
    """Display system information and installed dependencies."""

    print("=" * 50)
    print("PERSIAN VISION OCR")
    print("Environment Verification")
    print("=" * 50)

    print(f"Operating System: {platform.system()}")
    print(f"Python Version: {platform.python_version()}")
    print(f"Python Executable: {sys.executable}")

    print("\nInstalled Libraries:")
    print("-" * 50)

    packages = [
        "numpy",
        "opencv-python",
        "pandas",
        "matplotlib",
        "pillow",
        "pytesseract",
        "jiwer",
        "pytest",
        "ipykernel",
    ]

    for package in packages:
        print(f"{package:<20} {version(package)}")

    print("-" * 50)
    print("Environment verification completed successfully!")
    print("=" * 50)


if __name__ == "__main__":
    main()
