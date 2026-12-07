
"""
Persian Vision OCR
Dataset loading and metadata management.

Author: Amirhossein Goudarzi
"""

from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_DIR


DATASET_DIR = RAW_DATA_DIR / "IDPL-PFOD"
ANNOTATION_PATH = DATASET_DIR / "INFO.csv"


COLUMN_MAPPING = {
    "Name of Image": "image_id",
    "kind of Background": "background",
    "kind of Font": "font",
    "kind of Font size": "font_size",
    "kind of distortion": "distortion",
    "kind of Blur": "blur",
    "true text": "ground_truth",
}


def load_annotations(
    path: Path = ANNOTATION_PATH,
) -> pd.DataFrame:
    """Load and standardize dataset annotations."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Annotation file not found: {path}"
        )

    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    missing_columns = set(COLUMN_MAPPING) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df.rename(columns=COLUMN_MAPPING)

    df["image_id"] = pd.to_numeric(
        df["image_id"],
        errors="raise",
    ).astype(int)

    df["font_size"] = pd.to_numeric(
        df["font_size"],
        errors="raise",
    ).astype(int)

    if df["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs detected.")

    if df["ground_truth"].str.strip().eq("").any():
        raise ValueError("Empty ground-truth text detected.")

    return df


def build_image_index(
    dataset_dir: Path = DATASET_DIR,
) -> dict[int, Path]:
    """Build an index mapping image IDs to TIFF paths."""

    if not dataset_dir.is_dir():
        raise FileNotFoundError(dataset_dir)

    image_index = {}

    for path in sorted(dataset_dir.rglob("*.tif")):
        image_id = int(path.stem)

        if image_id in image_index:
            raise ValueError(
                f"Duplicate image ID on disk: {image_id}"
            )

        image_index[image_id] = path

    return image_index


def load_dataset() -> pd.DataFrame:
    """Load metadata and match annotations to image files."""

    df = load_annotations()
    image_index = build_image_index()

    df["image_path"] = df["image_id"].map(image_index)

    return df
