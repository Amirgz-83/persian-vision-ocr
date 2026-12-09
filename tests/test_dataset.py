"""Dataset loader tests with synthetic metadata and temporary file indexes.

No original dataset images or annotations are required.
"""

import pandas as pd
import pytest

from src import dataset


@pytest.fixture
def annotations(tmp_path):
    path = tmp_path / "INFO.csv"
    rows = [
        ["001", "Plain white", "Yagut", "13", "None", "None", "متن فارسی"],
        ["2", "Texture", "Mitra", "14", "None", "Gaussian", "نمونه دوم"],
    ]
    frame = pd.DataFrame(rows, columns=list(dataset.COLUMN_MAPPING))
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path, frame


def test_load_annotations_preserves_text_and_literal_none(annotations):
    path, _ = annotations
    result = dataset.load_annotations(path)
    assert list(result.columns) == list(dataset.COLUMN_MAPPING.values())
    assert result.image_id.tolist() == [1, 2]
    assert result.font_size.tolist() == [13, 14]
    assert pd.api.types.is_integer_dtype(result.image_id)
    assert pd.api.types.is_integer_dtype(result.font_size)
    assert result.ground_truth.tolist() == ["متن فارسی", "نمونه دوم"]
    assert result.distortion.tolist() == ["None", "None"]
    assert result.blur.tolist() == ["None", "Gaussian"]


def test_missing_annotation_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Annotation file not found"):
        dataset.load_annotations(tmp_path / "absent.csv")


def test_missing_required_column(annotations):
    path, frame = annotations
    frame.drop(columns="true text").to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        dataset.load_annotations(path)


@pytest.mark.parametrize("column", ["Name of Image", "kind of Font size"])
def test_non_numeric_fields_rejected(annotations, column):
    path, frame = annotations
    frame.loc[0, column] = "invalid"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        dataset.load_annotations(path)


def test_duplicate_numeric_image_ids(annotations):
    path, frame = annotations
    frame.loc[1, "Name of Image"] = "1"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Duplicate image IDs"):
        dataset.load_annotations(path)


@pytest.mark.parametrize("text", ["", "   ", "\t\n"])
def test_empty_ground_truth_rejected(annotations, text):
    path, frame = annotations
    frame.loc[0, "true text"] = text
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Empty ground-truth"):
        dataset.load_annotations(path)


def test_image_index_recurses_and_ignores_non_tiff(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    first = tmp_path / "1.tif"
    second = nested / "002.tif"
    for path in (first, second, tmp_path / "3.png"):
        path.touch()
    assert dataset.build_image_index(tmp_path) == {1: first, 2: second}


def test_missing_image_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        dataset.build_image_index(tmp_path / "absent")


def test_duplicate_image_ids_on_disk(tmp_path):
    (tmp_path / "1.tif").touch()
    (tmp_path / "001.tif").touch()
    with pytest.raises(ValueError, match="Duplicate image ID on disk"):
        dataset.build_image_index(tmp_path)


def test_non_numeric_tiff_filename(tmp_path):
    (tmp_path / "not_numeric.tif").touch()
    with pytest.raises(ValueError):
        dataset.build_image_index(tmp_path)


def test_load_dataset_matches_paths_and_exposes_missing_images(annotations, monkeypatch):
    path, _ = annotations
    image = path.parent / "1.tif"
    image.touch()
    load_annotations = dataset.load_annotations
    build_image_index = dataset.build_image_index
    monkeypatch.setattr(dataset, "load_annotations", lambda: load_annotations(path))
    monkeypatch.setattr(dataset, "build_image_index", lambda: build_image_index(path.parent))
    result = dataset.load_dataset()
    assert result.image_id.tolist() == [1, 2]
    assert result.image_path.iloc[0] == image
    assert pd.isna(result.image_path.iloc[1])
    assert result.ground_truth.tolist() == ["متن فارسی", "نمونه دوم"]
