import numpy as np
import pandas as pd
import pytest

from src.extract_augmented_features import (
    load_partition_rows,
    validate_partition,
    load_matrix,
)


@pytest.fixture
def partition(tmp_path):
    rows = pd.DataFrame({
        "pool_index": [0, 1, 2, 3],
        "question_id": ["Q1", "Q1", "Q2", "Q2"],
        "Response_ID": ["R1", "R1", "R2", "R2"],
        "Annotation_ID": ["1", "2", "1", "2"],
        "label": [0, 1, 0, 1],
        "validation_fold": [2, 2, 1, 1],
    })

    frozen = rows.set_index("pool_index")

    train = rows.iloc[:2].copy()
    val = rows.iloc[2:].copy()

    train.to_csv(tmp_path / "row_ids.csv", index=False)

    return tmp_path, frozen, train, val


def test_valid_metadata(partition):
    folder, frozen, train, _ = partition

    actual = load_partition_rows(
        folder, [0, 1], frozen, 1
    )

    assert len(actual) == 2
    assert actual.label.tolist() == [0, 1]


def test_wrong_label_rejected(partition):
    folder, frozen, train, _ = partition

    train["label"] = [1, 0]
    train.to_csv(folder / "row_ids.csv", index=False)

    with pytest.raises(AssertionError):
        load_partition_rows(folder, [0, 1], frozen, 1)


def test_wrong_row_order_rejected(partition):
    folder, frozen, train, _ = partition

    train.iloc[::-1].to_csv(
        folder / "row_ids.csv", index=False
    )

    with pytest.raises(AssertionError):
        load_partition_rows(folder, [0, 1], frozen, 1)


def test_wrong_identifier_rejected(partition):
    folder, frozen, train, _ = partition

    train.loc[0, "Response_ID"] = "WRONG"
    train.to_csv(folder / "row_ids.csv", index=False)

    with pytest.raises(AssertionError):
        load_partition_rows(folder, [0, 1], frozen, 1)


def test_valid_outer_partition(partition):
    _, _, train, val = partition

    validate_partition(train, val, 1, "outer")


def test_question_leakage_rejected(partition):
    _, _, train, val = partition

    val["question_id"] = "Q1"

    with pytest.raises(ValueError, match="Question-level"):
        validate_partition(train, val, 1, "outer")


def test_row_overlap_rejected(partition):
    _, _, train, val = partition

    val["pool_index"] = [0, 3]

    with pytest.raises(ValueError, match="row overlap"):
        validate_partition(train, val, 1, "outer")


def test_outer_records_in_training_rejected(partition):
    _, _, train, val = partition

    train["validation_fold"] = 1

    with pytest.raises(ValueError, match="Outer validation"):
        validate_partition(train, val, 1, "outer")


def test_outer_records_in_inner_validation_rejected(partition):
    _, _, train, val = partition

    with pytest.raises(ValueError, match="inner validation"):
        validate_partition(train, val, 1, "inner")


def test_valid_matrix(tmp_path):
    path = tmp_path / "F1.npy"
    X = np.ones((10, 512), dtype=np.float32)

    np.save(path, X)

    np.testing.assert_array_equal(
        load_matrix(path, 10, 512), X
    )


def test_wrong_shape_rejected(tmp_path):
    path = tmp_path / "F1.npy"
    np.save(path, np.ones((10, 128), dtype=np.float32))

    with pytest.raises(ValueError, match="shape"):
        load_matrix(path, 10, 512)


def test_wrong_dtype_rejected(tmp_path):
    path = tmp_path / "F1.npy"
    np.save(path, np.ones((10, 512), dtype=np.float64))

    with pytest.raises(ValueError, match="dtype"):
        load_matrix(path, 10, 512)


def test_nonfinite_matrix_rejected(tmp_path):
    path = tmp_path / "F1.npy"

    X = np.ones((10, 512), dtype=np.float32)
    X[0, 0] = np.nan

    np.save(path, X)

    with pytest.raises(ValueError, match="Non-finite"):
        load_matrix(path, 10, 512)
