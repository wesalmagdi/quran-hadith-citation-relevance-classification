import numpy as np
import pytest

from src.semantic_augmentation import (
    augment_training_features,
)


@pytest.fixture
def training_data():
    rng = np.random.default_rng(7)

    X = rng.normal(
        size=(100, 20)
    ).astype(np.float32)

    y = np.array([0] * 20 + [1] * 80)

    return X, y


def test_target_distribution(training_data):
    X, y = training_data
    Xa, ya, mask, audit = augment_training_features(X, y)

    assert Xa.shape == (120, 20)
    assert np.array_equal(np.bincount(ya), [40, 80])
    assert audit["synthetic_rows"] == 20


def test_original_features_preserved(training_data):
    X, y = training_data
    Xa, _, _, _ = augment_training_features(X, y)

    np.testing.assert_array_equal(Xa[:len(X)], X)


def test_original_labels_preserved(training_data):
    X, y = training_data
    _, ya, _, _ = augment_training_features(X, y)

    np.testing.assert_array_equal(ya[:len(y)], y)


def test_synthetic_mask(training_data):
    X, y = training_data
    _, ya, mask, _ = augment_training_features(X, y)

    assert mask.dtype == bool
    assert not mask[:len(X)].any()
    assert mask[len(X):].all()
    assert np.all(ya[mask] == 0)


def test_finite_float32_features(training_data):
    X, y = training_data
    Xa, _, _, _ = augment_training_features(X, y)

    assert Xa.dtype == np.float32
    assert np.isfinite(Xa).all()


def test_reproducibility(training_data):
    X, y = training_data

    first = augment_training_features(X, y)
    second = augment_training_features(X, y)

    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    np.testing.assert_array_equal(first[2], second[2])

    assert first[3] == second[3]


def test_input_not_modified(training_data):
    X, y = training_data

    X_original = X.copy()
    y_original = y.copy()

    augment_training_features(X, y)

    np.testing.assert_array_equal(X, X_original)
    np.testing.assert_array_equal(y, y_original)


def test_odd_positive_count():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(101, 20)).astype(np.float32)
    y = np.array([0] * 20 + [1] * 81)

    _, ya, _, _ = augment_training_features(X, y)

    assert np.array_equal(np.bincount(ya), [41, 81])


def test_no_augmentation_when_target_met(training_data):
    X, _ = training_data
    y = np.array([0] * 40 + [1] * 60)

    Xa, ya, mask, audit = augment_training_features(X, y)

    np.testing.assert_array_equal(Xa, X)
    np.testing.assert_array_equal(ya, y)

    assert not mask.any()
    assert audit["synthetic_rows"] == 0


def test_invalid_labels(training_data):
    X, y = training_data
    y[0] = 2

    with pytest.raises(ValueError):
        augment_training_features(X, y)


def test_misaligned_labels(training_data):
    X, y = training_data

    with pytest.raises(ValueError):
        augment_training_features(X, y[:-1])


def test_insufficient_minority_samples(training_data):
    X, _ = training_data
    y = np.array([0] * 5 + [1] * 95)

    with pytest.raises(ValueError):
        augment_training_features(X, y)


def test_invalid_ratio(training_data):
    X, y = training_data

    with pytest.raises(ValueError):
        augment_training_features(X, y, ratio=1.5)


def test_nonfinite_features(training_data):
    X, y = training_data
    X[0, 0] = np.nan

    with pytest.raises(ValueError):
        augment_training_features(X, y)


def test_wrong_minority_class(training_data):
    X, y = training_data

    with pytest.raises(ValueError):
        augment_training_features(X, 1 - y)
