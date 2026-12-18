import numpy as np
import pandas as pd
import pytest

from sklearn.exceptions import NotFittedError

from src.semantic_pca import (
    SemanticPCA,
    fit_pca_partition,
)


@pytest.fixture
def sample():
    rng = np.random.default_rng(7)

    X = rng.normal(
        size=(100, 20)
    ).astype(np.float32)

    metadata = pd.DataFrame({
        "question_id": np.repeat(
            np.arange(20), 5
        )
    })

    return X, metadata


def test_output_dimensions(sample):
    X, _ = sample

    reducer = SemanticPCA(10).fit(X[:80])

    for k in (10, 8, 4, 2):
        result = reducer.transform(X[80:], k)

        assert result.shape == (20, k)
        assert result.dtype == np.float32
        assert np.isfinite(result).all()


def test_nested_components(sample):
    X, _ = sample

    reducer = SemanticPCA(10).fit(X[:80])

    large = reducer.transform(X[80:], 10)
    small = reducer.transform(X[80:], 4)

    np.testing.assert_allclose(
        large[:, :4], small
    )


def test_training_only_fit(sample):
    X, metadata = sample

    reducer, train, val = fit_pca_partition(
        X,
        metadata,
        np.arange(80),
        np.arange(80, 100),
        max_components=10,
    )

    np.testing.assert_allclose(
        reducer.pca_.mean_,
        X[:80].mean(axis=0),
        atol=1e-6,
    )

    assert train.shape == (80, 10)
    assert val.shape == (20, 10)


def test_validation_does_not_change_pca(sample):
    X, metadata = sample

    fit = np.arange(80)
    val = np.arange(80, 100)

    first, _, _ = fit_pca_partition(
        X, metadata, fit, val,
        max_components=10,
    )

    changed = X.copy()
    changed[val] += 1000

    second, _, _ = fit_pca_partition(
        changed, metadata, fit, val,
        max_components=10,
    )

    np.testing.assert_allclose(
        first.pca_.components_,
        second.pca_.components_,
    )


def test_question_leakage(sample):
    X, metadata = sample

    with pytest.raises(ValueError, match="question leakage"):
        fit_pca_partition(
            X,
            metadata,
            np.arange(81),
            np.arange(81, 100),
            max_components=10,
        )


def test_row_overlap(sample):
    X, metadata = sample

    with pytest.raises(ValueError, match="row overlap"):
        fit_pca_partition(
            X,
            metadata,
            np.arange(80),
            np.arange(79, 100),
            max_components=10,
        )


def test_explained_variance(sample):
    X, _ = sample

    reducer = SemanticPCA(10).fit(X[:80])

    ratios = [
        reducer.explained_variance(k)
        for k in (2, 4, 8, 10)
    ]

    assert all(0 <= r <= 1 for r in ratios)
    assert ratios == sorted(ratios)


def test_reproducibility(sample):
    X, _ = sample

    first = SemanticPCA(10).fit(X[:80])
    second = SemanticPCA(10).fit(X[:80])

    np.testing.assert_allclose(
        first.transform(X[80:]),
        second.transform(X[80:]),
    )


def test_invalid_values(sample):
    X, _ = sample

    X[0, 0] = np.nan

    with pytest.raises(ValueError, match="Non-finite"):
        SemanticPCA(10).fit(X)


def test_invalid_dimensions(sample):
    X, _ = sample

    with pytest.raises(ValueError):
        SemanticPCA(21).fit(X)


def test_unfitted_transform(sample):
    X, _ = sample

    with pytest.raises(NotFittedError):
        SemanticPCA(10).transform(X)
