"""Tests for semantic feature construction."""

import numpy as np
import pytest

from src.semantic_features import (
    EMBEDDING_DIM,
    FEATURE_DIMENSIONS,
    validate_embeddings,
    build_semantic_features,
    cosine_similarity_rows,
)


@pytest.fixture
def embeddings():
    rng = np.random.default_rng(7)

    def generate():
        x = rng.normal(
            size=(5, EMBEDDING_DIM)
        ).astype(np.float32)

        return x / np.linalg.norm(
            x, axis=1, keepdims=True
        )

    return generate(), generate(), generate()


@pytest.mark.parametrize("feature_set", ["D", "E", "F"])
def test_feature_dimensions(embeddings, feature_set):
    q, s, c = embeddings

    X = build_semantic_features(q, s, c, feature_set)

    assert X.shape == (5, FEATURE_DIMENSIONS[feature_set])
    assert X.dtype == np.float32
    assert np.isfinite(X).all()


def test_feature_d_values(embeddings):
    q, s, _ = embeddings

    X = build_semantic_features(q, s, feature_set="D")

    np.testing.assert_array_equal(
        X, np.concatenate([q, s], axis=1)
    )


def test_feature_e_values(embeddings):
    q, s, _ = embeddings
    d = EMBEDDING_DIM

    X = build_semantic_features(q, s, feature_set="E")

    np.testing.assert_array_equal(X[:, :d], q)
    np.testing.assert_array_equal(X[:, d:2*d], s)
    np.testing.assert_array_equal(
        X[:, 2*d:3*d], np.abs(q - s)
    )
    np.testing.assert_array_equal(
        X[:, 3*d:4*d], q * s
    )

    np.testing.assert_allclose(
        X[:, -1], np.sum(q * s, axis=1),
        atol=1e-6
    )


def test_feature_f_values(embeddings):
    q, s, c = embeddings

    E = build_semantic_features(q, s, feature_set="E")
    F = build_semantic_features(q, s, c, "F")

    np.testing.assert_array_equal(F[:, :3073], E)
    np.testing.assert_array_equal(F[:, 3073:3841], c)

    np.testing.assert_allclose(
        F[:, -2], np.sum(q * c, axis=1),
        atol=1e-6
    )
    np.testing.assert_allclose(
        F[:, -1], np.sum(s * c, axis=1),
        atol=1e-6
    )


def test_identical_vectors(embeddings):
    q, _, _ = embeddings

    np.testing.assert_allclose(
        cosine_similarity_rows(q, q),
        1.0, atol=1e-6
    )


def test_opposite_vectors(embeddings):
    q, _, _ = embeddings

    np.testing.assert_allclose(
        cosine_similarity_rows(q, -q),
        -1.0, atol=1e-6
    )


def test_orthogonal_vectors():
    q = np.zeros((1, EMBEDDING_DIM), dtype=np.float32)
    s = np.zeros_like(q)

    q[0, 0] = 1
    s[0, 1] = 1

    assert cosine_similarity_rows(q, s).item() == 0


def test_empty_context(embeddings):
    q, s, _ = embeddings
    c = np.zeros_like(q)

    X = build_semantic_features(q, s, c, "F")

    assert np.all(X[:, 3073:] == 0)


def test_empty_question_rejected(embeddings):
    q, s, _ = embeddings

    with pytest.raises(ValueError):
        build_semantic_features(
            np.zeros_like(q), s, feature_set="D"
        )


def test_empty_citation_rejected(embeddings):
    q, s, _ = embeddings

    with pytest.raises(ValueError):
        build_semantic_features(
            q, np.zeros_like(s), feature_set="D"
        )


def test_wrong_embedding_dimension():
    with pytest.raises(ValueError):
        validate_embeddings(np.zeros((5, 100)), "test")


def test_wrong_embedding_rank():
    with pytest.raises(ValueError):
        validate_embeddings(np.zeros(768), "test")


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_embeddings(value):
    x = np.zeros((1, EMBEDDING_DIM))
    x[0, 0] = value

    with pytest.raises(ValueError):
        validate_embeddings(x, "test")


def test_unnormalized_embeddings(embeddings):
    q, _, _ = embeddings

    with pytest.raises(ValueError):
        validate_embeddings(q * 2, "test")


def test_mismatched_rows(embeddings):
    q, s, _ = embeddings

    with pytest.raises(ValueError):
        build_semantic_features(q, s[:2], feature_set="D")


def test_missing_context(embeddings):
    q, s, _ = embeddings

    with pytest.raises(ValueError):
        build_semantic_features(q, s, feature_set="F")


def test_mismatched_context(embeddings):
    q, s, c = embeddings

    with pytest.raises(ValueError):
        build_semantic_features(q, s, c[:2], "F")


def test_invalid_feature_set(embeddings):
    q, s, _ = embeddings

    with pytest.raises(ValueError):
        build_semantic_features(q, s, feature_set="G")
