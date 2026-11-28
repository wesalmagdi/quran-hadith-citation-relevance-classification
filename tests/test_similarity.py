"""Unit tests for character-level similarity."""

import numpy as np
import pytest

from sklearn.exceptions import NotFittedError
from sklearn.metrics.pairwise import cosine_similarity

from src.similarity import CharacterSimilarity


@pytest.fixture
def fitted_model():

    model = CharacterSimilarity()

    model.fit(
        ["الصلاة", "الصيام", "الزكاة"],
        ["بالصلاة", "الصيام", "الزكاة"]
    )

    return model

def test_identical_texts(fitted_model):

    scores = fitted_model.transform(
        ["الصلاة"],
        ["الصلاة"]
    )

    assert scores[0] == pytest.approx(1.0)

def test_disjoint_ngrams(fitted_model):

    scores = fitted_model.transform(
        ["الصلاة"],
        ["الزكاة"]
    )

    assert scores[0] == pytest.approx(0.0)

def test_related_words(fitted_model):

    scores = fitted_model.transform(
        ["الصلاة", "الصلاة"],
        ["بالصلاة", "الصيام"]
    )

    assert scores[0] > scores[1]


def test_related_words(fitted_model):

    scores = fitted_model.transform(
        ["الصلاة", "الصلاة"],
        ["بالصلاة", "الصيام"]
    )

    assert scores[0] > scores[1]


def test_symmetry(fitted_model):

    forward = fitted_model.transform(
        ["الصلاة"],
        ["بالصلاة"]
    )

    backward = fitted_model.transform(
        ["بالصلاة"],
        ["الصلاة"]
    )

    np.testing.assert_allclose(
        forward,
        backward
    )

def test_output_shape_and_range(fitted_model):

    scores = fitted_model.transform(
        ["الصلاة", "الصيام", "الزكاة"],
        ["بالصلاة", "الزكاة", "الزكاة"]
    )

    assert scores.shape == (3,)

    assert np.isfinite(scores).all()

    assert (scores >= 0).all()

    assert (scores <= 1).all()

def test_empty_texts(fitted_model):

    scores = fitted_model.transform(
        ["", "الصلاة", ""],
        ["الصلاة", "", ""]
    )

    np.testing.assert_array_equal(
        scores,
        [0.0, 0.0, 0.0]
    )


def test_unseen_ngrams(fitted_model):

    scores = fitted_model.transform(
        ["زززززز"],
        ["الصلاة"]
    )

    assert scores[0] == pytest.approx(0.0)


def test_empty_batch(fitted_model):

    scores = fitted_model.transform([], [])

    assert scores.shape == (0,)


def test_transform_before_fit():

    model = CharacterSimilarity()

    with pytest.raises(NotFittedError):

        model.transform(
            ["الصلاة"],
            ["الصلاة"]
        )


def test_fit_length_mismatch():

    model = CharacterSimilarity()

    with pytest.raises(ValueError):

        model.fit(
            ["الصلاة", "الصيام"],
            ["الصلاة"]
        )


def test_transform_length_mismatch(fitted_model):

    with pytest.raises(ValueError):

        fitted_model.transform(
            ["الصلاة", "الصيام"],
            ["الصلاة"]
        )

def test_vocabulary_unchanged(fitted_model):

    original_vocab = (
        fitted_model.vectorizer.vocabulary_.copy()
    )

    original_idf = (
        fitted_model.vectorizer.idf_.copy()
    )

    fitted_model.transform(
        ["زززززز"],
        ["جججججج"]
    )

    assert (
        fitted_model.vectorizer.vocabulary_
        == original_vocab
    )

    np.testing.assert_array_equal(
        fitted_model.vectorizer.idf_,
        original_idf
    )

def test_matches_sklearn_cosine(fitted_model):

    questions = [
        "الصلاة",
        "الصيام",
        "الزكاة"
    ]

    citations = [
        "بالصلاة",
        "الزكاة",
        "الزكاة"
    ]

    Q = fitted_model.vectorizer.transform(
        questions
    )

    C = fitted_model.vectorizer.transform(
        citations
    )

    expected = np.diag(
        cosine_similarity(Q, C)
    )

    actual = fitted_model.transform(
        questions,
        citations
    )

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-10
    )


