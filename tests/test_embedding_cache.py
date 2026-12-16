"""Tests for persistent embedding caching."""

import numpy as np
import pytest

from src.embedding_cache import (
    EmbeddingCache,
    cache_identity,
)
from src.semantic_features import EMBEDDING_DIM


class FakeEncoder:
    revision = "test-revision"

    def __init__(self):
        self.calls = 0

    def encode(self, texts, allow_empty=False):
        self.calls += 1

        vectors = np.zeros(
            (len(texts), EMBEDDING_DIM),
            dtype=np.float32,
        )

        for i, text in enumerate(texts):
            if text.strip():
                vectors[i, 0] = 1

        return vectors, {"rows": len(texts)}


def test_cache_reuse(tmp_path):
    cache = EmbeddingCache(tmp_path)
    encoder = FakeEncoder()

    texts = ["ما الحكم؟", "ما الدليل؟"]

    first, audit1 = cache.get_or_encode(
        encoder, texts, "P1", "question"
    )

    second, audit2 = cache.get_or_encode(
        encoder, texts, "P1", "question"
    )

    assert encoder.calls == 1
    assert audit1["cache_hit"] is False
    assert audit2["cache_hit"] is True

    np.testing.assert_array_equal(first, second)


def test_cache_identity_changes():
    original = cache_identity(
        ["نص"], "P1", "question", "rev1"
    )

    alternatives = [
        cache_identity(
            ["نَصّ"], "P1", "question", "rev1"
        ),
        cache_identity(
            ["نص"], "P0", "question", "rev1"
        ),
        cache_identity(
            ["نص"], "P1", "citation", "rev1"
        ),
        cache_identity(
            ["نص"], "P1", "question", "rev2"
        ),
    ]

    assert all(
        key != original for key in alternatives
    )


def test_order_affects_cache_identity():
    first = cache_identity(
        ["أول", "ثان"], "P1", "question", "rev1"
    )

    second = cache_identity(
        ["ثان", "أول"], "P1", "question", "rev1"
    )

    assert first != second


def test_empty_context(tmp_path):
    cache = EmbeddingCache(tmp_path)

    vectors, _ = cache.get_or_encode(
        FakeEncoder(),
        ["", "نص"],
        "P1",
        "context",
        allow_empty=True,
    )

    assert np.all(vectors[0] == 0)
    assert np.linalg.norm(vectors[1]) == 1


def test_empty_question_rejected(tmp_path):
    cache = EmbeddingCache(tmp_path)

    with pytest.raises(ValueError):
        cache.get_or_encode(
            FakeEncoder(),
            [""],
            "P1",
            "question",
        )


def test_invalid_cached_shape(tmp_path):
    cache = EmbeddingCache(tmp_path)
    encoder = FakeEncoder()

    _, audit = cache.get_or_encode(
        encoder, ["نص"], "P1", "question"
    )

    path = tmp_path / (
        audit["cache_key"] + ".npy"
    )

    np.save(
        path,
        np.zeros((1, 100), dtype=np.float32)
    )

    with pytest.raises(ValueError):
        cache.get_or_encode(
            encoder, ["نص"], "P1", "question"
        )
