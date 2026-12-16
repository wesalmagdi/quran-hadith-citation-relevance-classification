"""Phase 2 semantic feature representations."""

import numpy as np

MODEL_NAME = "intfloat/multilingual-e5-base"
EMBEDDING_DIM = 768
MAX_LENGTH = 512
PREFIX = "query: "

FEATURE_DIMENSIONS = {
    "D": 1536,
    "E": 3073,
    "F": 3843,
}


def validate_embeddings(vectors, name):
    """Validate embedding shape and numerical values."""

    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim != 2:
        raise ValueError(f"{name} must be a 2D array")

    if vectors.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"{name} must have {EMBEDDING_DIM} dimensions"
        )

    if not np.isfinite(vectors).all():
        raise ValueError(f"{name} contains non-finite values")

    norms = np.linalg.norm(vectors, axis=1)

    valid = (
        np.isclose(norms, 1.0, atol=1e-5)
        | (norms == 0)
    )

    if not valid.all():
        raise ValueError(
            f"{name} must contain unit or zero vectors"
        )

    return vectors


def cosine_similarity_rows(a, b):
    """Row-wise cosine similarity for normalized vectors."""

    return np.clip(
        np.sum(a * b, axis=1, keepdims=True),
        -1.0,
        1.0,
    )


def build_semantic_features(q, s, c=None, feature_set="F"):
    """Construct semantic feature sets D, E or F."""

    if feature_set not in FEATURE_DIMENSIONS:
        raise ValueError("feature_set must be D, E or F")

    q = validate_embeddings(q, "question")
    s = validate_embeddings(s, "citation")

    if q.shape != s.shape:
        raise ValueError("Question and citation shapes differ")

    if not np.any(q, axis=1).all():
        raise ValueError("Empty question embedding")

    if not np.any(s, axis=1).all():
        raise ValueError("Empty citation embedding")

    parts = [q, s]

    if feature_set in {"E", "F"}:
        parts.extend([
            np.abs(q - s),
            q * s,
            cosine_similarity_rows(q, s),
        ])

    if feature_set == "F":
        if c is None:
            raise ValueError("Feature set F requires context")

        c = validate_embeddings(c, "context")

        if c.shape != q.shape:
            raise ValueError("Context embedding shape differs")

        parts.extend([
            c,
            cosine_similarity_rows(q, c),
            cosine_similarity_rows(s, c),
        ])

    features = np.concatenate(parts, axis=1)

    expected = FEATURE_DIMENSIONS[feature_set]

    if features.shape[1] != expected:
        raise ValueError("Unexpected feature dimension")

    return features.astype(np.float32, copy=False)
