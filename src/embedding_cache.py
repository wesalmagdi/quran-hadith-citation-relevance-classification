"""Persistent cache for frozen semantic embeddings."""

import hashlib
import json
from pathlib import Path

import numpy as np

from src.semantic_features import (
    MODEL_NAME,
    EMBEDDING_DIM,
    MAX_LENGTH,
    PREFIX,
    validate_embeddings,
)


def cache_identity(texts, variant, field, revision):
    """Identify the exact embedding extraction configuration."""

    payload = {
        "cache_version": 1,
        "model": MODEL_NAME,
        "revision": revision,
        "variant": variant,
        "field": field,
        "prefix": PREFIX,
        "max_length": MAX_LENGTH,
        "embedding_dim": EMBEDDING_DIM,
        "pooling": "mean",
        "normalized": True,
        "dtype": "float32",
        "texts": list(texts),
    }

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


class EmbeddingCache:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(
            parents=True, exist_ok=True
        )

    def get_or_encode(
        self,
        encoder,
        texts,
        variant,
        field,
        allow_empty=False,
    ):
        texts = list(texts)

        if not all(isinstance(t, str) for t in texts):
            raise TypeError("Expected string inputs")

        empty = np.array(
            [not t.strip() for t in texts],
            dtype=bool,
        )

        if empty.any() and not allow_empty:
            raise ValueError("Empty required text")

        key = cache_identity(
            texts,
            variant,
            field,
            encoder.revision,
        )

        array_path = self.directory / f"{key}.npy"
        metadata_path = self.directory / f"{key}.json"

        if array_path.exists() and metadata_path.exists():
            vectors = np.load(
                array_path,
                allow_pickle=False,
            )

            audit = json.loads(
                metadata_path.read_text(
                    encoding="utf-8"
                )
            )

            if audit.get("cache_key") != key:
                raise ValueError("Cache identity mismatch")

            vectors = self._validate(
                vectors, texts, empty
            )

            audit["cache_hit"] = True

            return vectors, audit

        vectors, audit = encoder.encode(
            texts,
            allow_empty=allow_empty,
        )

        vectors = self._validate(
            vectors, texts, empty
        )

        audit.update({
            "cache_key": key,
            "variant": variant,
            "field": field,
            "cache_hit": False,
        })

        # Write temporary files before publishing cache.
        temp_array = self.directory / f"{key}.tmp.npy"
        temp_metadata = self.directory / f"{key}.tmp.json"

        np.save(temp_array, vectors)

        temp_metadata.write_text(
            json.dumps(audit, indent=2),
            encoding="utf-8",
        )

        temp_array.replace(array_path)
        temp_metadata.replace(metadata_path)

        return vectors, audit

    @staticmethod
    def _validate(vectors, texts, empty):
        if vectors.dtype != np.float32:
            raise ValueError("Expected float32 embeddings")

        vectors = validate_embeddings(
            vectors, "cached embeddings"
        )

        if vectors.shape != (
            len(texts), EMBEDDING_DIM
        ):
            raise ValueError("Cached row count mismatch")

        zero_rows = ~np.any(vectors, axis=1)

        if not np.array_equal(zero_rows, empty):
            raise ValueError("Empty embedding mismatch")

        return vectors
