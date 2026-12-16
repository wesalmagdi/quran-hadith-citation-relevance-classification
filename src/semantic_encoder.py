"""Frozen multilingual E5 embedding extraction."""

import numpy as np

from src.semantic_features import (
    MODEL_NAME,
    EMBEDDING_DIM,
    MAX_LENGTH,
    PREFIX,
    validate_embeddings,
)


class E5Encoder:
    """Extract normalized multilingual E5 embeddings."""

    def __init__(
        self,
        revision,
        device=None,
        batch_size=8,
    ):
        import torch
        from sentence_transformers import SentenceTransformer

        if not revision:
            raise ValueError("Model revision must be specified")

        if batch_size < 1:
            raise ValueError("Batch size must be positive")

        self.revision = revision
        self.batch_size = batch_size

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = SentenceTransformer(
            MODEL_NAME,
            revision=self.revision,
            device=self.device,
        )

        self.model.max_seq_length = MAX_LENGTH
        self.model.eval()
        self.model.requires_grad_(False)

        self.tokenizer = self.model.tokenizer

        if self.model.get_sentence_embedding_dimension() != EMBEDDING_DIM:
            raise ValueError("Unexpected embedding dimension")

    def encode(self, texts, allow_empty=False):
        """Encode texts and return embeddings with audit statistics."""

        texts = list(texts)

        if not all(isinstance(text, str) for text in texts):
            raise TypeError("All inputs must be strings")

        empty = np.array(
            [not text.strip() for text in texts],
            dtype=bool,
        )

        if empty.any() and not allow_empty:
            raise ValueError("Empty required text")

        vectors = np.zeros(
            (len(texts), EMBEDDING_DIM),
            dtype=np.float32,
        )

        indices = np.flatnonzero(~empty)

        # Encode each distinct text only once.
        unique_texts = list(dict.fromkeys(
            texts[i] for i in indices
        ))

        inputs = [
            PREFIX + text for text in unique_texts
        ]

        token_lengths = {}

        for start in range(0, len(inputs), 128):
            batch = inputs[start:start + 128]

            tokens = self.tokenizer(
                batch,
                add_special_tokens=True,
                truncation=False,
                padding=False,
                return_attention_mask=False,
                verbose=False,
            )

            for j, ids in enumerate(tokens["input_ids"]):
                token_lengths[unique_texts[start + j]] = len(ids)

        if inputs:
            encoded = self.model.encode(
                inputs,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            )

            encoded = validate_embeddings(
                encoded, "E5 output"
            )

            if not np.any(encoded, axis=1).all():
                raise ValueError("Unexpected zero E5 embedding")

            lookup = {
                text: vector
                for text, vector in zip(unique_texts, encoded)
            }

            for i in indices:
                vectors[i] = lookup[texts[i]]

        lengths = [
            token_lengths[texts[i]] for i in indices
        ]

        audit = {
            "rows": len(texts),
            "unique_nonempty_texts": len(unique_texts),
            "empty_rows": int(empty.sum()),
            "truncated_rows": sum(
                length > MAX_LENGTH for length in lengths
            ),
            "max_tokens_before_truncation": max(
                lengths, default=0
            ),
            "model": MODEL_NAME,
            "revision": self.revision,
            "prefix": PREFIX,
            "max_length": MAX_LENGTH,
            "device": self.device,
        }

        return vectors, audit
