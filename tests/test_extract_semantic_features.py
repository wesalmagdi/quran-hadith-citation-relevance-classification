"""Integration tests for semantic feature extraction."""

import json

import numpy as np
import pandas as pd
import pytest

from src.prepare_data import KEY
from src.embedding_cache import EmbeddingCache
from src.extract_semantic_features import (
    extract_partition,
    load_config,
)
from src.semantic_features import EMBEDDING_DIM


class FakeEncoder:
    revision = "test-revision"

    def encode(self, texts, allow_empty=False):
        vectors = np.zeros(
            (len(texts), EMBEDDING_DIM),
            dtype=np.float32,
        )

        for i, text in enumerate(texts):
            if text.strip():
                vectors[i, i % EMBEDDING_DIM] = 1

        return vectors, {"rows": len(texts)}


def make_dataset():
    return pd.DataFrame({
        "question_id": [10, 20],
        "Response_ID": [100, 200],
        "Annotation_ID": [1000, 2000],
        "question": ["مَا الحُكْمُ؟", "ما الدليل؟"],
        "span_text": ["نَصّ", "دليل"],
        "generated_answer": ["قبل X بعد", "قبل X بعد"],
        "span_start": [4, 4],
        "span_end": [5, 5],
        "context_before": ["قبل ", "قبل "],
        "context_after": [" بعد", " بعد"],
        "context": ["قبل   بعد", "قبل   بعد"],
        "label": [1, 0],
    })


def test_configuration():
    config = load_config()

    assert config["required_experiments"] == {
        "P0": ["F"],
        "P1": ["D", "E", "F"],
    }


@pytest.mark.parametrize(
    "variant,feature_sets",
    [
        ("P0", ["F"]),
        ("P1", ["D", "E", "F"]),
    ],
)
def test_extraction(tmp_path, variant, feature_sets):
    raw = make_dataset()

    audit = extract_partition(
        raw=raw,
        split="train",
        variant=variant,
        encoder=FakeEncoder(),
        cache=EmbeddingCache(tmp_path / "cache"),
        feature_sets=feature_sets,
        output_dir=tmp_path / "features",
    )

    destination = (
        tmp_path / "features" / variant / "train"
    )

    ids = pd.read_csv(destination / "row_ids.csv")

    pd.testing.assert_frame_equal(
        ids[KEY], raw[KEY]
    )

    assert ids.row_index.tolist() == [0, 1]

    for feature_set in feature_sets:
        X = np.load(
            destination / f"{feature_set}.npy",
            allow_pickle=False,
        )

        assert X.shape[0] == len(raw)
        assert X.dtype == np.float32
        assert np.isfinite(X).all()

        # Verify that matrix rows follow identifier order.
        assert X[0, 0] == 1
        assert X[1, 1] == 1

    saved = json.loads(
        (destination / "audit.json").read_text()
    )

    assert saved == audit
    assert saved["rows"] == 2


def test_duplicate_ids_rejected(tmp_path):
    raw = make_dataset()

    raw.loc[1, KEY] = raw.loc[0, KEY].values

    with pytest.raises(ValueError, match="Duplicate"):
        extract_partition(
            raw=raw,
            split="train",
            variant="P1",
            encoder=FakeEncoder(),
            cache=EmbeddingCache(tmp_path / "cache"),
            feature_sets=["F"],
            output_dir=tmp_path / "features",
        )
