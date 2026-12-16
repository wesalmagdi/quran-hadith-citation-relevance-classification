"""Generate Phase 2 semantic feature artifacts."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.prepare_data import ROOT, KEY, load_prepared
from src.phase2_preprocessing import preprocess_phase2
from src.semantic_encoder import E5Encoder
from src.embedding_cache import EmbeddingCache
from src.semantic_features import (
    MODEL_NAME,
    EMBEDDING_DIM,
    MAX_LENGTH,
    PREFIX,
    FEATURE_DIMENSIONS,
    build_semantic_features,
)


CONFIG_PATH = ROOT / "configs" / "phase2.json"

OUTPUT_DIR = ROOT / "artifacts" / "phase2" / "features"

FIELDS = {
    "question": "cleaned_question",
    "citation": "cleaned_citation",
    "context": "cleaned_context",
}

EXPECTED_ROWS = {
    "train": 3996,
    "val": 961,
    "dev": 282,
}


def load_config():
    config = json.loads(
        CONFIG_PATH.read_text(encoding="utf-8")
    )

    settings = config["semantic_encoder"]

    expected = {
        "model": MODEL_NAME,
        "embedding_dim": EMBEDDING_DIM,
        "max_length": MAX_LENGTH,
        "prefix": PREFIX,
        "pooling": "mean",
        "normalize_embeddings": True,
        "frozen": True,
        "dtype": "float32",
    }

    for key, value in expected.items():
        if settings[key] != value:
            raise ValueError(
                f"Configuration mismatch: {key}"
            )

    if config["feature_dimensions"] != FEATURE_DIMENSIONS:
        raise ValueError("Feature dimension mismatch")

    return config


def extract_partition(
    raw,
    split,
    variant,
    encoder,
    cache,
    feature_sets,
    output_dir,
):
    """Extract embeddings and save aligned feature matrices."""

    if raw[KEY].isna().any().any():
        raise ValueError("Missing row identifiers")

    if raw.duplicated(KEY).any():
        raise ValueError("Duplicate row identifiers")

    processed = preprocess_phase2(raw, variant)

    pd.testing.assert_frame_equal(
        raw, processed[raw.columns]
    )

    embeddings = {}
    field_audits = {}

    for field, column in FIELDS.items():
        print(f"\nEncoding {split}/{variant}/{field}")

        vectors, audit = cache.get_or_encode(
            encoder,
            processed[column].tolist(),
            variant,
            field,
            allow_empty=(field == "context"),
        )

        embeddings[field] = vectors
        field_audits[field] = audit

    destination = Path(output_dir) / variant / split
    destination.mkdir(parents=True, exist_ok=True)

    # Preserve exact matrix row order.
    row_ids = raw[KEY].reset_index(drop=True).copy()
    row_ids.insert(0, "row_index", np.arange(len(raw)))

    row_ids.to_csv(
        destination / "row_ids.csv",
        index=False,
    )

    feature_audits = {}

    for feature_set in feature_sets:
        X = build_semantic_features(
            embeddings["question"],
            embeddings["citation"],
            embeddings["context"],
            feature_set=feature_set,
        )

        expected_shape = (
            len(raw),
            FEATURE_DIMENSIONS[feature_set],
        )

        if X.shape != expected_shape:
            raise ValueError("Unexpected feature shape")

        if not np.isfinite(X).all():
            raise ValueError("Non-finite features")

        path = destination / f"{feature_set}.npy"

        np.save(path, X)

        feature_audits[feature_set] = {
            "shape": list(X.shape),
            "dtype": str(X.dtype),
            "finite": True,
            "size_bytes": int(X.nbytes),
        }

        print(f"Saved {path}: {X.shape}")

    audit = {
        "split": split,
        "variant": variant,
        "rows": len(raw),
        "row_identifiers": list(KEY),
        "raw_columns_preserved": True,
        "duplicate_keys": 0,
        "embedding_fields": field_audits,
        "feature_sets": feature_audits,
    }

    (destination / "audit.json").write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    return audit


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "val", "dev"],
    )

    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["P0", "P1"],
    )

    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--limit", type=int)

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    config = load_config()
    settings = config["semantic_encoder"]

    import torch

    seed = config["seed"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    encoder = E5Encoder(
        revision=settings["revision"],
        device=args.device,
        batch_size=(
            args.batch_size
            if args.batch_size is not None
            else settings["batch_size"]
        ),
    )

    cache = EmbeddingCache(
        ROOT / config["cache_directory"]
    )

    output_dir = OUTPUT_DIR

    # Keep smoke-test artifacts separate from full results.
    if args.limit is not None:
        output_dir = (
            ROOT / "artifacts" / "phase2"
            / "smoke_test" / f"limit_{args.limit}"
        )

    splits = args.splits or config["splits"]
    variants = (
        args.variants or config["preprocessing_variants"]
    )

    for split in splits:
        raw = load_prepared(split)

        if len(raw) != EXPECTED_ROWS[split]:
            raise ValueError(
                f"Unexpected dataset size for {split}"
            )

        if args.limit is not None:
            raw = raw.head(args.limit).copy()

        for variant in variants:
            extract_partition(
                raw=raw,
                split=split,
                variant=variant,
                encoder=encoder,
                cache=cache,
                feature_sets=(
                    config["required_experiments"][variant]
                ),
                output_dir=output_dir,
            )

    print("\nSemantic feature extraction completed.")


if __name__ == "__main__":
    main()
