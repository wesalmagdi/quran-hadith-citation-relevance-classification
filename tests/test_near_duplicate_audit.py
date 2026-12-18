"""Tests for character-level near-duplicate auditing."""

import numpy as np
import pytest

from src import near_duplicate_audit as audit


BASE = (
    "The citation provides evidence for the question "
    "and its surrounding context. "
) * 15

SIMILAR = BASE + "Additional detail."

UNRELATED = "xyz xyz xyz xyz xyz"


def run_pairs(
    texts,
    folds=None,
    labels=None,
    questions=None,
    mode="full_input",
):
    n = len(texts)

    return audit.find_pairs(
        texts,
        np.asarray(folds if folds is not None else [1] * n),
        np.asarray(labels if labels is not None else [0] * n),
        np.asarray(
            questions if questions is not None
            else ["Q1"] * n
        ),
        mode,
    )


def test_detect_similar_nonidentical_text():
    result = run_pairs([BASE, SIMILAR])

    assert len(result) == 1
    assert result.iloc[0]["similarity"] >= 0.90


def test_exclude_exact_duplicates():
    result = run_pairs([BASE, BASE])

    assert result.empty


def test_exclude_unrelated_text():
    result = run_pairs([BASE, UNRELATED])

    assert result.empty


def test_no_self_comparisons():
    result = run_pairs([BASE, SIMILAR])

    assert (result["row_a"] != result["row_b"]).all()


def test_no_reversed_duplicate_pairs():
    result = run_pairs([BASE, SIMILAR])

    assert len(result) == 1
    assert (result["row_a"] < result["row_b"]).all()


def test_cross_fold_detection():
    result = run_pairs(
        [BASE, SIMILAR],
        folds=[1, 2],
    )

    assert bool(result.iloc[0]["cross_fold"])


def test_same_fold_detection():
    result = run_pairs(
        [BASE, SIMILAR],
        folds=[1, 1],
    )

    assert not bool(result.iloc[0]["cross_fold"])


def test_different_label_detection():
    result = run_pairs(
        [BASE, SIMILAR],
        labels=[0, 1],
    )

    assert bool(result.iloc[0]["different_labels"])


def test_same_label_detection():
    result = run_pairs(
        [BASE, SIMILAR],
        labels=[1, 1],
    )

    assert not bool(result.iloc[0]["different_labels"])


def test_different_question_detection():
    result = run_pairs(
        [BASE, SIMILAR],
        questions=["Q1", "Q2"],
    )

    assert not bool(result.iloc[0]["same_question"])


def test_question_mode_ignores_labels():
    result = run_pairs(
        [BASE, SIMILAR],
        labels=[0, 1],
        mode="question",
    )

    assert result["different_labels"].isna().all()


def test_similarity_bounds():
    result = run_pairs([BASE, SIMILAR])

    assert result["similarity"].between(0.90, 1.0).all()


def test_batch_boundary(monkeypatch):
    monkeypatch.setattr(audit, "BATCH_SIZE", 1)

    result = run_pairs([BASE, UNRELATED, SIMILAR])

    assert len(result) == 1
    assert result.iloc[0]["row_a"] == 0
    assert result.iloc[0]["row_b"] == 2


def test_empty_result_preserves_columns():
    result = run_pairs([BASE, BASE])

    assert result.empty
    assert list(result.columns) == [
        "row_a",
        "row_b",
        "similarity",
        "cross_fold",
        "same_question",
        "different_labels",
    ]
