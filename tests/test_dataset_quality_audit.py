"""Tests for diagnostic dataset quality auditing."""

import pandas as pd
import pytest

from src import dataset_quality_audit as audit


@pytest.fixture
def records():
    return pd.DataFrame({
        "question_id": ["Q1", "Q1", "Q2", "Q3"],
        "cleaned_question": ["q1", "q1", "q2", "q3"],
        "cleaned_citation": ["c1", "c1", "c1", "c2"],
        "cleaned_context": ["a", "b", "c", "d"],
        "label": [1, 0, 1, 0],
        "validation_fold": [1, 1, 2, 3],
    })


@pytest.fixture(autouse=True)
def temporary_output(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, "OUTPUT", tmp_path)


def test_no_full_input_duplicates(records):
    result = audit.audit_duplicates(
        records, audit.TEXT_FIELDS, "P1", "full_input"
    )

    assert result["duplicate_groups"] == 0
    assert result["conflicting_groups"] == 0
    assert result["cross_fold_duplicate_groups"] == 0


def test_question_citation_duplicates(records):
    result = audit.audit_duplicates(
        records,
        audit.TEXT_FIELDS[:2],
        "P1",
        "question_citation",
    )

    assert result["duplicate_groups"] == 1
    assert result["rows_in_duplicate_groups"] == 2
    assert result["redundant_rows"] == 1


def test_conflicting_labels(records):
    result = audit.audit_duplicates(
        records,
        audit.TEXT_FIELDS[:2],
        "P1",
        "question_citation",
    )

    assert result["conflicting_groups"] == 1
    assert result["rows_in_conflicting_groups"] == 2


def test_citation_reuse_across_folds(records):
    result = audit.audit_duplicates(
        records,
        ["cleaned_citation"],
        "P1",
        "citation_only",
    )

    assert result["duplicate_groups"] == 1
    assert result["rows_in_duplicate_groups"] == 3
    assert result["redundant_rows"] == 2
    assert result["cross_fold_duplicate_groups"] == 1
    assert result["rows_in_cross_fold_groups"] == 3


def test_same_question_remains_within_fold(records):
    result = audit.audit_duplicates(
        records,
        audit.TEXT_FIELDS[:2],
        "P1",
        "question_citation",
    )

    assert result["cross_fold_duplicate_groups"] == 0


def test_same_label_duplicates_are_not_conflicts(records):
    records.loc[1, "label"] = 1

    result = audit.audit_duplicates(
        records,
        audit.TEXT_FIELDS[:2],
        "P1",
        "question_citation",
    )

    assert result["duplicate_groups"] == 1
    assert result["conflicting_groups"] == 0


def test_input_is_not_modified(records):
    original = records.copy(deep=True)

    audit.audit_duplicates(
        records,
        audit.TEXT_FIELDS,
        "P1",
        "full_input",
    )

    pd.testing.assert_frame_equal(records, original)


def test_detailed_reports_created(records, tmp_path):
    audit.audit_duplicates(
        records,
        audit.TEXT_FIELDS[:2],
        "P1",
        "question_citation",
    )

    duplicates = pd.read_csv(
        tmp_path / "P1_question_citation_duplicates.csv"
    )

    conflicts = pd.read_csv(
        tmp_path / "P1_question_citation_conflicts.csv"
    )

    assert len(duplicates) == 1
    assert len(conflicts) == 1
    assert duplicates.iloc[0]["records"] == 2


@pytest.fixture
def mock_pool(monkeypatch, tmp_path):
    rows = []

    for i in range(4):
        row = {
            key: f"{key}_{i}"
            for key in audit.KEY
        }

        row["question_id"] = ["Q1", "Q1", "Q2", "Q3"][i]
        row["label"] = [1, 0, 1, 0][i]
        rows.append(row)

    pool = pd.DataFrame(rows)

    folds = pool[audit.KEY].copy()
    folds["validation_fold"] = [1, 1, 2, 3]

    path = tmp_path / "results/mlp_baseline"
    path.mkdir(parents=True)

    fold_path = path / "grouped_folds.csv"
    folds.to_csv(fold_path, index=False)

    calls = []

    def fake_load_prepared(split):
        calls.append(split)

        if split == "train":
            return pool.iloc[:2].copy()

        if split == "val":
            return pool.iloc[2:].copy()

        raise AssertionError("Unexpected split")

    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(
        audit, "load_prepared", fake_load_prepared
    )

    return pool, folds, fold_path, calls


def test_pool_alignment(mock_pool):
    pool, folds, path, calls = mock_pool

    result = audit.load_pool()

    assert len(result) == 4
    assert result["validation_fold"].tolist() == [1, 1, 2, 3]
    assert result["label"].tolist() == pool["label"].tolist()
    assert calls == ["train", "val"]


def test_pool_alignment_with_reordered_manifest(mock_pool):
    pool, folds, path, calls = mock_pool

    folds.iloc[::-1].to_csv(path, index=False)

    result = audit.load_pool()

    assert result["validation_fold"].tolist() == [1, 1, 2, 3]


def test_reject_question_split_across_folds(mock_pool):
    pool, folds, path, calls = mock_pool

    folds.loc[1, "validation_fold"] = 2
    folds.to_csv(path, index=False)

    with pytest.raises(AssertionError):
        audit.load_pool()


def test_reject_missing_fold_assignment(mock_pool):
    pool, folds, path, calls = mock_pool

    folds.loc[0, audit.KEY[-1]] = "unknown"
    folds.to_csv(path, index=False)

    with pytest.raises(AssertionError):
        audit.load_pool()
