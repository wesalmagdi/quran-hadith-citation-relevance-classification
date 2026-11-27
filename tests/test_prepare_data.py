"""Tests for src/prepare_data.py (Member 1). Run from the repository root: python -m pytest"""

import pandas as pd
import pytest

from src import prepare_data as pdp


# --------------------------------------------------------------------------- synthetic unit tests


def test_map_label():
    assert pdp.map_label("0") == 0
    assert pdp.map_label("1") == 1
    assert pdp.map_label("2") == 1  # legacy label
    assert pdp.map_label(" 1.0 ") == 1
    with pytest.raises(ValueError):
        pdp.map_label("")
    with pytest.raises(ValueError):
        pdp.map_label("3")


def test_extract_context_excludes_span_and_trims():
    answer = "0123456789ABCDEFGHIJ"
    before, after = pdp.extract_context(answer, 10, 15, before=4, after=3)
    assert before == "6789"
    assert after == "FGH"
    # trimmed at both document boundaries
    before, after = pdp.extract_context(answer, 2, 18, before=300, after=300)
    assert before == "01"
    assert after == "IJ"


def test_extract_context_rejects_bad_offsets():
    for start, end in [(5, 5), (-1, 3), (3, 99)]:
        with pytest.raises(ValueError):
            pdp.extract_context("short text", start, end, 10, 10)


ANNOTATIONS = [
    {"annotation_id": 1, "segments": [{"type": "Ayah", "span_start": 3, "span_end": 9}, {"type": "claimed_source", "span_start": 10, "span_end": 12}]},
    {"annotation_id": 2, "segments": [{"type": "isnad", "span_start": 20, "span_end": 25}, {"type": "matn", "span_start": 26, "span_end": 40}]},
]


def test_find_span_offsets_matches_id_and_type():
    assert pdp.find_span_offsets(ANNOTATIONS, "1", "Ayah") == (3, 9)
    assert pdp.find_span_offsets(ANNOTATIONS, "2", "matn") == (26, 40)


def test_find_span_offsets_fails_loudly():
    with pytest.raises(ValueError):
        pdp.find_span_offsets(ANNOTATIONS, "3", "Ayah")  # no such annotation
    with pytest.raises(ValueError):
        pdp.find_span_offsets(ANNOTATIONS, "1", "matn")  # wrong type


GOOD_ROW = {"question_id": "Q1", "Response_ID": "R1", "Annotation_ID": "1", "span_type": "Ayah", "span_text": "x", "relevance_label": "1"}


def tsv(*rows):
    return pd.DataFrame(list(rows), columns=pdp.TSV_COLUMNS)


def test_audit_tsv_accepts_valid_rows():
    result = pdp.audit_tsv(tsv(GOOD_ROW, {**GOOD_ROW, "Annotation_ID": "2", "span_type": "matn", "relevance_label": "0"}), "ok")
    assert result["rows"] == 2
    assert result["raw_label_counts"] == {"0": 1, "1": 1}


def test_audit_tsv_rejects_duplicate_keys():
    with pytest.raises(ValueError, match="duplicate"):
        pdp.audit_tsv(tsv(GOOD_ROW, GOOD_ROW), "dup")


@pytest.mark.parametrize("text", ["", "   "])
def test_audit_tsv_rejects_blank_citation(text):
    with pytest.raises(ValueError, match="span_text"):
        pdp.audit_tsv(tsv({**GOOD_ROW, "span_text": text}), "blank citation")


@pytest.mark.parametrize("span_type", ["isnad", "claimed_source", "ayah", ""])
def test_audit_tsv_rejects_unexpected_or_blank_span_type(span_type):
    with pytest.raises(ValueError, match="span_type|span types"):
        pdp.audit_tsv(tsv({**GOOD_ROW, "span_type": span_type}), "bad type")


def test_audit_tsv_reserved_withholds_label_distribution():
    result = pdp.audit_tsv(tsv(GOOD_ROW, {**GOOD_ROW, "Annotation_ID": "2", "relevance_label": "0"}), "dev", reserved=True)
    assert "raw_label_counts" not in result
    assert "legacy_label_2_count" not in result
    with pytest.raises(ValueError):  # labels are still validated on the reserved set
        pdp.audit_tsv(tsv({**GOOD_ROW, "relevance_label": "5"}), "dev", reserved=True)


def responses(question="ما حكم الصلاة؟", answer="0123456789ABCDEFGHIJ"):
    return pd.DataFrame([{
        "id": "R1", "question_id": "Q1", "question": question, "generated_answer": answer,
        "annotations": [{"annotation_id": 1, "segments": [{"type": "Ayah", "span_start": 5, "span_end": 10}]}],
    }])


def test_join_accepts_valid_row_and_empty_context():
    joined, stats = pdp.join_and_extract(tsv(GOOD_ROW), responses(answer="ABCDEFGHIJ"), before=300, after=300)
    assert stats["blank_questions"] == 0
    assert joined.loc[0, "context_before"] == "ABCDE"
    assert joined.loc[0, "context_after"] == ""  # empty surrounding context is allowed


@pytest.mark.parametrize("question", ["", "   ", None])
def test_join_rejects_missing_or_blank_question(question):
    with pytest.raises(ValueError, match="question"):
        pdp.join_and_extract(tsv(GOOD_ROW), responses(question=question), before=300, after=300)


def test_join_rejects_unmatched_response():
    with pytest.raises(ValueError, match="no matching"):
        pdp.join_and_extract(tsv({**GOOD_ROW, "Response_ID": "R404"}), responses(), before=300, after=300)


# --------------------------------------------------------------------------- split protection

IDS = {"train": {"Q1", "Q2"}, "val": {"Q3"}, "dev": {"Q4"}}
MANIFEST = {"seed": 7, "validation_size": 0.2}


def test_splits_created_when_missing(tmp_path):
    assert pdp.check_or_write_splits(IDS, MANIFEST, tmp_path) == "created"
    assert pdp.read_split_ids(tmp_path) == IDS
    assert (tmp_path / pdp.MANIFEST_NAME).exists()


def test_splits_verified_and_untouched_when_identical(tmp_path):
    pdp.check_or_write_splits(IDS, MANIFEST, tmp_path)
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    assert pdp.check_or_write_splits(IDS, MANIFEST, tmp_path) == "verified"
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == before


def test_splits_mismatch_raises_and_does_not_overwrite(tmp_path):
    pdp.check_or_write_splits(IDS, MANIFEST, tmp_path)
    changed = {"train": {"Q1"}, "val": {"Q2", "Q3"}, "dev": {"Q4"}}
    with pytest.raises(ValueError, match="differs"):
        pdp.check_or_write_splits(changed, MANIFEST, tmp_path)
    assert pdp.read_split_ids(tmp_path) == IDS  # committed split left intact


def test_splits_manifest_setting_change_raises(tmp_path):
    pdp.check_or_write_splits(IDS, MANIFEST, tmp_path)
    with pytest.raises(ValueError, match="seed"):
        pdp.check_or_write_splits(IDS, {"seed": 8, "validation_size": 0.2}, tmp_path)


def test_splits_rewrite_flag_overwrites_on_purpose(tmp_path):
    pdp.check_or_write_splits(IDS, MANIFEST, tmp_path)
    changed = {"train": {"Q1"}, "val": {"Q2", "Q3"}, "dev": {"Q4"}}
    assert pdp.check_or_write_splits(changed, MANIFEST, tmp_path, rewrite=True) == "rewritten"
    assert pdp.read_split_ids(tmp_path) == changed


def test_incomplete_split_files_raise(tmp_path):
    (tmp_path / "train_question_ids.txt").write_text("Q1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        pdp.read_split_ids(tmp_path)


def test_make_splits_is_disjoint_and_deterministic():
    rows = []
    for q in range(20):
        for a in range(3):
            rows.append({"question_id": f"Q{q:02d}", "Response_ID": f"R{q:02d}", "Annotation_ID": str(a + 1), "label": (q + a) % 2})
    train = pd.DataFrame(rows)
    dev = pd.DataFrame([{"question_id": "Q00", "Response_ID": "R99", "Annotation_ID": "1", "label": 1},
                        {"question_id": "Q99", "Response_ID": "R98", "Annotation_ID": "1", "label": 0}])

    combined, info, ids = pdp.make_splits(train, dev, seed=7, val_size=0.2)
    assert info["shared_train_dev_questions"] == 1  # Q00 is excluded from training
    assert "Q00" not in ids["train"] | ids["val"]
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["dev"]) and not (ids["val"] & ids["dev"])

    again, _, ids_again = pdp.make_splits(train.sample(frac=1, random_state=1), dev, seed=7, val_size=0.2)
    assert ids_again == ids  # input order does not change the split


# --------------------------------------------------------------------------- real-data tests (skipped until prepare_data.py has run)


needs_prepared = pytest.mark.skipif(not pdp.PREPARED_PATH.exists(), reason="run python src/prepare_data.py first")


@needs_prepared
def test_prepared_keys_unique_and_labels_binary():
    df = pdp.load_prepared()
    assert not df.duplicated(pdp.KEY + ["split"]).any()
    assert set(df["label"]) <= {0, 1}
    assert set(df["split"]) == {"train", "val", "dev"}


@needs_prepared
def test_prepared_offsets_valid_and_context_excludes_span():
    df = pdp.load_prepared()
    for row in df.itertuples(index=False):
        answer = row.generated_answer
        assert 0 <= row.span_start < row.span_end <= len(answer)
        assert answer[:row.span_start].endswith(row.context_before)
        assert answer[row.span_end:].startswith(row.context_after)
        assert len(row.context_before) <= 300 and len(row.context_after) <= 300


@needs_prepared
def test_prepared_splits_disjoint_by_question():
    df = pdp.load_prepared()
    ids = {s: set(df.loc[df["split"] == s, "question_id"]) for s in ["train", "val", "dev"]}
    assert not (ids["train"] & ids["val"])
    assert not (ids["train"] & ids["dev"])
    assert not (ids["val"] & ids["dev"])
    for s in ["train", "val"]:
        assert df.loc[df["split"] == s, "label"].nunique() == 2


def test_committed_audit_withholds_dev_labels():
    if not pdp.AUDIT_PATH.exists():
        pytest.skip("run python src/prepare_data.py first")
    import json
    audit = json.loads(pdp.AUDIT_PATH.read_text(encoding="utf-8"))
    dev_parts = [audit["tsv"]["dev"], audit["join_dev"], audit["splits"]["partitions"]["dev"]]
    for part in dev_parts:
        assert not any("label" in key and key != "labels" for key in part), part.keys()


@needs_prepared
def test_split_files_match_prepared_table():
    df = pdp.load_prepared()
    for s in ["train", "val", "dev"]:
        saved = set((pdp.SPLITS_DIR / f"{s}_question_ids.txt").read_text(encoding="utf-8").split())
        assert saved == set(df.loc[df["split"] == s, "question_id"])
