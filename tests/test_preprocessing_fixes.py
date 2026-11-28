"""Regression tests for the preprocessing issues found during PR review."""

import pandas as pd
import pytest

from src.preprocessing import clean_arabic, preprocess_dataframe


def prepared_context(answer, start, end, left, right):
    """Make the same raw context fields as Member 1's prepared loader."""
    before = answer[left:start]
    after = answer[end:right]
    return pd.DataFrame({
        "question": ["ما الحكم؟"],
        "span_text": ["الاقتباس المصحح"],
        "generated_answer": [answer],
        "span_start": [start],
        "span_end": [end],
        "context_before": [before],
        "context_after": [after],
        "context": [f"{before} {after}".strip()],
        "label": [1],
    })


def test_remove_subscript_alef_without_removing_hamza_or_negation():
    assert clean_arabic("لا سيئة\u0656 في ٣ أمثلة") == "لا سيئة في ٣ أمثلة"
    assert clean_arabic("ب\u0654يت") == "ب\u0654يت"


@pytest.mark.parametrize("marker", [
    "<aya_start>", "<aya_end>", "<hadith_start>",
    "<hadith_end>", "<0x0A>",
])
def test_remove_every_boundary_cut_of_known_context_markers(marker):
    answer = f"مقدمة {marker}شرح قبل TARGET شرح بعد {marker} خاتمة"
    start = answer.index("TARGET")
    end = start + len("TARGET")
    first = answer.index(marker)
    last = answer.rindex(marker)

    for cut in range(1, len(marker)):
        original = prepared_context(
            answer, start, end, first + cut, last + cut
        )
        cleaned = preprocess_dataframe(original)

        assert cleaned.loc[0, "cleaned_context"] == "شرح قبل شرح بعد"
        assert "TARGET" not in cleaned.loc[0, "cleaned_context"]
        assert cleaned.loc[0, "span_text"] == "الاقتباس المصحح"
        pd.testing.assert_frame_equal(original, cleaned[original.columns])
        pd.testing.assert_frame_equal(cleaned, preprocess_dataframe(cleaned))


def test_context_cleanup_preserves_real_words_and_unknown_tags():
    answer = "start> لا نغير <unknown> قبل TARGET بعد <aya_st"
    start = answer.index("TARGET")
    end = start + len("TARGET")
    original = prepared_context(answer, start, end, 0, len(answer))

    # Neither 'start>' nor '<aya_st' is a cut from a complete known tag
    # in the original answer, so guessing and deleting them would be wrong.
    result = preprocess_dataframe(original)
    assert result.loc[0, "cleaned_context"] == (
        "start> لا نغير <unknown> قبل بعد <aya_st"
    )


def test_context_cleanup_rejects_source_offset_mismatch():
    answer = "قبل TARGET بعد"
    start = answer.index("TARGET")
    original = prepared_context(answer, start, start + 6, 0, len(answer))
    original.loc[0, "context_before"] = "نص مختلف"

    with pytest.raises(ValueError, match="context"):
        preprocess_dataframe(original)


def test_context_cleanup_handles_empty_window_at_answer_boundaries():
    original = prepared_context("TARGET", 0, 6, 0, 6)
    assert preprocess_dataframe(original).loc[0, "cleaned_context"] == ""
