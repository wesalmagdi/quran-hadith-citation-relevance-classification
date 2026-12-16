"""Tests for Phase 2 Arabic preprocessing."""

import pandas as pd
import pytest
import unicodedata

from src.preprocessing import preprocess_dataframe
from src.phase2_preprocessing import (
    clean_arabic_p1,
    preprocess_phase2,
)


def make_row(
    answer="قَبْل TARGET بَعْد",
    left=0,
    right=None,
):
    start = answer.index("TARGET")
    end = start + len("TARGET")

    if right is None:
        right = len(answer)

    before = answer[left:start]
    after = answer[end:right]

    return pd.DataFrame({
        "question": ["مَا الحُكْمُ؟"],
        "span_text": ["إِنَّمَا الْأَعْمَالُ"],
        "generated_answer": [answer],
        "span_start": [start],
        "span_end": [end],
        "context_before": [before],
        "context_after": [after],
        "context": [f"{before} {after}".strip()],
        "label": [1],
    })


# String cleaning tests

@pytest.mark.parametrize("text", [
    "عَلِمَ",
    "عُلِمَ",
    "عِلْم",
    "لَا يُؤْمِنُ",
    "إِنَّمَا الْأَعْمَالُ",
    "الرَّحْمَٰنِ",
    "ب\u0656",
])
def test_preserve_linguistic_marks(text):
    assert clean_arabic_p1(text) == (
        unicodedata.normalize("NFC", text)
    )


def test_preserve_word_distinctions():
    assert clean_arabic_p1("عَلِمَ") != (
        clean_arabic_p1("عُلِمَ")
    )


def test_preserve_arabic_letters():
    text = "أ إ آ ٱ ة ي ى ؤ ئ"
    assert clean_arabic_p1(text) == text


def test_remove_tatweel():
    assert clean_arabic_p1("ســلام") == "سلام"


def test_remove_direction_marks():
    assert clean_arabic_p1(
        "\u061cسلام\u200e\u200f"
    ) == "سلام"


def test_replace_structural_marks():
    assert clean_arabic_p1(
        "أول\u06ddثان\u06deثالث\u2b50رابع"
    ) == "أول ثان ثالث رابع"


def test_remove_annotations():
    assert clean_arabic_p1(
        "<aya_start>نَصّ<aya_end>"
    ) == "نَصّ"


def test_remove_encoded_line_breaks():
    assert clean_arabic_p1(
        "أول_x000D_ثان_x000A_ثالث"
    ) == "أول ثان ثالث"


def test_preserve_punctuation_and_numbers():
    text = "هل يجوز؟ لا، في ٣ حالات."
    assert clean_arabic_p1(text) == text


def test_normalize_whitespace():
    assert clean_arabic_p1(
        "  أول \n\t ثان  "
    ) == "أول ثان"


def test_unicode_normalization():
    assert clean_arabic_p1("ا\u0654") == "أ"


def test_empty_string():
    assert clean_arabic_p1("") == ""


@pytest.mark.parametrize("value", [
    None, 123, float("nan")
])
def test_invalid_text(value):
    with pytest.raises(TypeError):
        clean_arabic_p1(value)


def test_idempotence():
    text = "<aya_start> الرَّحْمَـٰنِ "
    cleaned = clean_arabic_p1(text)
    assert clean_arabic_p1(cleaned) == cleaned


# DataFrame integration tests

def test_p0_matches_original():
    raw = make_row()

    pd.testing.assert_frame_equal(
        preprocess_phase2(raw, variant="P0"),
        preprocess_dataframe(
            raw, normalize_alef=False
        ),
    )


@pytest.mark.parametrize("variant", ["P0", "P1"])
def test_preserve_raw_data(variant):
    raw = make_row()
    original = raw.copy(deep=True)

    result = preprocess_phase2(raw, variant)

    pd.testing.assert_frame_equal(raw, original)
    pd.testing.assert_frame_equal(
        original, result[original.columns]
    )


def test_p1_preserves_context_marks():
    result = preprocess_phase2(make_row(), "P1")

    assert result.loc[0, "cleaned_context"] == (
        "قَبْل بَعْد"
    )


@pytest.mark.parametrize("marker", [
    "<aya_start>",
    "<aya_end>",
    "<hadith_start>",
    "<hadith_end>",
    "<0x0A>",
])
def test_partial_context_tags(marker):
    answer = (
        f"مقدمة {marker}قَبْل TARGET "
        f"بَعْد {marker} خاتمة"
    )

    first = answer.index(marker)
    last = answer.rindex(marker)

    for cut in range(1, len(marker)):
        raw = make_row(
            answer,
            left=first + cut,
            right=last + cut,
        )

        result = preprocess_phase2(raw, "P1")

        assert result.loc[0, "cleaned_context"] == (
            "قَبْل بَعْد"
        )


def test_preserve_repeated_citation_elsewhere():
    raw = make_row("نَصّ TARGET نَصّ")

    result = preprocess_phase2(raw, "P1")

    assert result.loc[0, "cleaned_context"] == (
        "نَصّ نَصّ"
    )


def test_empty_context_allowed():
    result = preprocess_phase2(
        make_row("TARGET"), "P1"
    )

    assert result.loc[0, "cleaned_context"] == ""


@pytest.mark.parametrize("column", [
    "question", "span_text"
])
def test_empty_required_text_rejected(column):
    raw = make_row()
    raw.loc[0, column] = " "

    with pytest.raises(ValueError):
        preprocess_phase2(raw, "P1")


def test_missing_source_metadata():
    raw = make_row().drop(columns=["span_start"])

    with pytest.raises(ValueError):
        preprocess_phase2(raw, "P1")


def test_invalid_offsets():
    raw = make_row()
    raw.loc[0, "span_start"] = -1

    with pytest.raises(ValueError):
        preprocess_phase2(raw, "P1")


def test_invalid_variant():
    with pytest.raises(ValueError):
        preprocess_phase2(make_row(), "P2")


def test_dataframe_idempotence():
    first = preprocess_phase2(make_row(), "P1")
    second = preprocess_phase2(first, "P1")

    pd.testing.assert_frame_equal(first, second)
