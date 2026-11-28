"""Unit tests for shared Arabic preprocessing."""

import pytest
import unicodedata

import pandas as pd
from src.preprocessing import preprocess_dataframe


from src.preprocessing import (
    clean_arabic,
    tokenize_arabic
)

def test_remove_diacritics():

    assert clean_arabic(
        "الصَّلَاةُ"
    ) == "الصلاة"

    assert clean_arabic(
        "كِتَابٌ"
    ) == "كتاب"

    assert clean_arabic(
        "حَالَاتٍ"
    ) == "حالات"


def test_remove_tatweel():

    assert clean_arabic(
        "الــصــلاة"
    ) == "الصلاة"


def test_unicode_nfc():

    decomposed = "ا\u0654حمد"

    assert clean_arabic(
        decomposed
    ) == "أحمد"

    assert unicodedata.is_normalized(
        "NFC",
        clean_arabic(decomposed)
    )

def test_preserve_hamza():

    text = "أحمد إبراهيم آدم مسؤول"

    assert clean_arabic(text) == text

def test_alef_normalization():

    text = "أ إ آ ٱ"

    assert clean_arabic(text) == text

    assert clean_arabic(
        text,
        normalize_alef=True
    ) == "ا ا ا ا"


def test_preserve_negation():

    text = "لا لم لن ليس ما"

    assert clean_arabic(text) == text


def test_preserve_numbers():

    text = "٣ حالات في سنة 2026"

    assert clean_arabic(text) == text

def test_remove_quranic_marks():

    assert clean_arabic(
        "الْهَوَىٰ ۚ"
    ) == "الهوى"


def test_structural_markers():

    assert clean_arabic(
        "الصلاة۝الزكاة"
    ) == "الصلاة الزكاة"

    assert clean_arabic(
        "الصلاة۞الزكاة"
    ) == "الصلاة الزكاة"

def test_encoded_line_breaks():

    assert clean_arabic(
        "الصلاة_x000D_الزكاة"
    ) == "الصلاة الزكاة"

    assert clean_arabic(
        "الصلاة_x000A_الزكاة"
    ) == "الصلاة الزكاة"


def test_direction_marks():

    assert clean_arabic(
        "\u200fالصلاة"
    ) == "الصلاة"


def test_whitespace():

    assert clean_arabic(
        "  ما  \n حكم\tالصلاة؟  "
    ) == "ما حكم الصلاة؟"

def test_empty_input():

    assert clean_arabic("") == ""

    assert clean_arabic("   ") == ""


def test_invalid_input():

    with pytest.raises(TypeError):
        clean_arabic(None)

    with pytest.raises(TypeError):
        clean_arabic(123)

@pytest.mark.parametrize(
    "text",
    [
        "الصَّلَاةُ",
        "الــصــلاة",
        "أَحْمَد",
        "الصلاة۝الزكاة",
        "الصلاة_x000D_الزكاة",
        "لا يجوز في ٣ حالات",
        "",
        "   "
    ]
)
@pytest.mark.parametrize(
    "normalize_alef",
    [False, True]
)
def test_idempotence(text, normalize_alef):

    once = clean_arabic(
        text,
        normalize_alef=normalize_alef
    )

    twice = clean_arabic(
        once,
        normalize_alef=normalize_alef
    )

    assert once == twice

def test_tokenization_basic():

    assert tokenize_arabic(
        "ما حكم الصلاة؟"
    ) == ["ما", "حكم", "الصلاة"]


def test_tokenization_punctuation():

    assert tokenize_arabic(
        "الصلاة،الزكاة،الصيام"
    ) == ["الصلاة", "الزكاة", "الصيام"]


def test_tokenization_short_words():

    assert tokenize_arabic(
        "و ف لا لم لن ليس"
    ) == ["و", "ف", "لا", "لم", "لن", "ليس"]


def test_tokenization_numbers():

    assert tokenize_arabic(
        "٣ حالات في 2026"
    ) == ["٣", "حالات", "في", "2026"]


def test_tokenization_combining_marks():

    assert tokenize_arabic(
        "ب\u0654يت"
    ) == ["ب\u0654يت"]


def test_tokenization_empty():

    assert tokenize_arabic("") == []

    assert tokenize_arabic("   ") == []


def test_tokenization_invalid_input():

    with pytest.raises(TypeError):
        tokenize_arabic(None)

@pytest.mark.parametrize(
    "marker",
    [
        "<aya_start>",
        "<aya_end>",
        "<hadith_start>",
        "<hadith_end>",
        "<0x0A>"
    ]
)
def test_remove_annotation_markers(marker):

    assert clean_arabic(
        f"الصلاة{marker}الزكاة"
    ) == "الصلاة الزكاة"


def test_annotation_case_insensitive():

    assert clean_arabic(
        "الصلاة<AYA_START>الزكاة"
    ) == "الصلاة الزكاة"


def test_preserve_unknown_markers():

    assert clean_arabic(
        "الصلاة<unknown>الزكاة"
    ) == "الصلاة<unknown>الزكاة"


def test_annotation_idempotence():

    text = "الصلاة<aya_start><aya_end>الزكاة"

    cleaned = clean_arabic(text)

    assert clean_arabic(cleaned) == cleaned


@pytest.fixture
def sample_dataframe():

    return pd.DataFrame({
        "question": [
            "مَا حُكْمُ الصَّلَاةِ؟",
            "هل تجوز الزكاة؟"
        ],
        "span_text": [
            "أَقِيمُوا الصَّلَاةَ",
            "وَآتُوا الزَّكَاةَ"
        ],
        "context": [
            "قال الله تعالى: <aya_start><aya_end>",
            ""
        ],
        "question_id": ["Q001", "Q002"],
        "Response_ID": ["R001", "R002"],
        "Annotation_ID": ["A001", "A002"],
        "span_start": [10, 20],
        "span_end": [30, 40],
        "label": [1, 0],
        "split": ["train", "train"]
    }, index=[10, 20])



def test_dataframe_cleaned_columns(sample_dataframe):

    result = preprocess_dataframe(sample_dataframe)

    assert result["cleaned_question"].tolist() == [
        "ما حكم الصلاة؟",
        "هل تجوز الزكاة؟"
    ]

    assert result["cleaned_citation"].tolist() == [
        "أقيموا الصلاة",
        "وآتوا الزكاة"
    ]

    assert result["cleaned_context"].tolist() == [
        "قال الله تعالى:",
        ""
    ]

def test_dataframe_preserves_original(sample_dataframe):

    original = sample_dataframe.copy(deep=True)

    result = preprocess_dataframe(sample_dataframe)

    pd.testing.assert_frame_equal(
        sample_dataframe,
        original
    )

    pd.testing.assert_frame_equal(
        result[original.columns],
        original
    )

    assert result is not sample_dataframe




def test_dataframe_shape_and_index(sample_dataframe):

    result = preprocess_dataframe(sample_dataframe)

    assert len(result) == len(sample_dataframe)

    assert result.shape[1] == (
        sample_dataframe.shape[1] + 3
    )

    pd.testing.assert_index_equal(
        result.index,
        sample_dataframe.index
    )


def test_dataframe_alef_normalization(sample_dataframe):

    result = preprocess_dataframe(
        sample_dataframe,
        normalize_alef=True
    )

    assert result["cleaned_citation"].tolist() == [
        "اقيموا الصلاة",
        "واتوا الزكاة"
    ]


def test_dataframe_allows_empty_context(sample_dataframe):

    result = preprocess_dataframe(sample_dataframe)

    assert result.loc[20, "cleaned_context"] == ""

@pytest.mark.parametrize(
    "column",
    ["question", "span_text"]
)
def test_dataframe_rejects_empty_required_text(
    sample_dataframe,
    column
):

    sample_dataframe.loc[10, column] = "َــ "

    with pytest.raises(ValueError):

        preprocess_dataframe(sample_dataframe)



@pytest.mark.parametrize(
    "column",
    ["question", "span_text", "context"]
)
def test_dataframe_missing_columns(
    sample_dataframe,
    column
):

    incomplete = sample_dataframe.drop(
        columns=[column]
    )

    with pytest.raises(ValueError):

        preprocess_dataframe(incomplete)



def test_dataframe_invalid_input():

    with pytest.raises(TypeError):

        preprocess_dataframe("الصلاة")

@pytest.mark.parametrize(
    "column",
    ["question", "span_text", "context"]
)
def test_dataframe_missing_text(
    sample_dataframe,
    column
):

    sample_dataframe.loc[10, column] = None

    with pytest.raises(TypeError):

        preprocess_dataframe(sample_dataframe)



def test_dataframe_idempotence(sample_dataframe):

    first = preprocess_dataframe(sample_dataframe)

    second = preprocess_dataframe(first)

    pd.testing.assert_frame_equal(
        first,
        second
    )

