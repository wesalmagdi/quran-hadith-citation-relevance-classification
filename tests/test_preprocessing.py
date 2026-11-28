"""Unit tests for shared Arabic preprocessing."""

import pytest
import unicodedata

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

