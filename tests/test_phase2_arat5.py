"""Tests for Member 4's AraT5v2 input helpers (no torch needed)."""
import pytest

from src.phase2_arat5 import build_input, load_config, truncate_context


class WordTokenizer:
    """Stand-in tokenizer: one token per whitespace word, plus EOS."""

    def __call__(self, text):
        return {"input_ids": list(range(len(text.split()) + 1))}


TEMPLATE = load_config()["input"]["template"]


def test_template_has_three_fields():
    text = build_input("سؤال", "آية", "سياق", TEMPLATE)
    assert "السؤال: سؤال" in text and "الاستشهاد: آية" in text and "السياق: سياق" in text


def test_short_input_is_unchanged():
    text, cut = truncate_context("س", "ا", "ب ج", TEMPLATE, WordTokenizer(), 50)
    assert cut == "none" and text == build_input("س", "ا", "ب ج", TEMPLATE)


def test_only_context_is_cut_and_middle_is_kept():
    context = " ".join(f"w{i}" for i in range(40))
    text, cut = truncate_context("q1 q2", "c1 c2", context, TEMPLATE, WordTokenizer(), 20)
    assert cut == "context"
    assert "q1 q2" in text and "c1 c2" in text
    assert len(text.split()) + 1 <= 20
    assert "w20" in text and "w0" not in text and "w39" not in text


def test_very_long_citation_is_cut_at_the_end_last():
    citation = " ".join(f"c{i}" for i in range(40))
    text, cut = truncate_context("q1 q2", citation, "x y", TEMPLATE, WordTokenizer(), 20)
    assert cut == "citation"
    assert "q1 q2" in text and "c0" in text and "c39" not in text and "x y" not in text
    assert len(text.split()) + 1 <= 20


def test_too_long_question_raises():
    with pytest.raises(ValueError):
        truncate_context("q " * 30, "c", "x", TEMPLATE, WordTokenizer(), 10)
