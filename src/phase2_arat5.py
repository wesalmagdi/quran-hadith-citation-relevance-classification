"""Member 4 (Phase 2): helpers for the AraT5v2 relevance classifier.

Kept free of torch/transformers imports so the input logic can be tested
on any machine. Training and scoring live in notebooks/phase2_arat5.ipynb.
"""

import json
from pathlib import Path

import pandas as pd

from src.phase2_preprocessing import preprocess_phase2
from src.prepare_data import load_prepared

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "phase2_arat5.json"
KEY = ["question_id", "Response_ID", "Annotation_ID"]


def load_config(path=CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_rows(split: str, variant: str = "P1") -> pd.DataFrame:
    """Prepared rows of one split ("train", "val" or "dev") with cleaned text columns."""
    return preprocess_phase2(load_prepared(split), variant=variant)


def build_input(question: str, citation: str, context: str, template: str) -> str:
    """Fill the input template. Empty context stays an empty field."""
    return template.format(question=question, citation=citation, context=context or "")


def truncate_context(question, citation, context, template, tokenizer, max_tokens):
    """Fit the encoded input into max_tokens, cutting the context first.

    The context is "before + after" the citation, so the words nearest the
    citation sit in the middle: we keep a centred window and drop words from
    both outer ends. Only if question + citation alone are still too long
    (a few very long Hadith) the context is emptied and the end of the
    citation is cut. The question is never cut.

    Returns (text, cut) where cut is "none", "context" or "citation".
    Raises if the question alone does not fit.
    """
    def length(cit, ctx):
        return len(tokenizer(build_input(question, cit, ctx, template))["input_ids"])

    def centred(words, n):
        start = (len(words) - n) // 2
        return " ".join(words[start:start + n])

    def largest(words, fits):
        low, high = 0, len(words)
        while low < high:
            middle = (low + high + 1) // 2
            if fits(middle):
                low = middle
            else:
                high = middle - 1
        return low

    if length(citation, context) <= max_tokens:
        return build_input(question, citation, context, template), "none"
    if length(citation, "") <= max_tokens:
        words = (context or "").split()
        n = largest(words, lambda k: length(citation, centred(words, k)) <= max_tokens)
        return build_input(question, citation, centred(words, n), template), "context"
    if length("", "") > max_tokens:
        raise ValueError("the question alone exceeds max_tokens; raise the limit")
    words = citation.split()
    n = largest(words, lambda k: length(" ".join(words[:k]), "") <= max_tokens)
    return build_input(question, " ".join(words[:n]), "", template), "citation"
