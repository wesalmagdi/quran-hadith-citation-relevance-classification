"""Member 4 (Phase 2): helpers for the AraT5v2 relevance classifier.

Kept free of torch/transformers imports so the input and selection logic can be tested
on any machine. Training and scoring live in notebooks/phase2_arat5.ipynb.
"""

import json
import re
import unicodedata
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


def class_weights(labels, mode="none"):
    """Loss weight per class: None for "none"; n / (2 * n_class) for "balanced" (as sklearn)."""
    if mode in (None, "none"):
        return None
    if mode != "balanced":
        raise ValueError(f"unknown class weighting: {mode!r}")
    labels = pd.Series(labels).astype(int)
    counts = labels.value_counts()
    if set(counts.index) != {0, 1}:
        raise ValueError("balanced weights need both classes in the training labels")
    return {label: len(labels) / (2 * int(counts[label])) for label in (0, 1)}


def select_setting(history: pd.DataFrame):
    """Average the per-seed validation results for each (learning_rate, epoch) and pick the best.

    Best = highest mean val macro-F1; ties go to the smaller learning rate, then the earlier epoch.
    Returns (summary table, best row).
    """
    summary = (history.groupby(["learning_rate", "epoch"], as_index=False)
               .agg(seeds=("seed", "nunique"),
                    val_macro_f1_mean=("val_macro_f1", "mean"),
                    val_macro_f1_std=("val_macro_f1", "std"),
                    val_macro_f1_min=("val_macro_f1", "min"),
                    val_official_question_f1_mean=("val_official_question_f1", "mean"),
                    train_macro_f1_mean=("train_macro_f1", "mean"),
                    gap_mean=("gap", "mean")))
    summary["val_macro_f1_std"] = summary["val_macro_f1_std"].fillna(0.0)
    best = summary.sort_values(["val_macro_f1_mean", "learning_rate", "epoch"],
                               ascending=[False, True, True]).iloc[0]
    return summary, best


def strip_formatting(text) -> str:
    """Keep letters and diacritics only (E8c): drops markdown, brackets, punctuation, digits and emoji."""
    kept = "".join(ch if unicodedata.category(ch)[0] in "LM" else " " for ch in str(text))
    return re.sub(r"\s+", " ", kept).strip()


def has_markdown(answers) -> pd.Series:
    """True where the generated answer uses markdown or Quran brackets (a style marker, never a model input)."""
    return pd.Series(answers).str.contains(r"\*\*|###|﴿", regex=True)


def format_balanced_weights(labels, markdown) -> list:
    """Row weights giving the four label x format groups the same total weight (mean weight 1)."""
    groups = pd.Series([(int(y), bool(m)) for y, m in zip(labels, markdown, strict=True)])
    counts = groups.value_counts()
    if len(counts) != 4:
        raise ValueError("need relevant and not-relevant rows both with and without markdown")
    return [len(groups) / (4 * int(counts[group])) for group in groups]
