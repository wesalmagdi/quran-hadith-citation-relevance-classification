"""Tests for Member 4's AraT5v2 helpers (torch only for the loss test)."""
import pandas as pd
import pytest

from src.phase2_arat5 import (ROOT, build_input, class_weights, format_balanced_weights, has_markdown, load_config,
                              select_setting, strip_formatting, truncate_context)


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


def test_balanced_class_weights_equalise_the_classes():
    labels = [1] * 8 + [0] * 2
    weights = class_weights(labels, "balanced")
    assert weights == {0: 2.5, 1: 0.625}
    assert weights[0] * 2 == pytest.approx(weights[1] * 8)  # both classes carry the same total weight
    assert class_weights(labels, "none") is None
    with pytest.raises(ValueError):
        class_weights([1, 1], "balanced")


def test_selection_uses_the_seed_average_not_one_lucky_seed():
    rows = []
    for seed, f1 in [(7, (0.75, 0.66)), (13, (0.55, 0.67)), (21, (0.56, 0.68))]:
        for epoch, value in zip((1, 2), f1):
            rows.append({"learning_rate": 3e-5, "seed": seed, "epoch": epoch, "val_macro_f1": value,
                         "val_official_question_f1": 0.8, "train_macro_f1": value + 0.01, "gap": 0.01})
    summary, best = select_setting(pd.DataFrame(rows))
    assert int(best.epoch) == 2  # seed 7's epoch 1 alone (0.75) would have won
    assert int(best.seeds) == 3
    assert summary.loc[summary.epoch == 1, "val_macro_f1_std"].iloc[0] > 0


def test_selection_ties_go_to_smaller_lr_then_earlier_epoch():
    rows = [{"learning_rate": lr, "seed": 7, "epoch": ep, "val_macro_f1": 0.7,
             "val_official_question_f1": 0.8, "train_macro_f1": 0.7, "gap": 0.0}
            for lr in (5e-5, 3e-5) for ep in (2, 1)]
    _, best = select_setting(pd.DataFrame(rows))
    assert (best.learning_rate, int(best.epoch)) == (3e-5, 1)


def test_e8b_config_differs_from_e8_only_where_intended():
    e8 = load_config()
    e8b = load_config(ROOT / "configs" / "phase2_arat5_e8b.json")
    assert e8b["seeds"] == [7, 13, 21] and e8b["training"]["class_weighting"] == "balanced"
    assert e8b["training"]["deterministic"] is True
    for key in ("model", "input", "labels", "text_variant"):
        assert e8b[key] == e8[key]
    assert e8b["output_dir"] != e8["output_dir"]  # E8 results are never overwritten


def test_weighted_loss_with_unit_weights_matches_the_model_loss():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from src.phase2_arat5_model import weighted_loss

    torch.manual_seed(0)
    config = transformers.T5Config(vocab_size=50, d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=2,
                                   decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
    model = transformers.T5ForConditionalGeneration(config).eval()
    inputs = torch.randint(2, 50, (3, 6))
    targets = torch.tensor([[7, 1], [9, 1], [7, 1]])
    out = model(input_ids=inputs, labels=targets)
    assert weighted_loss(out.logits, targets, torch.ones(3)).item() == pytest.approx(out.loss.item(), rel=1e-5)
    doubled = weighted_loss(out.logits, targets, torch.full((3,), 2.0)).item()
    assert doubled == pytest.approx(2 * out.loss.item(), rel=1e-5)


def test_strip_formatting_keeps_words_and_diacritics_only():
    assert strip_formatting("### 1. **قَالَ** ﴿اللَّهُ﴾: «نعم»!") == "قَالَ اللَّهُ نعم"
    assert strip_formatting("**") == ""


def test_format_balanced_weights_give_four_equal_groups():
    labels, markdown = [1] * 6 + [1] * 2 + [0] * 1 + [0] * 3, [True] * 6 + [False] * 2 + [True] + [False] * 3
    weights = pd.Series(format_balanced_weights(labels, markdown))
    totals = weights.groupby([labels, markdown]).sum()
    assert totals.tolist() == pytest.approx([3.0] * 4)
    with pytest.raises(ValueError):
        format_balanced_weights([1, 0], [True, True])


def test_has_markdown():
    assert has_markdown(["**نص**", "### عنوان", "﴿آية﴾", "نص عادي (البقرة: 2)"]).tolist() == [True, True, True, False]
