"""Turn typed text into the same inputs the experiments used, then run the chosen models."""

import json
import math
import os
import threading

import joblib
import pandas as pd

from demo.registry import CHECKPOINTS, MODELS, ROOT, SAVED_MLP, SEMANTIC
from src.phase2_preprocessing import preprocess_phase2
from src.preprocessing import REMOVE_CHARS, preprocess_dataframe
from src.prepare_data import extract_context

WINDOW = 300  # characters on each side of the citation, as in configs/experiment.json


def find_citation(answer, citation):
    """Locate the citation in the answer, ignoring diacritics, tatweel and extra spaces."""
    def compact(text):
        kept = [(char, i) for i, char in enumerate(text) if char not in REMOVE_CHARS and not char.isspace()]
        return "".join(char for char, _ in kept), [i for _, i in kept]

    haystack, positions = compact(answer)
    needle, _ = compact(citation)
    at = haystack.find(needle) if needle else -1
    if at < 0:
        return None
    end = positions[at + len(needle) - 1] + 1
    while end < len(answer) and answer[end] in REMOVE_CHARS:
        end += 1  # keep the final diacritics with the citation
    return positions[at], end


def make_row(question, citation, span_type, answer="", place=None):
    """Build one prepared-style row and say how its context was obtained.

    Dataset examples pass their exact (start, end), because the dataset citation is a
    corrected text that can differ from the wording in the answer.
    """
    place = place or find_citation(answer, citation)
    if place:
        start, end = place
        before, after = extract_context(answer, start, end, WINDOW, WINDOW)
        status = "found"
    else:
        # Treat the text as surrounding context, limited to the size used in training.
        before, after = answer[:2 * WINDOW], ""
        status = "not_found" if answer.strip() else "empty"
        answer = before + citation
        start, end = len(before), len(answer)
    row = {"question": question, "span_text": citation, "span_type": span_type, "generated_answer": answer,
           "span_start": start, "span_end": end, "context_before": before, "context_after": after,
           "context": f"{before} {after}".strip()}
    return pd.DataFrame([row]), status


class Predictor:
    def __init__(self):
        self.loaded = {}
        self.lock = threading.Lock()

    def _get(self, name, load):
        if name not in self.loaded:
            self.loaded[name] = load()
        return self.loaded[name]

    def predict(self, key, row):
        """Return label, a score in [0, 1] or None, and a raw margin or None."""
        with self.lock:
            if key in CHECKPOINTS:
                return getattr(self, f"_{key}")(row)
            path = SAVED_MLP if key == "mlp" and SAVED_MLP.exists() else MODELS / f"{key}.joblib"
            saved = self._get(key, lambda: joblib.load(path))
            if key in SEMANTIC:
                x = self._semantic(row, saved["variant"])
            else:
                clean = preprocess_dataframe(row, normalize_alef=saved.get("normalize_alef", False))
                x = saved["feature_builder"].transform(clean, "C")
                if saved.get("selector") is not None:
                    x = saved["selector"].transform(x)
            model = saved["model"]
            label = int(model.predict(x)[0])
            if hasattr(model, "predict_proba"):
                return {"label": label, "score": float(model.predict_proba(x)[0, list(model.classes_).index(1)])}
            return {"label": label, "margin": float(model.decision_function(x)[0])}

    def _semantic(self, row, variant):
        from src.semantic_features import build_semantic_features

        def load():
            # Prefer the encoder already downloaded with the project artifacts.
            local = ROOT / "artifacts/phase2/huggingface"
            if local.exists() and "HF_HOME" not in os.environ:
                os.environ["HF_HOME"] = str(local)
                if any(local.glob("hub/models--intfloat--multilingual-e5-base/snapshots/*/model.safetensors")):
                    # No network checks, so a slow connection cannot stall the demo.
                    os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from src.semantic_encoder import E5Encoder
            config = json.loads((ROOT / "configs/phase2.json").read_text(encoding="utf-8"))
            return E5Encoder(config["semantic_encoder"]["revision"])

        encoder = self._get("e5", load)
        clean = preprocess_phase2(row, variant)
        fields = [clean[f"cleaned_{name}"].iloc[0] for name in ("question", "citation", "context")]
        vectors, _ = encoder.encode(fields, allow_empty=True)
        return build_semantic_features(vectors[[0]], vectors[[1]], vectors[[2]], "F")

    def _arabert(self, row):
        import torch
        from src.phase2_arabert import encode_rows
        from src.phase2_arabert_model import predict

        config = json.loads((ROOT / "configs/phase2_arabert.json").read_text(encoding="utf-8"))

        def load():
            from arabert.preprocess import ArabertPreprocessor
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            device = "cuda" if torch.cuda.is_available() else "cpu"
            folder = CHECKPOINTS["arabert"]
            return (AutoModelForSequenceClassification.from_pretrained(folder).to(device).eval(),
                    AutoTokenizer.from_pretrained(folder), ArabertPreprocessor(model_name=config["model"]), device)

        model, tokenizer, cleaner, device = self._get("arabert", load)
        clean = preprocess_phase2(row, "P1").assign(question_id="demo", Response_ID="demo", Annotation_ID="demo", label=0)
        features, _ = encode_rows(clean, tokenizer, cleaner, config["max_tokens"])
        labels, scores = predict(model, features, tokenizer, 1, device)
        return {"label": int(labels[0]), "score": float(scores[0])}

    def _arat5(self, row):
        import torch
        from src.phase2_arat5 import truncate_context
        from src.phase2_arat5_model import label_log_likelihoods

        frozen = json.loads((ROOT / "results/phase2/arat5/frozen_config.json").read_text(encoding="utf-8"))

        def load():
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            device = "cuda" if torch.cuda.is_available() else "cpu"
            folder = CHECKPOINTS["arat5"]
            tokenizer = AutoTokenizer.from_pretrained(folder)
            labels = {int(k): tokenizer(text_target=text)["input_ids"] for k, text in frozen["labels"].items()}
            return AutoModelForSeq2SeqLM.from_pretrained(folder).to(device).eval(), tokenizer, labels, device

        model, tokenizer, label_ids, device = self._get("arat5", load)
        clean = preprocess_phase2(row, "P1").iloc[0]
        limit = frozen["max_input_tokens"]
        text, _ = truncate_context(clean.cleaned_question, clean.cleaned_citation, clean.cleaned_context,
                                   frozen["template"], tokenizer, limit)
        zero, one = label_log_likelihoods(model, tokenizer, [text], label_ids, batch_size=1, max_tokens=limit, device=device)
        margin = float(one[0] - zero[0])
        return {"label": int(margin > 0), "score": 1 / (1 + math.exp(-max(-50.0, min(50.0, margin))))}
