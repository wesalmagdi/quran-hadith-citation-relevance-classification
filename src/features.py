"""Training-fitted sparse features shared by the five Task 4 classifiers."""

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler
from sklearn.utils.validation import check_is_fitted
from sklearn.base import BaseEstimator

from src.preprocessing import tokenize_arabic
from src.similarity import CharacterSimilarity


CITATION_TYPES = ("Ayah", "matn")
PAIR_FEATURES = (
    "word_cosine", "char_cosine", "token_overlap", "token_jaccard",
    "question_coverage", "citation_coverage",
)
LENGTH_FEATURES = (
    "question_tokens", "citation_tokens", "question_chars", "citation_chars",
)


def _pair_statistics(question, citation):
    question_tokens = tokenize_arabic(question)
    citation_tokens = tokenize_arabic(citation)
    # Overlap counts unique words. Lengths below still count repeats.
    question_set, citation_set = set(question_tokens), set(citation_tokens)
    shared = len(question_set & citation_set)
    return (
        shared,
        shared / max(1, len(question_set | citation_set)),
        shared / max(1, len(question_set)),
        shared / max(1, len(citation_set)),
        len(question_tokens), len(citation_tokens), len(question), len(citation),
    )


class FeatureBuilder(BaseEstimator):
    """Fit on preprocessed training rows, then transform any split as A, B or C."""

    def __init__(
        self, word_max_features=4000, word_ngram_range=(1, 2),
        char_ngram_range=(3, 5), context_max_features=4000,
    ):
        self.word_max_features = word_max_features
        self.word_ngram_range = tuple(word_ngram_range)
        self.char_ngram_range = tuple(char_ngram_range)
        self.context_max_features = context_max_features

    def _word_vectorizer(self, max_features):
        return TfidfVectorizer(
            tokenizer=tokenize_arabic, token_pattern=None, lowercase=False,
            ngram_range=self.word_ngram_range, max_features=max_features,
        )

    def fit(self, train_df):
        questions = train_df["cleaned_question"].tolist()
        citations = train_df["cleaned_citation"].tolist()
        #one vocabulary keeps both sides on the same feature columns.
        corpus = questions + citations
        word = self._word_vectorizer(self.word_max_features).fit(corpus)
        char = CharacterSimilarity(ngram_range=self.char_ngram_range)
        # A tiny training partition can have no character n-grams or context tokens.
        if any(map(char.vectorizer.build_analyzer(), corpus)):
            char.fit(questions, citations)
        else:
            char = None
        # Context gets its own vocabulary and IDF weights.
        contexts = train_df["cleaned_context"].tolist()
        context = self._word_vectorizer(self.context_max_features)
        context = context.fit(contexts) if any(map(tokenize_arabic, contexts)) else None
        stats = self._statistics(questions, citations)
        # Scale the overlap count and four lengths using training maxima.
        scaler = MaxAbsScaler().fit(stats[:, [0, 4, 5, 6, 7]])
        self.word_, self.char_, self.context_, self.scaler_ = word, char, context, scaler
        return self

    @staticmethod
    def _statistics(questions, citations):
        return np.array(
            [_pair_statistics(q, c) for q, c in zip(questions, citations)],
            dtype=float,
        ).reshape(-1, 8)

    @staticmethod
    def _validate_version(version):
        if version not in ("A", "B", "C"):
            raise ValueError("version must be 'A', 'B', or 'C'")

    def transform(self, df, version="A"):
        check_is_fitted(self, "word_")
        self._validate_version(version)
        if df.empty:
            return sparse.csr_matrix((0, len(self.get_feature_names_out(version))))

        questions = df["cleaned_question"].tolist()
        citations = df["cleaned_citation"].tolist()
        question = self.word_.transform(questions)
        citation = self.word_.transform(citations)
        #Version A is just the TF-IDF vectors of the two sides, stacked horizontally
        blocks = [question, citation]
        if version in ("B", "C"):
            product = question.multiply(citation)
            # The word vectors are L2-normalized, so their dot product is cosine.
            cosine = np.asarray(product.sum(axis=1)).ravel().clip(0, 1)
            char = (
                self.char_.transform(questions, citations)
                if self.char_ is not None else np.zeros(len(df))
            )
            stats = self._statistics(questions, citations)
            scaled = self.scaler_.transform(stats[:, [0, 4, 5, 6, 7]])
            types = df["span_type"].to_numpy()[:, None] == np.array(CITATION_TYPES)
            scalars = np.column_stack(
                (cosine, char, scaled[:, 0], stats[:, 1:4], scaled[:, 1:], types)
            )
            # Absolute differences keep the features nonnegative for Naive Bayes.
            blocks.extend((abs(question - citation), product, sparse.csr_matrix(scalars)))
        if version == "C" and self.context_ is not None:
            # Version C adds context after all the Version B columns.
            blocks.append(self.context_.transform(df["cleaned_context"]))
        return sparse.hstack(blocks, format="csr")

    def get_feature_names_out(self, version="A"):   # make name for each feature column
        check_is_fitted(self, "word_")
        self._validate_version(version)
        tokens = self.word_.get_feature_names_out()
        prefixes = ["question", "citation"]
        if version in ("B", "C"):
            prefixes.extend(("abs_diff", "product"))
        names = [f"{prefix}:{token}" for prefix in prefixes for token in tokens]
        if version in ("B", "C"):
            names.extend(PAIR_FEATURES + LENGTH_FEATURES)
            names.extend(f"span_type:{kind}" for kind in CITATION_TYPES)
        if version == "C" and self.context_ is not None:
            names.extend(f"context:{token}" for token in self.context_.get_feature_names_out())
        return np.asarray(names, dtype=str)
