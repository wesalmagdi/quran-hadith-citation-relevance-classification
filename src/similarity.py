"""Shared character-level similarity features."""

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.utils.validation import check_is_fitted

class CharacterSimilarity:

    def __init__(self, ngram_range=(3, 5)):

        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=ngram_range,
            lowercase=False,
            norm="l2",
            dtype=np.float64
        )



    def fit(self, questions, citations):

        questions = list(questions)
        citations = list(citations)

        if len(questions) != len(citations):
            raise ValueError(
                "Questions and citations must have equal lengths"
            )

        corpus = questions + citations

        self.vectorizer.fit(corpus)

        return self

    def transform(self, questions, citations):

        check_is_fitted(self.vectorizer)

        questions = list(questions)
        citations = list(citations)

        if len(questions) != len(citations):
            raise ValueError(
                "Questions and citations must have equal lengths"
            )

        if not questions:
            return np.empty(0, dtype=np.float64)

        Q = self.vectorizer.transform(questions)
        C = self.vectorizer.transform(citations)

        Q = normalize(Q, norm="l2", axis=1)
        C = normalize(C, norm="l2", axis=1)

        similarities = np.asarray(
            Q.multiply(C).sum(axis=1)
        ).ravel()

        return np.clip(similarities, 0.0, 1.0)

