"""Training-only PCA for frozen semantic features."""

import numpy as np

from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits


PCA_DIMENSIONS = {
    "F1": 512,
    "F2": 256,
    "F3": 128,
    "F4": 64,
}

SEED = 7


def validate_matrix(X):
    X = np.asarray(X, dtype=np.float32)

    if X.ndim != 2:
        raise ValueError("Expected a two-dimensional matrix")

    if min(X.shape) == 0:
        raise ValueError("Empty feature matrix")

    if not np.isfinite(X).all():
        raise ValueError("Non-finite feature values")

    return X


class SemanticPCA(BaseEstimator):
    """Fit once on training data and reuse for smaller dimensions."""

    def __init__(
        self,
        max_components=512,
        seed=SEED,
        threads=2,
    ):
        self.max_components = max_components
        self.seed = seed
        self.threads = threads

    def fit(self, X):
        X = validate_matrix(X)

        if not 1 <= self.max_components <= min(
            X.shape[0] - 1, X.shape[1]
        ):
            raise ValueError(
                "Invalid number of PCA components"
            )

        self.pca_ = PCA(
            n_components=self.max_components,
            svd_solver="randomized",
            random_state=self.seed,
            whiten=False,
        )

        with threadpool_limits(limits=self.threads):
            self.pca_.fit(X)

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X, n_components=None):
        check_is_fitted(self, "pca_")

        X = validate_matrix(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Input dimension mismatch")

        if n_components is None:
            n_components = self.max_components

        if not 1 <= n_components <= self.max_components:
            raise ValueError("Invalid output dimension")

        with threadpool_limits(limits=self.threads):
            reduced = self.pca_.transform(X)

        reduced = np.ascontiguousarray(
            reduced[:, :n_components],
            dtype=np.float32,
        )

        if not np.isfinite(reduced).all():
            raise ValueError("Non-finite PCA output")

        return reduced

    def explained_variance(self, n_components):
        check_is_fitted(self, "pca_")

        if not 1 <= n_components <= self.max_components:
            raise ValueError("Invalid output dimension")

        return float(
            self.pca_.explained_variance_ratio_[
                :n_components
            ].sum()
        )


def fit_pca_partition(
    X,
    metadata,
    fit_indices,
    val_indices,
    max_components=512,
    seed=SEED,
):
    """Fit PCA on one question-disjoint training partition."""

    X = validate_matrix(X)

    if len(X) != len(metadata):
        raise ValueError("Feature/metadata length mismatch")

    fit_indices = np.asarray(fit_indices, dtype=int)
    val_indices = np.asarray(val_indices, dtype=int)

    for indices in (fit_indices, val_indices):
        if indices.ndim != 1 or len(indices) == 0:
            raise ValueError("Invalid partition indices")

        if len(np.unique(indices)) != len(indices):
            raise ValueError("Duplicate partition indices")

        if (indices < 0).any() or (indices >= len(X)).any():
            raise ValueError("Partition index out of bounds")

    if np.intersect1d(fit_indices, val_indices).size:
        raise ValueError("Training/validation row overlap")

    fit_questions = set(
        metadata.iloc[fit_indices]["question_id"]
    )

    val_questions = set(
        metadata.iloc[val_indices]["question_id"]
    )

    if fit_questions & val_questions:
        raise ValueError("Training/validation question leakage")

    reducer = SemanticPCA(
        max_components=max_components,
        seed=seed,
    )

    reducer.fit(X[fit_indices])

    train = reducer.transform(X[fit_indices])
    validation = reducer.transform(X[val_indices])

    return reducer, train, validation
