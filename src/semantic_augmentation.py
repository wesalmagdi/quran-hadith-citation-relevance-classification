"""Training-only SMOTE augmentation for semantic PCA features."""

import numpy as np
from imblearn.over_sampling import SMOTE

from src.semantic_pca import validate_matrix


SMOTE_RATIO = 0.5
SMOTE_SEED = 7
SMOTE_NEIGHBORS = 5


def augment_training_features(
    X,
    y,
    ratio=SMOTE_RATIO,
    seed=SMOTE_SEED,
    k_neighbors=SMOTE_NEIGHBORS,
):
    """Augment minority label 0 without modifying original samples."""

    X = validate_matrix(X)
    y = np.asarray(y)

    if y.ndim != 1 or len(y) != len(X):
        raise ValueError("Labels must align with feature rows.")

    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both binary classes are required.")

    if not 0 < ratio <= 1:
        raise ValueError("Ratio must be in (0, 1].")

    if not isinstance(k_neighbors, int) or k_neighbors < 1:
        raise ValueError("k_neighbors must be a positive integer.")

    y = y.astype(np.int64)

    n_negative = int(np.sum(y == 0))
    n_positive = int(np.sum(y == 1))

    if n_negative > n_positive:
        raise ValueError("Label 0 must be the minority class.")

    target_negative = int(np.ceil(ratio * n_positive))

    if n_negative >= target_negative:
        X_aug = X.copy()
        y_aug = y.copy()
    else:
        if n_negative <= k_neighbors:
            raise ValueError(
                "Insufficient minority samples for SMOTE."
            )

        smote = SMOTE(
            sampling_strategy={0: target_negative},
            random_state=seed,
            k_neighbors=k_neighbors,
        )

        X_aug, y_aug = smote.fit_resample(X, y)

    X_aug = np.ascontiguousarray(
        X_aug, dtype=np.float32
    )

    y_aug = np.asarray(y_aug, dtype=np.int64)

    n_original = len(X)
    n_synthetic = len(X_aug) - n_original

    synthetic_mask = np.zeros(len(X_aug), dtype=bool)
    synthetic_mask[n_original:] = True

    if not np.array_equal(X_aug[:n_original], X):
        raise RuntimeError("Original features were modified.")

    if not np.array_equal(y_aug[:n_original], y):
        raise RuntimeError("Original labels were modified.")

    if not np.isfinite(X_aug).all():
        raise RuntimeError("Non-finite augmented features.")

    if not np.all(y_aug[synthetic_mask] == 0):
        raise RuntimeError("Unexpected synthetic labels.")

    final_negative = int(np.sum(y_aug == 0))
    final_positive = int(np.sum(y_aug == 1))

    if final_positive != n_positive:
        raise RuntimeError("Positive class was modified.")

    if final_negative != max(n_negative, target_negative):
        raise RuntimeError("Unexpected minority class count.")

    audit = {
        "method": "SMOTE",
        "seed": seed,
        "k_neighbors": k_neighbors,
        "target_ratio": ratio,
        "achieved_ratio": final_negative / final_positive,
        "dimensions": X.shape[1],
        "original_rows": n_original,
        "augmented_rows": len(X_aug),
        "synthetic_rows": n_synthetic,
        "original_negative": n_negative,
        "original_positive": n_positive,
        "augmented_negative": final_negative,
        "augmented_positive": final_positive,
    }

    return X_aug, y_aug, synthetic_mask, audit
