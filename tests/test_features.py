import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.svm import LinearSVC

from src.features import FeatureBuilder


def test_feature_versions_are_aligned_and_training_fitted():
    train = pd.DataFrame({
        "cleaned_question": ["صبر اليوم", "علم نافع", "صبر", "علم"],
        "cleaned_citation": ["صبر", "نافع", "علم", "صبر"],
        "cleaned_context": ["شرح", "تفسير", "", "شرح تفسير"],
        "span_type": ["Ayah", "matn", "matn", "Ayah"],
    })
    validation = train.iloc[[1, 0]].copy()
    validation.loc[1, "cleaned_context"] = "محجوب"
    validation["label"] = [0, 1]
    builder = FeatureBuilder().fit(train)

    matrices = {}
    for version in "ABC":
        matrix = builder.transform(validation, version)
        matrices[version] = matrix
        names = builder.get_feature_names_out(version)
        assert sparse.isspmatrix_csr(matrix)
        assert matrix.shape == (2, len(names))
        assert np.isfinite(matrix.data).all()
        assert (matrix.data >= 0).all()
        assert not any("محجوب" in name for name in names)
        np.testing.assert_allclose(
            matrix[0].toarray(), builder.transform(validation.iloc[:1], version).toarray()
        )
        assert (matrix != builder.transform(validation.drop(columns="label"), version)).nnz == 0
        model = LinearSVC(random_state=7).fit(builder.transform(train, version), [1, 0, 0, 1])
        assert model.predict(matrix).shape == (2,)

    assert (matrices["B"][:, :matrices["A"].shape[1]] != matrices["A"]).nnz == 0
    assert (matrices["C"][:, :matrices["B"].shape[1]] != matrices["B"]).nnz == 0
    assert matrices["C"][0, matrices["B"].shape[1]:].nnz == 0


def test_empty_context_and_short_tokens():
    train = pd.DataFrame({
        "cleaned_question": ["١"],
        "cleaned_citation": [""],
        "cleaned_context": [""],
        "span_type": ["Ayah"],
    })
    builder = FeatureBuilder().fit(train)
    matrix = builder.transform(train, "C")
    row = dict(zip(builder.get_feature_names_out("C"), matrix.toarray()[0]))
    assert row["question:١"] == 1
    assert row["abs_diff:١"] == 1
    assert row["product:١"] == 0
    assert row["char_cosine"] == 0
    assert row["citation_coverage"] == 0
    assert builder.transform(train.iloc[:0], "C").shape == (0, matrix.shape[1])
