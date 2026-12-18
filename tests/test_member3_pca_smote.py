"""Regression coverage for the new MLP-only study."""
import numpy as np
import pandas as pd
import pytest

from src.member3_pca_smote import Condition, choose, conditions, matched_ros


def test_conditions_cover_handoff_and_controls():
    c = conditions()
    names = [x.name for x in c]
    assert len(names) == len(set(names)) == 15
    assert names[:2] == ["F0", "F0-ROS"]
    assert names[-1] == "P0-REF"
    for i, d in enumerate((512, 256, 128, 64), 1):
        for aug in ("", "-SMOTE", "-ROS"):
            assert next(x for x in c if x.name == f"F{i}{aug}").dimensions == d
    assert Condition("F0").dimensions == 3843


@pytest.mark.parametrize("positives,negatives,expected", [(20, 4, 6), (21, 4, 7), (10, 5, 0)])
def test_ros_matches_smote_target_and_preserves_originals(positives, negatives, expected):
    y = np.array([0] * negatives + [1] * positives)
    x = np.arange(len(y) * 3, dtype=np.float32).reshape(-1, 3)
    xa, ya, n = matched_ros(x, y)
    assert n == expected
    np.testing.assert_array_equal(xa[:len(x)], x)
    np.testing.assert_array_equal(ya[:len(y)], y)
    assert (ya[len(y):] == 0).all()
    assert all(any(np.array_equal(row, orig) for orig in x[y == 0]) for row in xa[len(y):])
    xb, yb, _ = matched_ros(x, y)
    np.testing.assert_array_equal(xa, xb)
    np.testing.assert_array_equal(ya, yb)


@pytest.mark.parametrize("labels", [[1, 1], [0, 0, 1]])
def test_ros_rejects_invalid_class_distribution(labels):
    with pytest.raises(ValueError):
        matched_ros(np.ones((len(labels), 2)), labels)


def data():
    vals = {
        ("F0", "s1"): [.65, .66, .67],
        ("F0", "s2"): [.60, .70, .62],
        ("F1-SMOTE", "s1"): [.70, .71, .72],
        ("F1-SMOTE", "s2"): [.75, .55, .56],
    }
    return pd.DataFrame([{"fold": fold, "scope": "inner", "condition": condition, "spec": spec,
                          "validation_macro_f1": values[fold-1], "selected_epoch": fold * 10}
                         for fold in (1,2,3) for (condition,spec), values in vals.items()])


def test_nested_and_final_selection_use_only_inner_metrics():
    selected, winners, ranking, frozen = choose(data())
    assert len(selected) == 6
    assert len(winners) == 3
    assert [w["spec"] for w in winners] == ["s2", "s1", "s1"]
    assert frozen["condition"] == "F1-SMOTE"
    assert frozen["spec"] == "s1"
    assert frozen["epoch_budget"] == 20
    assert not frozen["development_used_for_selection"]
    assert not frozen["outer_used_for_selection"]


def test_final_selection_requires_three_folds():
    with pytest.raises(ValueError, match="three inner folds"):
        choose(data().query("fold != 3"))


def test_tie_preserves_predeclared_order():
    frame = data().assign(validation_macro_f1=.5)
    _, winners, _, frozen = choose(frame)
    assert all(w["condition"] == "F0" and w["spec"] == "s1" for w in winners)
    assert (frozen["condition"], frozen["spec"]) == ("F0", "s1")


def test_selection_rejects_outer_scores():
    with pytest.raises(ValueError, match="inner validation only"):
        choose(data().assign(scope="outer"))


def test_selection_rejects_duplicate_candidate():
    frame = data()
    with pytest.raises(ValueError, match="Duplicate candidate"):
        choose(pd.concat([frame, frame.iloc[:1]], ignore_index=True))
