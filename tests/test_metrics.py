import pytest
from sklearn.metrics import f1_score

from indicclf.metrics import class_counts, f1_from_counts, macro_f1


def test_matches_sklearn():
    y = ["a", "a", "b", "b", "c", "c", "c"]
    p = ["a", "b", "b", "b", "c", "a", "c"]
    ours, _ = macro_f1(y, p)
    theirs = f1_score(y, p, average="macro", labels=sorted(set(y)), zero_division=0)
    assert ours == pytest.approx(theirs)


def test_recompute_from_counts():
    y = ["x", "x", "y", "z"]
    p = ["x", "y", "y", "y"]
    score, counts = macro_f1(y, p)
    # x: tp1 fp0 fn1 -> 2/3, y: tp1 fp2 fn0 -> 0.5, z: tp0 fp0 fn1 -> 0
    assert counts["x"] == {"tp": 1, "fp": 0, "fn": 1, "support": 2}
    assert score == pytest.approx((2 / 3 + 0.5 + 0) / 3)


def test_class_never_predicted_counts_as_zero():
    # 'rare' is in the test set but the model never outputs it (e.g. it
    # wasn't in the training sample): it still counts in the average
    y = ["big", "big", "rare"]
    p = ["big", "big", "big"]
    score, counts = macro_f1(y, p)
    assert f1_from_counts(counts["rare"]) == 0.0
    assert score == pytest.approx((0.8 + 0.0) / 2)


def test_predicted_label_without_support_not_averaged():
    y = ["a", "a"]
    p = ["a", "ghost"]
    score, counts = macro_f1(y, p)
    assert set(counts) == {"a"}
    assert score == pytest.approx(2 / 3)


def test_counts_for_explicit_labels():
    c = class_counts(["a"], ["b"], ["a", "b"])
    assert c["b"]["fp"] == 1 and c["b"]["support"] == 0
