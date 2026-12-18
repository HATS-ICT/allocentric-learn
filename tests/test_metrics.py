import numpy as np
import pytest

from allocentric.metrics import auroc, average_precision, f1, score


def test_auroc_counts_ties_as_half():
    y = np.array([[1], [0], [1], [0]])
    assert auroc(y, np.array([[0.9], [0.8], [0.7], [0.1]]))[0] == pytest.approx(0.75)
    assert auroc(y, np.full((4, 1), 0.5))[0] == pytest.approx(0.5)
    assert np.isnan(auroc(np.ones((3, 1)), np.zeros((3, 1)))[0])


def test_average_precision_uses_distinct_thresholds():
    y = np.array([[1], [0], [1], [0]])
    assert average_precision(y, np.array([[0.9], [0.8], [0.7], [0.1]]))[0] == pytest.approx(
        (1 + 2 / 3) / 2
    )
    assert average_precision(y, np.full((4, 1), 0.5))[0] == pytest.approx(0.5)
    s = np.array([[0.9], [0.7], [0.7], [0.1]])  # the tied block is scored at its end
    assert average_precision(y, s)[0] == pytest.approx((1 + 2 / 3) / 2)


def test_f1_scores_empty_columns_as_zero():
    y = np.array([[1, 0], [0, 0], [1, 0]], bool)
    pred = np.array([[1, 0], [1, 0], [0, 0]], bool)
    assert f1(y, pred).tolist() == pytest.approx([0.5, 0.0])


def test_score_forms():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (200, 5)).astype(float)
    s = 3 * (y - 0.5) + rng.normal(size=y.shape)
    ml = score("multi_label_cls", y, s)
    assert (
        ml["macro_auroc"] > 0.9
        and 0 < ml["macro_ap"] <= 1
        and 0 <= ml["exact_match"] <= ml["hamming_acc"]
    )
    b = score("binary_cls", y[:, 0], s[:, :1])
    assert b["acc"] > 0.8 and b["auroc"] > 0.9
    yc = rng.integers(0, 4, 300)
    mc = score("multi_cls", yc.astype(float), 4 * np.eye(5)[yc] + rng.normal(size=(300, 5)))
    assert (
        mc["macro_recall"] <= mc["macro_recall_top3"]
        and mc["top1"] > 0.8
        and mc["macro_ovr_auroc"] > 0.9
    )
    yr = rng.normal(size=(100, 2))
    assert score("regression", yr, yr)["r2"] == pytest.approx(1.0)
    assert score("regression", yr, np.zeros_like(yr))["mse"] == pytest.approx(np.mean(yr**2))


def test_macro_recall_ignores_absent_classes():
    y = np.array([0, 0, 1, 1], float)
    s = np.array([[2, 0, 0], [2, 0, 0], [0, 2, 0], [2, 0, 0]], float)
    assert score("multi_cls", y, s)["macro_recall"] == pytest.approx(0.75)
