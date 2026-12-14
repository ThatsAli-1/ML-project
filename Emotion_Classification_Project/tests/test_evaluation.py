"""Use hand-counted outcomes to check averaging, support and matrix orientation."""

import numpy as np
import pytest

from src.data_loader import LABELS
from src.evaluation import evaluate


@pytest.fixture
def scores():
    # Two classes receive no predictions. Sadness has triple support.
    actual = np.array([0, 0, 0, 1, 2, 3, 4, 5])
    predicted = np.array([0, 0, 1, 1, 1, 3, 5, 5])
    return evaluate(actual, predicted)


def test_class_macro_and_weighted_metrics(scores):
    support = [3, 1, 1, 1, 1, 1]
    expected = {
        "precision": [1, 1 / 3, 0, 1, 0, 1 / 2],
        "recall": [2 / 3, 1, 0, 1, 0, 1],
        "f1": [4 / 5, 1 / 2, 0, 1, 0, 2 / 3],
    }
    for metric, values in expected.items():
        actual = [scores["per_class"][label][metric] for label in LABELS]
        assert actual == pytest.approx(values)
        assert scores["macro_" + metric] == pytest.approx(np.mean(values))
        weighted = np.average(values, weights=support)
        assert scores["weighted_" + metric] == pytest.approx(weighted)
    assert scores["accuracy"] == 5 / 8


def test_confusion_matrix_has_true_labels_in_rows(scores):
    counts = np.asarray(scores["confusion_matrix"])
    assert counts.shape == (6, 6)
    assert counts.sum() == 8
    assert counts[0, 1] == 1 and counts[1, 0] == 0
    assert counts.trace() == 5
    supports = [scores["per_class"][label]["support"] for label in LABELS]
    assert counts.sum(axis=1).tolist() == supports == [3, 1, 1, 1, 1, 1]
    assert counts.sum(axis=0).tolist() == [2, 3, 0, 1, 0, 2]


@pytest.mark.parametrize("actual, predicted", [([], []), ([6], [0]), ([4], [-1])])
def test_invalid_scores_are_rejected(actual, predicted):
    with pytest.raises(ValueError):
        evaluate(actual, predicted)
