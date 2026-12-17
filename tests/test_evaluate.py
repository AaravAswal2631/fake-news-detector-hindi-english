"""Metrics are checked against hand-computed values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fnd import evaluate as ev


def test_compute_metrics_matches_hand_calculation() -> None:
    y_true = [1, 1, 1, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 0, 0, 0, 0, 1, 0]            # TP=2 FN=1 TN=4 FP=1
    scores = [0.9, 0.8, 0.4, 0.1, 0.2, 0.3, 0.6, 0.05]
    m = ev.compute_metrics(y_true, y_pred, scores)
    assert m["confusion"] == [[4, 1], [1, 2]]
    assert m["accuracy"] == 0.75
    assert m["precision_fake"] == pytest.approx(2 / 3, abs=1e-4) and m["recall_fake"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["f1_fake"] == pytest.approx(2 / 3, abs=1e-4)
    # real class: precision 4/5, recall 4/5 -> F1 0.8; macro = (0.8 + 2/3) / 2
    assert m["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2, abs=1e-4)
    assert m["roc_auc"] == pytest.approx(14 / 15, abs=1e-4)  # 14 of 15 fake/real pairs ranked correctly


def test_roc_auc_is_perfect_when_scores_separate_and_half_for_ties() -> None:
    assert ev.compute_metrics([0, 0, 1, 1], [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])["roc_auc"] == 1.0
    assert ev.compute_metrics([0, 0, 1, 1], [0, 0, 0, 0], [0.5] * 4)["roc_auc"] == 0.5


def test_single_class_set_returns_only_recall() -> None:
    m = ev.compute_metrics([1, 1, 1, 1], [1, 1, 0, 1], [0.9, 0.9, 0.1, 0.9])
    assert m["recall_fake"] == 0.75 and "macro_f1" not in m and "roc_auc" not in m
    assert "recall_real" in ev.compute_metrics([0, 0], [0, 0], [0, 0])


def test_model_that_never_predicts_fake_has_zero_precision_without_crashing() -> None:
    m = ev.compute_metrics([1, 0, 0, 1], [0, 0, 0, 0], [0.1] * 4)
    assert m["precision_fake"] == 0.0 and m["recall_fake"] == 0.0 and m["macro_f1"] == pytest.approx(1 / 3, abs=1e-3)


def test_group_metrics_splits_by_column() -> None:
    frame = pd.DataFrame({"label": [1, 0, 1, 0], "language": ["hi", "hi", "en", "en"]})
    result = ev.group_metrics(frame, [1, 0, 0, 0], [0.9, 0.1, 0.2, 0.1], by="language")
    assert result["hi"]["accuracy"] == 1.0 and result["en"]["accuracy"] == 0.5


def test_truncate_words() -> None:
    assert ev.truncate_words(pd.Series(["a b c d e", "x y"]), 3).tolist() == ["a b c", "x y"]


def test_source_majority_baseline_reads_only_the_source() -> None:
    train = pd.DataFrame({"label": [1, 1, 0, 0, 0], "language": "en", "source": ["a", "a", "b", "b", "b"]})
    test = pd.DataFrame({"label": [1, 0, 1, 0], "language": "en", "source": ["a", "b", "b", "a"]})
    m = ev.source_majority_baseline(train, test)
    assert m["accuracy"] == 0.5 and np.isclose(m["recall_fake"], 0.5)
