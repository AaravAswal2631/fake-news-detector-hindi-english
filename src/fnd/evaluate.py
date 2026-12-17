"""Metrics shared by every model (classical now, transformers in Stage 4).

Label convention everywhere: 1 = fake (the "positive" class), 0 = real.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score


def compute_metrics(y_true: Any, y_pred: Any, scores: Any | None = None) -> dict[str, Any]:
    """Accuracy, precision/recall/F1 of the fake class, macro-F1, ROC-AUC and confusion matrix.

    `scores` is any number that is higher when the model thinks "fake" (probability or
    margin); it is only needed for ROC-AUC. If `y_true` has a single class (for example
    X-Fact, which has only fake claims) only accuracy and recall of that class are meaningful,
    so only those are returned.
    """
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    out: dict[str, Any] = {"n": int(len(y_true)), "fake_share": round(float(y_true.mean()), 4), "accuracy": round(float(accuracy_score(y_true, y_pred)), 4)}
    if len(set(y_true.tolist())) < 2:
        out["recall_fake" if y_true[0] == 1 else "recall_real"] = out["accuracy"]
        return out
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], average=None, zero_division=0)
    out.update(
        precision_fake=round(float(precision[0]), 4),
        recall_fake=round(float(recall[0]), 4),
        f1_fake=round(float(f1[0]), 4),
        macro_f1=round(float(f1_score(y_true, y_pred, average="macro", labels=[0, 1], zero_division=0)), 4),
        roc_auc=round(float(roc_auc_score(y_true, scores)), 4) if scores is not None else None,
        confusion=confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),  # [[TN, FP], [FN, TP]]
    )
    return out


def group_metrics(frame: pd.DataFrame, y_pred: Any, scores: Any, by: str) -> dict[str, dict[str, Any]]:
    """`compute_metrics` for every value of column `by` (for example language or source)."""
    frame = frame.reset_index(drop=True).assign(_pred=np.asarray(y_pred), _score=np.asarray(scores))
    return {str(name): compute_metrics(g["label"], g["_pred"], g["_score"]) for name, g in frame.groupby(by)}


def truncate_words(texts: pd.Series, max_words: int) -> pd.Series:
    """Keep only the first `max_words` words (the models are trained on short texts)."""
    return texts.map(lambda t: " ".join(str(t).split()[:max_words]))


def source_majority_baseline(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Predict the label from the *source* alone (the majority label of that source in training).

    This is not a real model: it needs to know where a text came from. It measures how much
    of any score could be obtained from the data's origin without reading the text at all.
    """
    majority = (train.groupby(["language", "source"])["label"].mean() >= 0.5).astype(int)
    keys = list(zip(test["language"], test["source"]))
    pred = np.array([majority.get(k, 0) for k in keys])
    return compute_metrics(test["label"], pred, scores=pred)
