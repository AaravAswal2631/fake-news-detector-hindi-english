"""LOSO must never let the held-out source leak into training. CPU only."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from fnd import loso


def frames() -> dict[str, pd.DataFrame]:
    def make(split: str, n: int) -> pd.DataFrame:
        rows = []
        for i in range(n):
            source = ["a", "b", "c"][i % 3]
            fake = int(source != "b") if i % 2 else int(source == "a")
            rows.append({"id": f"{split}{i}", "text": ("miracle cure viral " if fake else "council approved budget ") + f"{split}{i}",
                         "label": fake, "language": "en" if i % 4 else "hi", "source": source, "origin": "o", "split": split})
        return pd.DataFrame(rows)
    return {"train": make("train", 90), "val": make("val", 30), "test": make("test", 30)}


@pytest.mark.parametrize("source", ["a", "b", "c"])
def test_held_out_source_is_absent_from_training_and_complete_in_the_test(source: str) -> None:
    data = frames()
    train, val, held = loso.split_for_holdout(data, source)
    assert source not in set(train["source"]) | set(val["source"])
    assert set(held["source"]) == {source}
    assert len(held) == sum((d["source"] == source).sum() for d in data.values())
    assert not set(held["id"]) & (set(train["id"]) | set(val["id"]))
    assert len(train) + len(val) + len(held) == sum(len(d) for d in data.values()) - (data["test"]["source"] != source).sum()


def test_unknown_source_is_an_error() -> None:
    with pytest.raises(ValueError):
        loso.split_for_holdout(frames(), "nope")


def test_classical_loso_runs_and_reports_the_held_out_rows_only() -> None:
    r = loso.run_classical("a", frames(), seed=42)
    assert r["held_out"] == "a" and r["held_out_metrics"]["n"] == 50 and 0.0 <= r["held_out_metrics"]["accuracy"] <= 1.0
    assert "by_language" in r["held_out_metrics"]


def test_pick_better_model_uses_validation_scores(tmp_path) -> None:
    for model, seed, f1 in (("muril", 42, 0.90), ("muril", 43, 0.92), ("xlmr", 42, 0.95), ("xlmr-debug", 42, 0.99)):
        (tmp_path / f"{model}_seed{seed}.json").write_text(json.dumps({"model": model.split("-")[0], "val": {"macro_f1": f1}}), encoding="utf-8")
    assert loso.pick_better_model(tmp_path) == "xlmr"        # the 0.99 file is a debug run and is ignored


def test_markdown_has_one_row_per_source() -> None:
    m = {"held_out_metrics": {"n": 10, "fake_share": 0.5, "accuracy": 0.8, "macro_f1": 0.79, "roc_auc": 0.9}}
    text = loso.to_markdown({"a": m, "b": m}, {"a": m}, {"a": 0.95, "b": None}, "muril")
    assert text.count("\n| a |") == 1 and text.count("\n| b |") == 1 and "0.950" in text
