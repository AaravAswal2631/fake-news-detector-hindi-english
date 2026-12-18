"""Cross-lingual split must keep the training language pure. CPU only."""

from __future__ import annotations

import pandas as pd
import pytest

from fnd import crosslingual as cl


def frames() -> dict[str, pd.DataFrame]:
    def make(split: str, n: int) -> pd.DataFrame:
        rows = []
        for i in range(n):
            fake = i % 2
            hi = i % 3 == 0
            core = ("चमत्कारी इलाज वायरल" if fake else "सरकार बजट पास") if hi else ("miracle cure viral" if fake else "council approved budget")
            rows.append({"id": f"{split}{i}", "text": f"{core} {split}{i}", "label": fake, "language": "hi" if hi else "en", "source": "s", "origin": "o", "split": split})
        return pd.DataFrame(rows)
    return {"train": make("train", 120), "val": make("val", 40), "test": make("test", 40)}


@pytest.mark.parametrize("lang", ["hi", "en"])
def test_training_and_validation_contain_only_the_training_language(lang: str) -> None:
    train, val, tests = cl.language_split(frames(), lang)
    assert set(train["language"]) == {lang} and set(val["language"]) == {lang}
    assert set(tests["hi"]["language"]) == {"hi"} and set(tests["en"]["language"]) == {"en"}
    assert not set(train["id"]) & set(tests["hi"]["id"]) | set(tests["en"]["id"]) & set(train["id"])


def test_classical_run_reports_both_languages() -> None:
    r = cl.run_classical("hi", 42, frames())
    assert set(r["tests"]) == {"hi", "en"} and r["trained_on"] == "hi"
    assert r["tests"]["hi"]["macro_f1"] > 0.9                       # same language: easy toy task


def test_language_missing_is_an_error() -> None:
    data = frames()
    data["train"] = data["train"][data["train"]["language"] == "en"]
    with pytest.raises(ValueError):
        cl.language_split(data, "hi")


def test_markdown_lists_every_run() -> None:
    m = {"macro_f1": 0.7, "roc_auc": 0.8}
    runs = [{"model": "muril", "trained_on": "hi", "tests": {"hi": m, "en": m}}]
    text = cl.to_markdown(runs, {"muril": {"hi_f1": 0.9, "hi_auc": 0.95, "en_f1": 0.9, "en_auc": 0.95}})
    assert "| muril | hi only |" in text and "| muril | both |" in text
