"""ISOT leakage helpers on made-up articles. CPU only."""

from __future__ import annotations

import pandas as pd
import pytest

from fnd import isot_leakage as il


@pytest.mark.parametrize("raw, expected", [
    ("OSLO (Reuters) - The body of a man was found", "The body of a man was found"),
    ("DENPASAR, Indonesia (Reuters) - Police are hunting a suspect", "Police are hunting a suspect"),
    ("Police said, according to Reuters, that nothing happened", "Police said, according to , that nothing happened"),
    ("No agency here at all", "No agency here at all"),
    ("WASHINGTON (REUTERS) – Congress voted", "Congress voted"),
])
def test_strip_agency(raw: str, expected: str) -> None:
    assert il.strip_agency(raw) == expected
    assert "reuters" not in il.strip_agency(raw).lower()


def test_rule_reuters_is_one_for_texts_without_the_word() -> None:
    assert il.rule_reuters(pd.Series(["A (Reuters) - x", "plain text", "REUTERS said"])).tolist() == [0, 1, 0]


def make_isot(n: int = 400) -> pd.DataFrame:
    rows = []
    for i in range(n):
        fake = i % 2
        text = (f"you will not believe what the left did today number {i}" if fake else f"CITY (Reuters) - The ministry said on Monday item {i}")
        rows.append({"id": str(i), "text": text, "label": fake, "language": "en", "source": "isot", "origin": "x", "split": "x"})
    return pd.DataFrame(rows)


def test_split_is_disjoint_and_stratified() -> None:
    s = il.split_isot(make_isot(), 42)
    ids = [set(s[k]["id"]) for k in ("train", "val", "test")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert sum(len(i) for i in ids) == 400
    assert abs(s["train"]["label"].mean() - 0.5) < 0.02


def test_whole_experiment_runs_and_the_rule_is_perfect_on_toy_data() -> None:
    other = make_isot(100).assign(text=lambda d: d["text"].str.replace("(Reuters)", "(AP)", regex=False))
    r = il.run(make_isot(), other, other, 42)
    assert r["rule_reuters"]["accuracy"] == 1.0 and r["reuters_share"] == {"real": 1.0, "fake": 0.0}
    assert set(r["variants"]) == {"full articles", "first 60 words", "first 60 words, Reuters removed", "full articles, Reuters removed"}
    assert "Reuters" in il.to_markdown(r)
