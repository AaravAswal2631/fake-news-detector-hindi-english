"""Error-analysis helpers on a hand-made table. CPU only."""

from __future__ import annotations

import pandas as pd

from fnd import error_analysis as ea


def table() -> pd.DataFrame:
    rows = [  # label, p_mean, language, source, text
        (0, 0.9, "en", "a", "real news one two three four five six seven eight nine ten"),
        (0, 0.2, "en", "a", "real news calm"),
        (0, 0.6, "en", "b", "real news again"),
        (1, 0.1, "en", "b", "fake claim viral"),
        (1, 0.8, "hi", "c", "फर्जी दावा वायरल"),
        (1, 0.3, "hi", "c", "फर्जी दावा फिर"),
    ]
    df = pd.DataFrame(rows, columns=["label", "p_mean", "language", "source", "text"])
    df["p_min"], df["p_max"] = df["p_mean"] - 0.05, df["p_mean"] + 0.05
    df["pred"] = (df["p_mean"] >= 0.5).astype(int)
    df["words"] = df["text"].str.split().str.len()
    return df


def test_breakdown_counts_each_kind_of_error() -> None:
    b = ea.breakdown(table(), ["language"]).set_index("language")
    assert b.loc["en", "n"] == 4 and b.loc["en", "real_called_fake"] == 2 / 3 and b.loc["en", "fake_called_real"] == 1.0
    assert b.loc["hi", "accuracy"] == 0.5


def test_confident_errors_are_ordered_by_confidence() -> None:
    fp = ea.confident_errors(table(), "real_called_fake", 5)
    assert fp["p_mean"].tolist() == [0.9, 0.6]
    fn = ea.confident_errors(table(), "fake_called_real", 5)
    assert fn["p_mean"].tolist() == [0.1, 0.3]


def test_length_buckets_cover_every_text() -> None:
    assert ea.by_length(table())["n"].sum() == 6


def test_log_odds_finds_the_word_that_distinguishes_the_groups() -> None:
    group = pd.Series(["video viral claim"] * 10)
    rest = pd.Series(["news today report"] * 10 + ["video report"])
    assert ea.log_odds_words(group, rest, n=1, min_count=5)[0][0] in {"viral", "claim"}


def test_markdown_examples_show_language_source_and_text() -> None:
    lines = ea._examples(table().head(1))
    assert lines[0].startswith("- [en/a") and "real news one" in lines[0]
