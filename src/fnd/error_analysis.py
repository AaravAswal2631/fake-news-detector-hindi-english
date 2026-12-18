"""Where does the model go wrong, and how? (Uses the average of the six fine-tuned models.)

Terms: a "false positive" here is a REAL text called fake; a "false negative" is a FAKE text called real.
A "confident error" is a wrong answer given with a high probability by the ensemble.

Run with:  python -I -m fnd.error_analysis
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fnd.build_dataset import load_processed
from fnd.calibration import RUNS, load_scores
from fnd.config import project_path
from fnd.text import TOKEN_PATTERN

_TOKEN = re.compile(TOKEN_PATTERN)
LENGTH_BUCKETS = [(0, 8, "up to 8 words"), (9, 15, "9-15"), (16, 30, "16-30"), (31, 10**6, "over 30")]


def ensemble_frame(name: str, processed: pd.DataFrame, base: Path, runs: list[str] = RUNS) -> pd.DataFrame:
    """One row per text: our columns plus the ensemble's mean P(fake) and the lowest/highest of the six models."""
    y, matrix, ids = load_scores(runs, name, base)
    scores = pd.DataFrame({"id": ids, "p_mean": matrix.mean(axis=0), "p_min": matrix.min(axis=0), "p_max": matrix.max(axis=0)})
    merged = processed.merge(scores, on="id", how="inner", validate="one_to_one")
    if len(merged) != len(processed) or not (merged["label"].to_numpy() == y[pd.Index(ids).get_indexer(merged["id"])]).all():
        raise ValueError(f"predictions of {name} do not match the processed file")
    merged["pred"] = (merged["p_mean"] >= 0.5).astype(int)
    merged["words"] = merged["text"].str.split().str.len()
    return merged


def breakdown(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Per group: size, accuracy, share of real texts called fake, share of fake texts called real."""
    rows = []
    for key, g in df.groupby(by):
        real, fake = g[g["label"] == 0], g[g["label"] == 1]
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), "n": len(g), "accuracy": (g["pred"] == g["label"]).mean(),
                     "real_called_fake": (real["pred"] == 1).mean() if len(real) else np.nan, "fake_called_real": (fake["pred"] == 0).mean() if len(fake) else np.nan})
    return pd.DataFrame(rows)


def by_length(df: pd.DataFrame) -> pd.DataFrame:
    """Accuracy by text length."""
    rows = []
    for low, high, name in LENGTH_BUCKETS:
        g = df[df["words"].between(low, high)]
        if len(g):
            rows.append({"length": name, "n": len(g), "accuracy": (g["pred"] == g["label"]).mean()})
    return pd.DataFrame(rows)


def confident_errors(df: pd.DataFrame, kind: str, n: int) -> pd.DataFrame:
    """The n most confident mistakes: kind 'real_called_fake' or 'fake_called_real'."""
    if kind == "real_called_fake":
        return df[(df["label"] == 0) & (df["pred"] == 1)].sort_values("p_mean", ascending=False).head(n)
    return df[(df["label"] == 1) & (df["pred"] == 0)].sort_values("p_mean").head(n)


def log_odds_words(group: pd.Series, rest: pd.Series, n: int = 10, min_count: int = 5) -> list[tuple[str, float]]:
    """Words much more common in `group` texts than in `rest` texts (smoothed log odds)."""
    a = Counter(w for t in group for w in set(_TOKEN.findall(t.casefold())))
    b = Counter(w for t in rest for w in set(_TOKEN.findall(t.casefold())))
    na, nb = max(len(group), 1), max(len(rest), 1)
    scored = [(w, math.log((c + 1) / (na + 2)) - math.log((b[w] + 1) / (nb + 2))) for w, c in a.items() if c >= min_count]
    return sorted(scored, key=lambda x: -x[1])[:n]


def _fmt_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def _examples(df: pd.DataFrame) -> list[str]:
    return [f"- [{r.language}/{r.source}, ensemble P(fake)={r.p_mean:.3f}, models {r.p_min:.2f}-{r.p_max:.2f}] {r.text[:230]}" for r in df.itertuples()]


def analyse(base: Path, processed: dict[str, pd.DataFrame], examples: int = 12) -> dict[str, Any]:
    """Tables and examples for the report."""
    test, liar2 = (ensemble_frame(n, processed[n if n == "test" else "eval_liar2"], base) for n in ("test", "liar2"))
    res: dict[str, Any] = {
        "test_by_language_source": breakdown(test, ["language", "source"]),
        "test_by_length": by_length(test),
        "liar2_by_length": by_length(liar2),
        "liar2_overall": breakdown(liar2.assign(all="all"), ["all"]),
        "test_real_called_fake": confident_errors(test, "real_called_fake", examples),
        "test_fake_called_real": confident_errors(test, "fake_called_real", examples),
        "liar2_real_called_fake": confident_errors(liar2, "real_called_fake", examples),
        "liar2_fake_called_real": confident_errors(liar2, "fake_called_real", examples),
    }
    wrong = test[test["pred"] != test["label"]]
    res["counts"] = {"test_errors": int(len(wrong)), "test_n": int(len(test)),
                     "all_six_models_wrong": int(((test["p_min"] >= 0.5) & (test["label"] == 0)).sum() + ((test["p_max"] < 0.5) & (test["label"] == 1)).sum())}
    res["words_test_real_called_fake"] = log_odds_words(test.loc[(test.label == 0) & (test.pred == 1), "text"], test.loc[(test.label == 0) & (test.pred == 0), "text"])
    res["words_test_fake_called_real"] = log_odds_words(test.loc[(test.label == 1) & (test.pred == 0), "text"], test.loc[(test.label == 1) & (test.pred == 1), "text"])
    res["words_liar2_real_called_fake"] = log_odds_words(liar2.loc[(liar2.label == 0) & (liar2.pred == 1), "text"], liar2.loc[(liar2.label == 0) & (liar2.pred == 0), "text"])
    return res


def to_markdown(r: dict[str, Any]) -> str:
    """The report."""
    c = r["counts"]
    words = lambda key: ", ".join(f"{w} ({s:.1f})" for w, s in r[key])  # noqa: E731
    lines = ["# Error analysis (ensemble of the six fine-tuned models)", "",
             f"On our test split {c['test_errors']} of {c['test_n']} texts are wrong; {c['all_six_models_wrong']} of those are wrong in **all six** models "
             "(strong candidates for label noise or genuinely ambiguous texts).", "",
             "## Our test split by language and source", "", _fmt_table(r["test_by_language_source"]), "",
             "## Accuracy by text length", "", "Our test split:", "", _fmt_table(r["test_by_length"]), "", "LIAR2:", "", _fmt_table(r["liar2_by_length"]), "",
             "## LIAR2 overall (other source)", "", _fmt_table(r["liar2_overall"]), "",
             "## Words typical of the mistakes (log-odds vs correct answers of the same true label)", "",
             f"- Test, REAL called fake: {words('words_test_real_called_fake')}", f"- Test, FAKE called real: {words('words_test_fake_called_real')}",
             f"- LIAR2, REAL called fake: {words('words_liar2_real_called_fake')}", "",
             "## Most confident mistakes (examples)", ""]
    for key, title in (("test_real_called_fake", "Test split: REAL called fake"), ("test_fake_called_real", "Test split: FAKE called real"),
                       ("liar2_real_called_fake", "LIAR2: REAL called fake"), ("liar2_fake_called_real", "LIAR2: FAKE called real")):
        lines += [f"### {title}", "", *_examples(r[key]), ""]
    return "\n".join(lines)


def main() -> None:
    """Write reports/error_analysis.md."""
    sys.stdout.reconfigure(encoding="utf-8")
    base = project_path("models") / "transformers"
    processed = {"test": load_processed("test"), "eval_liar2": load_processed("eval_liar2")}
    text = to_markdown(analyse(base, processed))
    (project_path("reports") / "error_analysis.md").write_text(text, encoding="utf-8")
    print(text[:3000])


if __name__ == "__main__":
    main()
