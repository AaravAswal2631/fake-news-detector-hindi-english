"""The ISOT leakage experiment: why "99% accuracy on ISOT" says almost nothing.

ISOT's real articles are Reuters wire stories, its fake articles come from other websites. The word
"Reuters" (usually in a dateline such as "OSLO (Reuters) -") is in 99.8% of the real ones and 1.3% of the
fake ones. A model can reach near-perfect scores by finding that one word.

Steps (word TF-IDF + Logistic Regression everywhere, setting chosen on validation):
  1. one rule, no learning: "contains Reuters -> real";
  2. train and test inside ISOT (full articles, and only the first 60 words);
  3. the same after deleting "Reuters" and the dateline;
  4. take the ISOT-trained models and test them on our own test split and LIAR2.

Run with:  python -I -m fnd.isot_leakage
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from fnd.build_dataset import load_processed
from fnd.config import load_config, project_path
from fnd.evaluate import compute_metrics, truncate_words
from fnd.train_classical import SPECS, fake_scores, fit_and_select

_DATELINE = re.compile(r"^[^()\-–—]{0,60}\(Reuters\)\s*[-–—]?\s*", re.IGNORECASE)
_REUTERS = re.compile(r"reuters", re.IGNORECASE)


def strip_agency(text: str) -> str:
    """Delete the 'CITY (Reuters) -' dateline and any other mention of Reuters."""
    return re.sub(r"\s+", " ", _REUTERS.sub(" ", _DATELINE.sub("", text))).strip()


def split_isot(isot: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    """70/15/15 random split inside ISOT, stratified by label."""
    train, rest = train_test_split(isot, test_size=0.30, stratify=isot["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=seed)
    return {"train": train, "val": val, "test": test}


def rule_reuters(texts: pd.Series) -> np.ndarray:
    """1 (fake) unless the text mentions Reuters. No learning at all."""
    return (~texts.str.contains("reuters", case=False, regex=False)).astype(int).to_numpy()


def _fit(splits: dict[str, pd.DataFrame], transform: Any, seed: int) -> Any:
    spec = next(s for s in SPECS if s.name == "word_lr")
    train, val = (splits[k].assign(text=transform(splits[k]["text"])) for k in ("train", "val"))
    model, _, _ = fit_and_select(spec, train, val, seed)
    return model


def _score(model: Any, frame: pd.DataFrame, transform: Any) -> dict[str, Any]:
    texts = transform(frame["text"])
    return compute_metrics(frame["label"], model.predict(texts), fake_scores(model, texts))


def top_words(model: Any, n: int = 12) -> dict[str, list[str]]:
    """Words with the largest weights for fake / real in a fitted (TF-IDF, LogisticRegression) pipeline."""
    vec, clf = model.steps[0][1], model.steps[-1][1]
    names, weights = np.array(vec.get_feature_names_out()), clf.coef_[0]
    order = np.argsort(weights)
    return {"fake": names[order[-n:][::-1]].tolist(), "real": names[order[:n]].tolist()}


def run(isot: pd.DataFrame, ours: pd.DataFrame, liar2: pd.DataFrame, seed: int) -> dict[str, Any]:
    """All the numbers for the report."""
    splits = split_isot(isot, seed)
    test = splits["test"]
    rule = rule_reuters(test["text"])
    result: dict[str, Any] = {"rule_reuters": compute_metrics(test["label"], rule, rule.astype(float)),
                              "reuters_share": {"real": round(float(1 - rule_reuters(isot["text"])[isot["label"] == 0].mean()), 4),
                                                "fake": round(float(1 - rule_reuters(isot["text"])[isot["label"] == 1].mean()), 4)},
                              "variants": {}}
    variants = {
        "full articles": lambda s: s,
        "first 60 words": lambda s: truncate_words(s, 60),
        "first 60 words, Reuters removed": lambda s: truncate_words(s, 60).map(strip_agency),
        "full articles, Reuters removed": lambda s: s.map(strip_agency),
    }
    for name, transform in variants.items():
        model = _fit(splits, transform, seed)
        result["variants"][name] = {
            "inside_isot": _score(model, test, transform),
            "our_test_split": _score(model, ours, lambda s: s),
            "liar2": _score(model, liar2, lambda s: s),
            "top_words": top_words(model),
        }
    return result


def to_markdown(r: dict[str, Any]) -> str:
    """Report table."""
    f = lambda m, k: "-" if m.get(k) is None else f"{m[k]:.3f}"  # noqa: E731
    lines = ["# ISOT leakage experiment", "",
             f"Share of articles that mention Reuters: real {r['reuters_share']['real']:.1%}, fake {r['reuters_share']['fake']:.1%}.", "",
             f"**One rule, no learning** (\"mentions Reuters -> real\"), tested on the ISOT test split: accuracy {r['rule_reuters']['accuracy']:.3f}, macro-F1 {r['rule_reuters']['macro_f1']:.3f}.", "",
             "Word TF-IDF + Logistic Regression trained on ISOT only. `inside ISOT` = its own held-out test split; the last columns test the same model on other data.", "",
             "| trained on ISOT as | inside ISOT F1 | our test split F1 | our test AUC | LIAR2 F1 | LIAR2 AUC |", "|---|---|---|---|---|---|"]
    for name, v in r["variants"].items():
        lines.append(f"| {name} | {f(v['inside_isot'], 'macro_f1')} | {f(v['our_test_split'], 'macro_f1')} | {f(v['our_test_split'], 'roc_auc')} | {f(v['liar2'], 'macro_f1')} | {f(v['liar2'], 'roc_auc')} |")
    lines += ["", "## Words the ISOT models rely on most", "", "| trained as | towards FAKE | towards REAL |", "|---|---|---|"]
    for name, v in r["variants"].items():
        lines.append(f"| {name} | {', '.join(v['top_words']['fake'][:8])} | {', '.join(v['top_words']['real'][:8])} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the experiment on the processed data and write reports/isot_leakage.md."""
    sys.stdout.reconfigure(encoding="utf-8")
    seed = load_config()["seed"]
    result = run(load_processed("eval_isot"), load_processed("test"), load_processed("eval_liar2"), seed)
    reports = project_path("reports")
    (reports / "isot_leakage.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    text = to_markdown(result)
    (reports / "isot_leakage.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
