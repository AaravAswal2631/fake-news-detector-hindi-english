"""Cross-lingual test: train on one language only, test on the other.

If the models really understood "fake vs real" in a language-independent way, a model trained only on
Hindi would still work on English (MuRIL and XLM-R are multilingual). If it learned the style of Hindi
sources, it will not. Both directions are run, for MuRIL, XLM-R and the best classical baseline.

Caution when reading the numbers: the two languages come from different datasets (only the fact-checker
feed ClaimReview has both), so a drop mixes "different language" with "different sources".

Run with:  python -I -m fnd.crosslingual [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import pandas as pd

from fnd.build_dataset import load_processed
from fnd.config import load_config, project_path
from fnd.evaluate import compute_metrics

LANGUAGES = ("hi", "en")


def language_split(data: dict[str, pd.DataFrame], train_lang: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """(train, val, {language: test rows}) with training and validation limited to `train_lang`."""
    train, val = (data[k][data[k]["language"] == train_lang] for k in ("train", "val"))
    tests = {lang: data["test"][data["test"]["language"] == lang] for lang in LANGUAGES}
    if train.empty or any(t.empty for t in tests.values()):
        raise ValueError(f"missing rows for language {train_lang!r}")
    return train, val, tests


def _measure(frames: dict[str, pd.DataFrame], predict: Any, threshold: float) -> dict[str, Any]:
    """Metrics per test language; `predict(frame)` returns a fake-ness score, "fake" means score >= threshold."""
    out = {}
    for lang, frame in frames.items():
        score = predict(frame)
        out[lang] = compute_metrics(frame["label"], (score >= threshold).astype(int), score)
    return out


def run_transformer(key: str, train_lang: str, seed: int, data: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Fine-tune on one language, test on both."""
    from fnd.train_transformer import free_gpu, score_frame, train_model

    train, val, tests = language_split(data, train_lang)
    model, tokenizer, history = train_model(key, train, val, seed)
    result = {"model": key, "trained_on": train_lang, "seed": seed, "train_rows": len(train), "history": history,
              "tests": _measure(tests, lambda f: score_frame(model, tokenizer, f), 0.5)}
    free_gpu(model)
    return result


def run_classical(train_lang: str, seed: int, data: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """The same with character n-grams + Linear SVM."""
    from fnd.train_classical import SPECS, fake_scores, fit_and_select

    train, val, tests = language_split(data, train_lang)
    model, value, _ = fit_and_select(next(s for s in SPECS if s.name == "char_svm"), train, val, seed)
    return {"model": "char_svm", "trained_on": train_lang, "seed": seed, "train_rows": len(train), "setting": value,
            "tests": _measure(tests, lambda f: fake_scores(model, f["text"]), 0.0)}   # SVM margin: 0 is the boundary


def to_markdown(results: list[dict[str, Any]], both: dict[str, dict[str, float]]) -> str:
    """Table: model x training language -> macro-F1 / AUC on Hindi and English test rows."""
    lines = ["# Cross-lingual test", "",
             "Trained on one language only, tested on the test rows of each language (one seed). `both` = the normal model trained on Hindi + English (main runs, seed-averaged for transformers).", "",
             "| model | trained on | Hindi test F1 | Hindi AUC | English test F1 | English AUC |", "|---|---|---|---|---|---|"]
    for r in results:
        t = r["tests"]
        lines.append(f"| {r['model']} | {r['trained_on']} only | {t['hi']['macro_f1']:.3f} | {t['hi']['roc_auc']:.3f} | {t['en']['macro_f1']:.3f} | {t['en']['roc_auc']:.3f} |")
    for name, v in both.items():
        lines.append(f"| {name} | both | {v['hi_f1']:.3f} | {v['hi_auc']:.3f} | {v['en_f1']:.3f} | {v['en_auc']:.3f} |")
    return "\n".join(lines) + "\n"


def reference_runs() -> dict[str, dict[str, float]]:
    """Per-language scores of the normal (both-language) runs, read from the earlier reports."""
    out: dict[str, dict[str, float]] = {}
    for key in ("muril", "xlmr"):
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((project_path("reports") / "transformers").glob(f"{key}_seed*.json"))]
        if runs:
            mean = lambda lang, m: sum(r["test_by_language"][lang][m] for r in runs) / len(runs)  # noqa: E731
            out[key] = {"hi_f1": mean("hi", "macro_f1"), "hi_auc": mean("hi", "roc_auc"), "en_f1": mean("en", "macro_f1"), "en_auc": mean("en", "roc_auc")}
    classical = project_path("reports") / "classical_metrics.json"
    if classical.exists():
        c = json.loads(classical.read_text(encoding="utf-8"))["char_svm"]["test_by_language"]
        out["char_svm"] = {"hi_f1": c["hi"]["macro_f1"], "hi_auc": c["hi"]["roc_auc"], "en_f1": c["en"]["macro_f1"], "en_auc": c["en"]["roc_auc"]}
    return out


def main(argv: list[str] | None = None) -> None:
    """Run all cross-lingual experiments and write reports/crosslingual.md."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=load_config()["seed"])
    parser.add_argument("--classical-only", action="store_true")
    args = parser.parse_args(argv)
    data = {k: load_processed(k) for k in ("train", "val", "test")}
    out_dir = project_path("reports") / "crosslingual"
    out_dir.mkdir(exist_ok=True)
    results: list[dict[str, Any]] = []
    jobs = [("char_svm", lang) for lang in LANGUAGES] + ([] if args.classical_only else [(k, lang) for k in ("muril", "xlmr") for lang in LANGUAGES])
    for key, lang in jobs:
        path = out_dir / f"{key}_{lang}_seed{args.seed}.json"
        if path.exists():                                         # finished earlier: resume
            results.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        r = run_classical(lang, args.seed, data) if key == "char_svm" else run_transformer(key, lang, args.seed, data)
        path.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        results.append(r)
        print(f"{key} trained on {lang}: Hindi F1 {r['tests']['hi']['macro_f1']}  English F1 {r['tests']['en']['macro_f1']}", flush=True)
    text = to_markdown(results, reference_runs())
    (project_path("reports") / "crosslingual.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
