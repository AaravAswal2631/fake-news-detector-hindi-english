"""Leave-one-source-out (LOSO): the direct test of "did the model learn the text or the dataset?".

For each source we train on all OTHER sources and test on the source that was held out, which the
model has never seen in any form (every row of it: train, validation and test rows alike).
If the score collapses compared with the normal test split, the model was leaning on the source.

Limit to keep in mind: most sources contain only one label (IFND and BSAkash are all real,
ClaimReview is 94% fake), so for them we can only measure "how many did it get right", not a
full F1 score. Only the two Constraint datasets contain both labels.

Run with:  python -I -m fnd.loso [--model muril|xlmr] [--seed 42]
           (without --model: the model with the higher mean validation macro-F1 in the main runs)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from fnd.build_dataset import load_processed
from fnd.config import load_config, project_path
from fnd.evaluate import compute_metrics, group_metrics

SOURCES = ("constraint_hi", "constraint_en", "claimreview", "bsakash_real", "ifnd")


def split_for_holdout(data: dict[str, pd.DataFrame], source: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train, val, held_out): the first two have no row from `source`; held_out is ALL rows of it."""
    train, val = (data[k][data[k]["source"] != source] for k in ("train", "val"))
    held = pd.concat([data[k][data[k]["source"] == source] for k in ("train", "val", "test")], ignore_index=True)
    if held.empty:
        raise ValueError(f"no rows for source {source!r}")
    return train, val, held


def held_out_metrics(held: pd.DataFrame, pred: Any, score: Any) -> dict[str, Any]:
    """Overall numbers, plus per language when the source has more than one."""
    out = compute_metrics(held["label"], pred, score)
    if held["language"].nunique() > 1:
        out["by_language"] = group_metrics(held, pred, score, "language")
    return out


def run_transformer(key: str, source: str, seed: int, data: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Fine-tune `key` without `source` and test on `source`."""
    from fnd.train_transformer import free_gpu, score_frame, train_model

    train, val, held = split_for_holdout(data, source)
    model, tokenizer, history = train_model(key, train, val, seed)
    score = score_frame(model, tokenizer, held)
    result = {"model": key, "held_out": source, "seed": seed, "train_rows": len(train), "history": history,
              "held_out_metrics": held_out_metrics(held, (score >= 0.5).astype(int), score)}
    free_gpu(model)
    return result


def run_classical(source: str, data: dict[str, pd.DataFrame], seed: int) -> dict[str, Any]:
    """The same experiment with the best classical baseline (character n-grams + Linear SVM)."""
    from fnd.train_classical import SPECS, fake_scores, fit_and_select

    spec = next(s for s in SPECS if s.name == "char_svm")
    train, val, held = split_for_holdout(data, source)
    model, value, _ = fit_and_select(spec, train, val, seed)
    pred, score = model.predict(held["text"]), fake_scores(model, held["text"])
    return {"model": "char_svm", "held_out": source, "seed": seed, "train_rows": len(train), "setting": value,
            "held_out_metrics": held_out_metrics(held, pred, score)}


def pick_better_model(report_dir: Path | None = None) -> str:
    """The transformer with the higher mean VALIDATION macro-F1 over its main runs (decided before looking at LOSO)."""
    report_dir = report_dir or project_path("reports") / "transformers"
    scores: dict[str, list[float]] = {}
    for path in report_dir.glob("*_seed*.json"):
        run = json.loads(path.read_text(encoding="utf-8"))
        if path.stem.startswith(run["model"] + "_seed"):
            scores.setdefault(run["model"], []).append(run["val"]["macro_f1"])
    if not scores:
        raise FileNotFoundError("no finished main runs in reports/transformers; run fnd.train_transformer first")
    return max(scores, key=lambda k: sum(scores[k]) / len(scores[k]))


def _cell(m: dict[str, Any], key: str) -> str:
    return "-" if m.get(key) is None else f"{m[key]:.3f}"


def to_markdown(transformer: dict[str, dict[str, Any]], classical: dict[str, dict[str, Any]], seen: dict[str, float | None], model_key: str) -> str:
    """One row per held-out source."""
    lines = ["# Leave-one-source-out", "",
             f"Model: {model_key} (one seed) and the best classical baseline (char n-gram + Linear SVM). Each row: trained WITHOUT that source, tested on all of it.", "",
             "`seen` = the same transformer's accuracy on that source's test rows when the source WAS in training (from the main run). "
             "A big drop from `seen` to `unseen` means the model relied on the source. For one-label sources accuracy equals recall of that label; "
             "macro-F1 and AUC exist only where both labels are present.", "",
             "| held-out source | rows | fake share | seen (acc) | unseen acc | unseen macro-F1 | unseen AUC | classical unseen acc | classical unseen macro-F1 |", "|---|---|---|---|---|---|---|---|---|"]
    for source, r in transformer.items():
        m, c = r["held_out_metrics"], classical.get(source, {}).get("held_out_metrics", {})
        seen_acc = seen.get(source)
        lines.append(f"| {source} | {m['n']} | {m['fake_share']:.2f} | {'-' if seen_acc is None else f'{seen_acc:.3f}'} | {m['accuracy']:.3f} | {_cell(m, 'macro_f1')} | {_cell(m, 'roc_auc')} | "
                     f"{_cell(c, 'accuracy')} | {_cell(c, 'macro_f1')} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    """Run LOSO for every source and write reports/loso_results.md."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=sorted(load_config()["transformers"]))
    parser.add_argument("--seed", type=int, default=load_config()["seed"])
    parser.add_argument("--classical-only", action="store_true", help="skip the transformer (fast; for a first look)")
    args = parser.parse_args(argv)
    data = {k: load_processed(k) for k in ("train", "val", "test")}
    key = args.model or pick_better_model()
    out_dir = project_path("reports") / "loso"
    out_dir.mkdir(exist_ok=True)
    print(f"LOSO with {key}, seed {args.seed}", flush=True)

    classical, transformer = {}, {}
    for source in SOURCES:
        classical[source] = run_classical(source, data, args.seed)
        (out_dir / f"char_svm_{source}.json").write_text(json.dumps(classical[source], indent=2), encoding="utf-8")
        print(f"classical, held out {source}: {classical[source]['held_out_metrics']['accuracy']}", flush=True)
    if not args.classical_only:
        for source in SOURCES:
            path = out_dir / f"{key}_{source}_seed{args.seed}.json"
            if path.exists():                                      # finished earlier: resume instead of retraining
                transformer[source] = json.loads(path.read_text(encoding="utf-8"))
                continue
            transformer[source] = run_transformer(key, source, args.seed, data)
            path.write_text(json.dumps(transformer[source], indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"{key}, held out {source}: {transformer[source]['held_out_metrics']['accuracy']}", flush=True)
        main_run = project_path("reports") / "transformers" / f"{key}_seed{args.seed}.json"
        seen: dict[str, float | None] = {}
        if main_run.exists():
            by_source = json.loads(main_run.read_text(encoding="utf-8"))["test_by_source"]
            seen = {s: by_source.get(s, {}).get("accuracy") for s in SOURCES}
        text = to_markdown(transformer, classical, seen, key)
        (project_path("reports") / "loso_results.md").write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
