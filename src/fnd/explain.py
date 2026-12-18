"""Which words made the model say "fake" or "real"?

Two methods, compared with the same test:
  occlusion  take every distinct word out in turn and see how much the model's answer changes. Deterministic,
             needs one model call per distinct word, ignores interactions between words.
  LIME       (Ribeiro et al. 2016) take random subsets of words out, then fit a small linear model to the answers.
             Handles some interactions, but is random and needs hundreds of model calls.

"Weight" below is measured on the log-odds scale: gap = log(P(fake) / P(real)). A positive weight means the word
pushes the model towards FAKE, a negative one towards REAL. (Raw probabilities are squashed near 0 and 1, so
changes there would look tiny for confident answers.)

Faithfulness test ("does the explanation point at words the model really uses?"): delete the k words an explanation
rates as most supportive of the model's answer and measure how much the model's log-odds towards that answer drop;
compare with deleting k random words. A good explanation should drop the answer much more than random deletion.

Run with:  python -I -m fnd.explain          (evaluates both methods on 200 test texts; about 10 minutes on the GPU)
"""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from fnd.build_dataset import load_processed
from fnd.calibration import logit
from fnd.config import load_config, project_path
from fnd.predict import Detector
from fnd.text import TOKEN_PATTERN

_WORD = re.compile(TOKEN_PATTERN)
LIME_SOFTEN = 4.0          # LIME is given sigmoid(gap / 4): keeps confident answers away from 0 and 1 so changes stay visible


@dataclass(frozen=True)
class Attribution:
    """One word and its push on the model's log-odds (positive = towards fake)."""

    word: str
    weight: float


def word_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, word) for every word, Hindi words kept whole."""
    return [(m.start(), m.end(), m.group()) for m in _WORD.finditer(text)]


def remove_words(text: str, words: set[str]) -> str:
    """The text without every occurrence of the given words (compared case-insensitively); spaces tidied."""
    drop = {w.casefold() for w in words}
    pieces, last = [], 0
    for start, end, word in word_spans(text):
        if word.casefold() in drop:
            pieces.append(text[last:start])
            last = end
    pieces.append(text[last:])
    return re.sub(r"\s+", " ", "".join(pieces)).strip()


def distinct_words(text: str) -> list[str]:
    """Words in order of first appearance, one entry per word (case-insensitive)."""
    seen: dict[str, str] = {}
    for _, _, word in word_spans(text):
        seen.setdefault(word.casefold(), word)
    return list(seen.values())


def log_odds(det: Any, texts: list[str]) -> np.ndarray:
    """log(P(fake)/P(real)) for each text."""
    return logit(np.asarray(det.probabilities(texts), dtype=float))


def occlusion(det: Any, text: str) -> list[Attribution]:
    """Weight of a word = log-odds with the word - log-odds without it."""
    words = distinct_words(text)
    if not words:
        return []
    gaps = log_odds(det, [text] + [remove_words(text, {w}) for w in words])
    return sorted((Attribution(w, float(gaps[0] - g)) for w, g in zip(words, gaps[1:])), key=lambda a: -abs(a.weight))


def lime_explain(det: Any, text: str, num_samples: int = 300, num_features: int = 10, seed: int = 42, soften: float = LIME_SOFTEN) -> list[Attribution]:
    """LIME with Hindi-safe word splitting. The weights are LIME's, on the softened-probability scale (same sign convention)."""
    from lime.lime_text import LimeTextExplainer

    def classifier(texts: list[str]) -> np.ndarray:
        fake = 1.0 / (1.0 + np.exp(-log_odds(det, [t if t.strip() else "." for t in texts]) / soften))
        return np.column_stack([1.0 - fake, fake])

    explainer = LimeTextExplainer(class_names=["real", "fake"], split_expression=lambda s: [w for _, _, w in word_spans(s)], bow=True, random_state=seed)
    explanation = explainer.explain_instance(text, classifier, labels=(1,), num_features=num_features, num_samples=num_samples)
    return sorted((Attribution(w, float(v)) for w, v in explanation.as_list(label=1)), key=lambda a: -abs(a.weight))


METHODS: dict[str, Callable[..., list[Attribution]]] = {"occlusion": occlusion, "lime": lime_explain}


def deletion_drop(det: Any, text: str, remove: list[str]) -> tuple[float, bool]:
    """How far deleting `remove` lowers the model's log-odds towards ITS OWN answer, and whether the answer flips."""
    full, cut = log_odds(det, [text, remove_words(text, set(remove))])
    side = 1.0 if full >= 0 else -1.0
    return float(side * (full - cut)), bool(side * cut < 0)


DRIVER_THRESHOLD = 0.3     # log-odds: if no single word moves the model's answer by at least this much, there is no clear driver


def has_clear_driver(attributions: list[Attribution], threshold: float = DRIVER_THRESHOLD) -> bool:
    """True if at least one single word moves the model's log-odds by `threshold` or more (needs occlusion weights)."""
    return any(abs(a.weight) >= threshold for a in attributions)


def faithfulness(det: Any, texts: list[str], method: str, k: int = 3, n_random: int = 5, seed: int = 42) -> dict[str, Any]:
    """Mean drop and flip rate when deleting the method's top-k supporting words vs k random words.

    Texts where the explanation names no supporting word are skipped (counted in `n_skipped`). Results are also given for
    the texts with a clear single-word driver (see `has_clear_driver`, always judged with occlusion weights).
    """
    rng = np.random.default_rng(seed)
    explained: list[tuple[float, bool, bool]] = []
    random_: list[tuple[float, bool, bool]] = []
    seconds, skipped = 0.0, 0
    for text in texts:
        words = distinct_words(text)
        if len(words) <= k:
            continue
        gap = float(log_odds(det, [text])[0])
        side = 1.0 if gap >= 0 else -1.0
        started = time.perf_counter()
        attributions = METHODS[method](det, text)
        seconds += time.perf_counter() - started
        clear = has_clear_driver(attributions if method == "occlusion" else occlusion(det, text))
        supporting = [a.word for a in sorted(attributions, key=lambda a: -side * a.weight) if side * a.weight > 0][:k]
        if not supporting:
            skipped += 1
            continue
        explained.append((*deletion_drop(det, text, supporting), clear))
        random_.extend((*deletion_drop(det, text, list(rng.choice(words, size=k, replace=False))), clear) for _ in range(n_random))
    if not explained:
        raise ValueError("no text was long enough to evaluate")

    def mean(rows: list[tuple[float, bool, bool]], column: int, only_clear: bool = False) -> float:
        picked = [r[column] for r in rows if r[2] or not only_clear]
        return round(float(np.mean(picked)), 3) if picked else float("nan")

    return {"method": method, "k": k, "n_texts": len(explained), "n_skipped": skipped, "seconds_per_explanation": round(seconds / len(explained), 3),
            "share_clear_driver": round(float(np.mean([r[2] for r in explained])), 3),
            "mean_drop_explained": mean(explained, 0), "flip_rate_explained": mean(explained, 1), "mean_drop_random": mean(random_, 0), "flip_rate_random": mean(random_, 1),
            "mean_drop_explained_clear": mean(explained, 0, True), "flip_rate_explained_clear": mean(explained, 1, True),
            "mean_drop_random_clear": mean(random_, 0, True), "flip_rate_random_clear": mean(random_, 1, True)}


def stability(det: Any, texts: list[str], method: str, top: int = 5, seeds: tuple[int, int] = (1, 2)) -> float:
    """Mean overlap (Jaccard) of the top-`top` words between two runs with different random seeds (1.0 = identical)."""
    scores = []
    for text in texts:
        sets = [{a.word.casefold() for a in lime_explain(det, text, seed=s)[:top]} for s in seeds] if method == "lime" else [{a.word.casefold() for a in occlusion(det, text)[:top]}] * 2
        if sets[0] | sets[1]:
            scores.append(len(sets[0] & sets[1]) / len(sets[0] | sets[1]))
    return round(float(np.mean(scores)), 3)


def sample_texts(n_per_group: int, seed: int) -> pd.DataFrame:
    """Balanced sample of the test split: n per (language, label)."""
    test = load_processed("test")
    test = test[test["text"].str.split().str.len() >= 6]
    parts = [g.sample(min(n_per_group, len(g)), random_state=seed) for _, g in test.groupby(["language", "label"])]
    return pd.concat(parts, ignore_index=True)


def to_markdown(rows: list[dict[str, Any]], stab: dict[str, float], examples: list[str]) -> str:
    """Report."""
    lines = ["# Explanation methods compared", "",
             "Deleting the k=3 words each method calls most supportive of the model's answer, vs deleting 3 random words. `drop` = fall in the model's log-odds towards its own answer "
             "(bigger = the explanation found words the model really relies on). `flips` = share of texts whose answer changes. "
             f"`clear driver` = texts where at least one single word moves the log-odds by {DRIVER_THRESHOLD} or more; for the rest the model relies on many redundant cues and no word stands out.", "",
             "| method | texts (skipped) | clear driver | drop explained / random | flips explained / random | seconds per explanation | top-5 stability across seeds |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['method']} | {r['n_texts']} ({r['n_skipped']}) | {r['share_clear_driver']:.1%} | {r['mean_drop_explained']:.2f} / {r['mean_drop_random']:.2f} | "
                     f"{r['flip_rate_explained']:.1%} / {r['flip_rate_random']:.1%} | {r['seconds_per_explanation']} | {stab[r['method']]} |")
    lines += ["", "Only the texts with a clear single-word driver:", "", "| method | drop explained / random | flips explained / random |", "|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['method']} | {r['mean_drop_explained_clear']:.2f} / {r['mean_drop_random_clear']:.2f} | {r['flip_rate_explained_clear']:.1%} / {r['flip_rate_random_clear']:.1%} |")
    return "\n".join(lines + ["", "## Examples (weights: positive = towards fake)", "", *examples]) + "\n"


def main() -> None:
    """Evaluate both methods on a balanced sample and write reports/explanation_eval.md."""
    sys.stdout.reconfigure(encoding="utf-8")
    seed = load_config()["seed"]
    det = Detector()
    sample = sample_texts(50, seed)
    texts = sample["text"].tolist()
    rows = [faithfulness(det, texts, m, seed=seed) for m in METHODS]
    stab = {m: stability(det, texts[:40], m) for m in METHODS}
    (project_path("reports") / "explanation_eval.json").write_text(json.dumps({"rows": rows, "stability": stab}, indent=2), encoding="utf-8")   # save the slow part first
    examples = []
    for _, r in sample.groupby(["language", "label"]).head(1).iterrows():
        for m in METHODS:
            top = ", ".join(f"{a.word} ({a.weight:+.2f})" for a in METHODS[m](det, r["text"])[:6])
            examples.append(f"- [{r['language']}, true label {'fake' if r['label'] else 'real'}, {m}] {r['text'][:140]}\n  -> {top}")
    text = to_markdown(rows, stab, examples)
    (project_path("reports") / "explanation_eval.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
