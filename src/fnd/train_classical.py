"""Stage 3: classical baselines (no neural networks, all run on a CPU in minutes).

Run with:  python -I -m fnd.train_classical

Every model is trained on the training split. Its one setting (regularisation strength)
is picked on the validation split. The test split and the outside datasets (LIAR2, X-Fact
Hindi, ISOT) are only used for the final report.

Models (the first two are not "real" models: they show what scores come for free):
  majority          always answers the most common label
  style_only        sees only length, capitals, punctuation (no words at all)
  word_lr           word 1-2-grams (TF-IDF) + Logistic Regression
  word_lr_stop      the same with stop words removed (an ablation)
  word_svm          word 1-2-grams + Linear SVM
  char_lr, char_svm character 2-5-grams (TF-IDF) + the same two classifiers
  word_nb, char_nb  the same features + Complement Naive Bayes
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC

from fnd.audit import style_features
from fnd.build_dataset import load_processed
from fnd.config import PROJECT_ROOT, load_config, project_path, set_seed
from fnd.evaluate import compute_metrics, group_metrics, source_majority_baseline, truncate_words
from fnd.stopwords import stopword_list
from fnd.text import TOKEN_PATTERN

CROSS_SETS = {"liar2": "eval_liar2", "xfact_hi": "eval_xfact_hi", "isot": "eval_isot"}
ISOT_WORDS = 60  # ISOT articles are long; the models are trained on short texts, so use the opening


def style_array(texts: Any) -> np.ndarray:
    """Writing-style numbers for each text (a module-level function so the model can be saved)."""
    return style_features(pd.Series(list(texts))).to_numpy()


def word_vectoriser(stop: bool = False) -> TfidfVectorizer:
    """Word 1-2-grams with TF-IDF weights. Our token pattern keeps Hindi words whole."""
    return TfidfVectorizer(
        token_pattern=TOKEN_PATTERN, lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
        stop_words=stopword_list() if stop else None,
    )


def char_vectoriser() -> TfidfVectorizer:
    """Character 2-5-grams inside words: robust to Hindi suffixes and spelling variants."""
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=300_000, sublinear_tf=True)


@dataclass(frozen=True)
class ModelSpec:
    """A model family and the values of its one tuned setting."""

    name: str
    setting: str                                   # what the grid values mean
    grid: tuple[Any, ...]
    build: Callable[[Any, int], BaseEstimator]     # (setting value, seed) -> untrained model


def _logreg(c: float, seed: int) -> LogisticRegression:
    # scikit-learn 1.10 replaces C by alpha = 1/C (same model); the grid below is still written as C.
    return LogisticRegression(alpha=1.0 / c, solver="auto", max_iter=300, class_weight="balanced", random_state=seed)


def _svm(c: float, seed: int) -> LinearSVC:
    return LinearSVC(C=c, class_weight="balanced", random_state=seed)


SPECS: tuple[ModelSpec, ...] = (
    ModelSpec("majority", "none", (None,), lambda _, s: DummyClassifier(strategy="most_frequent")),
    ModelSpec("style_only", "C", (1.0,), lambda c, s: make_pipeline(FunctionTransformer(style_array), StandardScaler(), _logreg(c, s))),
    ModelSpec("word_lr", "C", (0.3, 1, 3, 10, 30), lambda c, s: make_pipeline(word_vectoriser(), _logreg(c, s))),
    ModelSpec("word_lr_stop", "C", (0.3, 1, 3, 10, 30), lambda c, s: make_pipeline(word_vectoriser(stop=True), _logreg(c, s))),
    ModelSpec("word_svm", "C", (0.03, 0.1, 0.3, 1), lambda c, s: make_pipeline(word_vectoriser(), _svm(c, s))),
    ModelSpec("char_lr", "C", (0.3, 1, 3, 10, 30), lambda c, s: make_pipeline(char_vectoriser(), _logreg(c, s))),
    ModelSpec("char_svm", "C", (0.03, 0.1, 0.3, 1), lambda c, s: make_pipeline(char_vectoriser(), _svm(c, s))),
    ModelSpec("word_nb", "alpha", (0.03, 0.1, 0.3, 1), lambda a, s: make_pipeline(word_vectoriser(), ComplementNB(alpha=a))),
    ModelSpec("char_nb", "alpha", (0.03, 0.1, 0.3, 1), lambda a, s: make_pipeline(char_vectoriser(), ComplementNB(alpha=a))),
)


def fake_scores(model: BaseEstimator, texts: Any) -> np.ndarray:
    """A number per text that is higher when the model thinks "fake" (probability or SVM margin)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(texts)[:, 1]
    return model.decision_function(texts)


def fit_and_select(spec: ModelSpec, train: pd.DataFrame, val: pd.DataFrame, seed: int) -> tuple[BaseEstimator, Any, float]:
    """Train one model per grid value; keep the one with the best macro-F1 on the VALIDATION set.

    Ties go to the earlier (smaller) grid value. The test set is never touched here.
    """
    best: tuple[BaseEstimator, Any, float] | None = None
    for value in spec.grid:
        model = spec.build(value, seed).fit(train["text"], train["label"])
        f1 = compute_metrics(val["label"], model.predict(val["text"]), fake_scores(model, val["text"]))["macro_f1"]
        if best is None or f1 > best[2]:
            best = (model, value, f1)
    assert best is not None
    return best


def evaluate_model(model: BaseEstimator, data: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """All the numbers for one trained model."""
    out: dict[str, Any] = {}
    for split in ("val", "test"):
        frame = data[split]
        pred, score = model.predict(frame["text"]), fake_scores(model, frame["text"])
        out[split] = compute_metrics(frame["label"], pred, score)
        if split == "test":
            out["test_by_language"] = group_metrics(frame, pred, score, "language")
            out["test_by_source"] = group_metrics(frame, pred, score, "source")
    out["outside"] = {}
    for key, name in CROSS_SETS.items():
        if name not in data:
            continue
        frame = data[name]
        texts = truncate_words(frame["text"], ISOT_WORDS) if key == "isot" else frame["text"]
        out["outside"][key] = compute_metrics(frame["label"], model.predict(texts), fake_scores(model, texts))
    return out


def run(data: dict[str, pd.DataFrame], specs: tuple[ModelSpec, ...], seed: int, save_dir: Any | None = None) -> dict[str, Any]:
    """Train, select, evaluate (and optionally save) every model in `specs`."""
    results: dict[str, Any] = {}
    for spec in specs:
        started = time.perf_counter()
        model, value, val_f1 = fit_and_select(spec, data["train"], data["val"], seed)
        entry = {"setting": spec.setting, "chosen": value, "val_macro_f1_at_choice": val_f1, **evaluate_model(model, data)}
        entry["seconds"] = round(time.perf_counter() - started, 1)
        results[spec.name] = entry
        if save_dir is not None:
            joblib.dump(model, save_dir / f"{spec.name}.joblib")
            test = data["test"]
            pd.DataFrame({"id": test["id"], "label": test["label"], "score": fake_scores(model, test["text"]), "pred": model.predict(test["text"])}).to_csv(
                save_dir / f"{spec.name}_test_predictions.csv", index=False
            )
        print(f"{spec.name:13s} {spec.setting}={value!s:5} val={val_f1:.3f} test={entry['test']['macro_f1']:.3f} ({entry['seconds']}s)", flush=True)
    for split in ("val", "test"):
        results.setdefault("source_majority_oracle", {})[split] = source_majority_baseline(data["train"], data[split])
    return results


def _f(value: Any) -> str:
    return "-" if value is None else f"{value:.3f}"


def to_markdown(results: dict[str, Any], seed: int) -> str:
    """The results table for the report."""
    lines = ["# Classical baselines", "", f"Seed {seed}. Setting chosen on validation macro-F1; test and outside sets used only for this report.", "",
             "macro-F1 and ROC-AUC (AUC) of the fake class. `test` = random split of our own data (optimistic); the other columns are datasets "
             "the model never saw. X-Fact Hindi has only fake claims, so only recall is shown. ISOT uses the first 60 words of each article.", "",
             "| model | setting | val F1 | test F1 | test AUC | Hindi F1 | English F1 | LIAR2 F1 | LIAR2 AUC | X-Fact recall | ISOT F1 | ISOT AUC |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        if name == "source_majority_oracle":
            continue
        o = r["outside"]
        lines.append(
            f"| {name} | {r['setting']}={r['chosen']} | {_f(r['val']['macro_f1'])} | {_f(r['test']['macro_f1'])} | {_f(r['test']['roc_auc'])} | "
            f"{_f(r['test_by_language']['hi']['macro_f1'])} | {_f(r['test_by_language']['en']['macro_f1'])} | "
            f"{_f(o.get('liar2', {}).get('macro_f1'))} | {_f(o.get('liar2', {}).get('roc_auc'))} | {_f(o.get('xfact_hi', {}).get('recall_fake'))} | "
            f"{_f(o.get('isot', {}).get('macro_f1'))} | {_f(o.get('isot', {}).get('roc_auc'))} |"
        )
    oracle = results["source_majority_oracle"]
    lines += ["", f"**Source-only oracle** (knows which dataset a text came from, never reads it): val macro-F1 {_f(oracle['val']['macro_f1'])}, "
              f"test macro-F1 {_f(oracle['test']['macro_f1'])}. A real model's test score should be judged against this.", "",
              "## Test accuracy by source (can the model do better than the source alone?)", "",
              "| model | " + " | ".join(next(v for k, v in results.items() if k != "source_majority_oracle")["test_by_source"]) + " |"]
    sources = list(next(v for k, v in results.items() if k != "source_majority_oracle")["test_by_source"])
    lines.append("|---|" + "---|" * len(sources))
    for name, r in results.items():
        if name == "source_majority_oracle":
            continue
        lines.append(f"| {name} | " + " | ".join(f"{r['test_by_source'][s]['accuracy']:.3f}" for s in sources) + " |")
    lines += ["", "(most sources contain mainly one label, so macro-F1 is not defined for them)"]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Load the cleaned data, train every model, save models and reports."""
    sys.stdout.reconfigure(encoding="utf-8")
    seed = set_seed()
    data = {name: load_processed(name) for name in ("train", "val", "test", *CROSS_SETS.values())}
    save_dir = project_path("models") / "classical"
    save_dir.mkdir(parents=True, exist_ok=True)
    results = run(data, SPECS, seed, save_dir)
    reports = project_path("reports")
    (reports / "classical_metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (reports / "classical_metrics.md").write_text(to_markdown(results, seed), encoding="utf-8")
    print(f"Saved reports/classical_metrics.md; models in {save_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
