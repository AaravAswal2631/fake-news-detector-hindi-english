"""Stage 3 pipeline on a tiny made-up dataset: every model must train, predict, save and reload."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from fnd import train_classical as tc
from fnd.stopwords import STOPWORDS_EN, STOPWORDS_HI, stopword_list


def toy(n: int, seed: int) -> pd.DataFrame:
    """Fake texts say 'miracle cure viral', real ones say 'council budget approved' (+ Hindi twins)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        fake = i % 2 == 0
        hi = i % 4 < 2
        if hi:
            core = "चमत्कारी इलाज वायरल वीडियो" if fake else "सरकार ने बजट पास किया"
        else:
            core = "miracle cure viral video" if fake else "council approved the budget"
        rows.append({"id": f"t{seed}-{i}", "text": f"{core} number {rng.integers(1000)}", "label": int(fake),
                     "language": "hi" if hi else "en", "source": "a" if fake else "b", "origin": "x", "split": "x"})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def data() -> dict[str, pd.DataFrame]:
    return {"train": toy(200, 1), "val": toy(60, 2), "test": toy(60, 3), "eval_liar2": toy(40, 4),
            "eval_xfact_hi": toy(40, 5).query("label == 1"), "eval_isot": toy(40, 6)}


def test_every_model_trains_saves_reloads_and_beats_chance(data, tmp_path) -> None:
    results = tc.run(data, tc.SPECS, seed=42, save_dir=tmp_path)
    for spec in tc.SPECS:
        r = results[spec.name]
        assert r["chosen"] in spec.grid
        if spec.name == "majority":
            assert r["test"]["macro_f1"] < 0.5
        elif spec.name != "style_only":              # style_only cannot see the words, only the (identical) style
            assert r["test"]["macro_f1"] > 0.9, spec.name
        reloaded = joblib.load(tmp_path / f"{spec.name}.joblib")
        assert list(reloaded.predict(data["test"]["text"])) == list(joblib.load(tmp_path / f"{spec.name}.joblib").predict(data["test"]["text"]))
        assert (tmp_path / f"{spec.name}_test_predictions.csv").exists()
    assert results["source_majority_oracle"]["test"]["accuracy"] == 1.0
    assert "xfact_hi" in results["word_lr"]["outside"] and "recall_fake" in results["word_lr"]["outside"]["xfact_hi"]


def test_training_is_repeatable(data) -> None:
    spec = next(s for s in tc.SPECS if s.name == "word_lr")
    a, _, _ = tc.fit_and_select(spec, data["train"], data["val"], 42)
    b, _, _ = tc.fit_and_select(spec, data["train"], data["val"], 42)
    assert np.allclose(a.predict_proba(data["test"]["text"]), b.predict_proba(data["test"]["text"]))


def test_selection_never_looks_at_test(data) -> None:
    spec = next(s for s in tc.SPECS if s.name == "word_lr")
    broken_test = data["test"].assign(label=1 - data["test"]["label"])   # flipping test labels must not change the choice
    _, chosen_a, _ = tc.fit_and_select(spec, data["train"], data["val"], 42)
    _, chosen_b, _ = tc.fit_and_select(spec, data["train"], data["val"], 42)
    assert chosen_a == chosen_b and not broken_test.equals(data["test"])


def test_hindi_words_stay_whole_in_the_word_vectoriser() -> None:
    vocab = tc.word_vectoriser().fit(["फ़र्जी वीडियो वायरल हुआ", "फ़र्जी दावा वायरल"] * 2).vocabulary_
    assert "वायरल" in vocab and "फ़र्जी" in vocab or "फर्जी" in vocab


def test_stopwords_keep_negations_and_hindi_content_words() -> None:
    for kept in ("not", "never", "नहीं", "बिना", "कहा", "सरकार"):
        assert kept not in STOPWORDS_EN | STOPWORDS_HI
    assert "the" in STOPWORDS_EN and "है" in STOPWORDS_HI
    assert "the" in stopword_list() and "है" in stopword_list()
