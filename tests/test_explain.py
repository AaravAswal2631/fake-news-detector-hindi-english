"""Explanation code against a stand-in model whose behaviour we know exactly."""

from __future__ import annotations

import numpy as np
import pytest

from fnd import explain as ex


class Toy:
    """P(fake) rises with 'viral' (+3 log-odds each, once per distinct use), falls with 'official' (-3); 'वायरल' counts as viral."""

    def probabilities(self, texts: list[str]) -> np.ndarray:
        gaps = []
        for t in texts:
            low = t.casefold()
            gaps.append(3.0 * (low.count("viral") + low.count("वायरल")) - 3.0 * low.count("official") + 0.1)
        return 1 / (1 + np.exp(-np.array(gaps)))


def test_word_spans_keep_hindi_words_whole() -> None:
    assert [w for _, _, w in ex.word_spans("फ़र्जी वीडियो वायरल हुआ, 5 लोग")] == ["फ़र्जी", "वीडियो", "वायरल", "हुआ", "5", "लोग"]


def test_remove_words_removes_every_occurrence_case_insensitively_and_tidies_spaces() -> None:
    assert ex.remove_words("Viral video, VIRAL claim", {"viral"}) == "video, claim"
    assert ex.remove_words("यह वायरल दावा वायरल है", {"वायरल"}) == "यह दावा है"
    assert ex.remove_words("nothing to remove", {"zzz"}) == "nothing to remove"


def test_distinct_words_in_order() -> None:
    assert ex.distinct_words("a b A c b") == ["a", "b", "c"]


def test_occlusion_finds_the_word_that_drives_the_answer() -> None:
    att = ex.occlusion(Toy(), "an official statement about a viral photo")
    by_word = {a.word: a.weight for a in att}
    assert att[0].word in {"viral", "official"}
    assert by_word["viral"] > 2.5 and by_word["official"] < -2.5 and abs(by_word["photo"]) < 1e-6


def test_occlusion_works_for_hindi() -> None:
    att = ex.occlusion(Toy(), "यह वायरल वीडियो है")
    assert att[0].word == "वायरल" and att[0].weight > 2.5


def test_lime_agrees_with_occlusion_on_the_driving_word() -> None:
    text = "officials say this viral photo shows a market in the city today and many people were there"
    top = ex.lime_explain(Toy(), text, num_samples=400, seed=1)[0]
    assert top.word == "viral" and top.weight > 0


def test_lime_is_repeatable_for_the_same_seed() -> None:
    text = "this viral photo shows a market in the city today"
    a, b = ex.lime_explain(Toy(), text, seed=7), ex.lime_explain(Toy(), text, seed=7)
    assert [(x.word, round(x.weight, 9)) for x in a] == [(x.word, round(x.weight, 9)) for x in b]


def test_deletion_drop_and_flip() -> None:
    drop, flipped = ex.deletion_drop(Toy(), "a viral photo of the market", ["viral"])
    assert drop == pytest.approx(3.0, abs=1e-6) and not flipped      # log-odds 3.1 -> 0.1: weaker, but still "fake"
    drop_none, flipped_none = ex.deletion_drop(Toy(), "a viral photo of the market", ["market"])
    assert drop_none == pytest.approx(0.0, abs=1e-6) and not flipped_none
    drop_flip, flipped_yes = ex.deletion_drop(Toy(), "an official viral photo", ["viral"])   # 0.1 -> -2.9: the answer changes
    assert flipped_yes and drop_flip == pytest.approx(3.0, abs=1e-6)


def test_faithfulness_beats_random_when_the_explainer_is_right() -> None:
    texts = [f"this viral photo number {i} shows a market in the old city centre today" for i in range(6)]
    r = ex.faithfulness(Toy(), texts, "occlusion", k=1, n_random=10)
    assert r["mean_drop_explained"] == pytest.approx(3.0, abs=1e-6) and r["mean_drop_random"] < r["mean_drop_explained"]
    assert r["n_texts"] == 6


def test_stability_of_a_deterministic_method_is_one() -> None:
    assert ex.stability(Toy(), ["this viral photo shows a market in the city"], "occlusion") == 1.0


def test_faithfulness_rejects_input_with_nothing_to_evaluate() -> None:
    with pytest.raises(ValueError):
        ex.faithfulness(Toy(), ["too short"], "occlusion")


def test_sample_texts_is_balanced_and_keeps_its_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    import pandas as pd

    rows = [{"id": f"{lang}{label}{i}", "text": "one two three four five six seven", "label": label, "language": lang, "source": "s", "origin": "o", "split": "x"}
            for lang in ("hi", "en") for label in (0, 1) for i in range(30)]
    monkeypatch.setattr(ex, "load_processed", lambda name: pd.DataFrame(rows))
    sample = ex.sample_texts(10, 42)
    assert {"language", "label", "text"} <= set(sample.columns) and len(sample) == 40
    assert sample.groupby(["language", "label"]).size().eq(10).all()


def test_clear_driver_detection() -> None:
    assert ex.has_clear_driver([ex.Attribution("viral", 2.5), ex.Attribution("photo", 0.01)])
    assert ex.has_clear_driver([ex.Attribution("official", -0.4)])
    assert not ex.has_clear_driver([ex.Attribution("a", 0.02), ex.Attribution("b", -0.05)]) and not ex.has_clear_driver([])


def test_faithfulness_reports_clear_driver_share_and_skips() -> None:
    texts = [f"this viral photo number {i} shows a market in the old city centre today" for i in range(4)] + ["a plain sentence about nothing in particular at all really"]
    r = ex.faithfulness(Toy(), texts, "occlusion", k=1, n_random=3)
    assert r["n_texts"] + r["n_skipped"] == 5 and 0.7 <= r["share_clear_driver"] <= 1.0
    assert r["mean_drop_explained_clear"] == pytest.approx(3.0, abs=1e-6) and r["mean_drop_random_clear"] < r["mean_drop_explained_clear"]
