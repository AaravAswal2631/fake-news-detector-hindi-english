"""The predictor's decisions. The pure parts run anywhere; the real-model tests need the saved weights."""

from __future__ import annotations

import numpy as np
import pytest

from fnd import predict as pr
from fnd.config import load_config, project_path


@pytest.mark.parametrize("p, tau, expected", [
    (0.999, 0.99, "fake"), (0.001, 0.99, "real"), (0.95, 0.99, "uncertain"), (0.05, 0.99, "uncertain"), (0.5, 0.99, "uncertain"),
    (0.95, 0.9, "fake"), (0.05, 0.9, "real"), (0.99, 0.99, "fake"),
])
def test_verdict_uses_the_confidence_threshold(p: float, tau: float, expected: str) -> None:
    assert pr.verdict_for(p, tau) == expected


class FakeDetector(pr.Detector):
    """A detector without a model: P(fake) is high if the text contains 'viral'. For pipeline tests only."""

    def __init__(self, tau: float = 0.99) -> None:
        self.tau, self.max_words = tau, 5
        self.seen: list[list[str]] = []

    def probabilities(self, texts: list[str]) -> np.ndarray:
        self.seen.append(texts)
        return np.array([0.999 if "viral" in t else 0.002 for t in texts])


@pytest.mark.parametrize("text, verdict, language", [
    ("This viral video shows a miracle", "fake", "en"),
    ("The council approved the budget today", "real", "en"),
    ("", "unsupported", "empty"),
    ("Yeh video puri tarah se farzi hai, isse share mat karo", "unsupported", "hinglish"),
    ("El gobierno dijo que la ley fue aprobada por el congreso", "unsupported", "other"),
    ("दिल्ली में आज बारिश हुई", "real", "hi"),
])
def test_pipeline_decisions(text: str, verdict: str, language: str) -> None:
    result = FakeDetector().predict(text)
    assert (result.verdict, result.language) == (verdict, language)
    assert (result.p_fake is None) == (verdict == "unsupported")
    if verdict == "unsupported":
        assert result.note


def test_unsupported_input_never_reaches_the_model() -> None:
    d = FakeDetector()
    d.predict("")
    d.predict("Yeh video puri tarah se farzi hai, isse share mat karo")
    assert d.seen == []


def test_input_is_cleaned_like_training_and_cut_to_max_words() -> None:
    d = FakeDetector()
    r = d.predict("Fact Check: http://t.co/abc one two three four five six seven eight")
    assert r.cleaned_text == "one two three four five" and "5 words" in r.note
    assert d.seen == [["one two three four five"]]


def test_too_little_text_after_cleaning_is_unsupported() -> None:
    r = FakeDetector().predict("Fact check: Hello there http://example.com/x")
    assert r.verdict == "unsupported" and "fewer than 3" in r.note


def test_prediction_serialises() -> None:
    d = FakeDetector().predict("This viral video shows a miracle").to_dict()
    assert d["verdict"] == "fake" and set(d) == {"verdict", "language", "p_fake", "confidence", "cleaned_text", "note"}


def _weights_exist() -> bool:
    return (project_path("models") / "transformers" / load_config()["app"]["run"] / "weights").exists()


@pytest.mark.models
@pytest.mark.skipif(not _weights_exist(), reason="trained weights not present")
def test_real_model_answers_and_agrees_with_the_saved_stage4_predictions() -> None:
    import pandas as pd

    from fnd.build_dataset import load_processed

    d = pr.Detector()
    test = load_processed("test").sample(60, random_state=0)
    saved = pd.read_csv(project_path("models") / "transformers" / load_config()["app"]["run"] / "test_predictions.csv").set_index("id")["score"]
    fresh = d.probabilities(test["text"].tolist())
    assert np.abs(fresh - saved.loc[test["id"]].to_numpy()).max() < 0.02       # same weights -> same probabilities (bf16 noise only)
    answer = d.predict("Fact Check: Drinking hot water cures coronavirus, says viral video")
    assert answer.verdict in {"fake", "real", "uncertain"} and 0.5 <= answer.confidence <= 1.0
