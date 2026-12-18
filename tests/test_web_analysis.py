"""The page's analysis logic with a stand-in detector whose behaviour is known."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from fnd.web import analysis


@dataclass
class Pred:
    verdict: str
    language: str = "en"
    p_fake: float | None = 0.99
    confidence: float | None = 0.99
    cleaned_text: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class Detector:
    """'viral' pushes towards fake by 4 log-odds each time it occurs; verdict follows P(fake)."""

    def __init__(self, tau: float = 0.99) -> None:
        self.tau = tau

    def probabilities(self, texts: list[str]) -> np.ndarray:
        return 1 / (1 + np.exp(-np.array([4.0 * t.casefold().count("viral") - 1.0 for t in texts])))

    def predict(self, text: str) -> Pred:
        if not text.strip():
            return Pred("unsupported", "empty", None, None, "", "empty")
        cleaned = " ".join(text.split())
        p = float(self.probabilities([cleaned])[0])
        verdict = "fake" if p >= self.tau else "real" if 1 - p >= self.tau else "uncertain"
        return Pred(verdict, "en", p, max(p, 1 - p), cleaned)


class Index:
    def __init__(self, found: list[Any]) -> None:
        self.found, self.queries = found, []

    def search(self, text: str, k: int = 5, min_similarity: float = 0.0, exclude_exact: bool = False) -> list[Any]:
        self.queries.append((text, k, min_similarity))
        return self.found


@dataclass
class Match:
    claim: str = "A similar claim"

    def to_dict(self) -> dict[str, Any]:
        return {"claim": self.claim, "similarity": 0.8}


LONG = "the minister viral said that this is a very long sentence " + " ".join(["word"] * 40)


def test_unsupported_text_gets_no_explanation_and_no_search() -> None:
    index = Index([Match()])
    result = analysis.analyse(Detector(), index, "   ", 0.99)
    assert result["verdict"] == "unsupported" and result["explanation"] is None and result["similar_claims"] == [] and index.queries == []


def test_clear_driver_gives_highlights_for_every_occurrence_with_correct_positions() -> None:
    text = "this viral photo is a Viral hoax"
    result = analysis.analyse(Detector(), None, text, 0.99)
    ex = result["explanation"]
    assert ex["available"] and [w["word"] for w in ex["words"]] == ["viral"] and ex["words"][0]["towards"] == "fake"
    spans = [(h["start"], h["end"]) for h in ex["highlights"]]
    assert [text[s:e] for s, e in spans] == ["viral", "Viral"]
    assert all(h["weight"] > 0 for h in ex["highlights"])


def test_no_clear_driver_says_so_instead_of_listing_arbitrary_words() -> None:
    ex = analysis.analyse(Detector(), None, "the council approved the new budget on monday", 0.99)["explanation"]
    assert ex == {"available": False, "reason": "no_clear_driver", "method": "occlusion", "threshold": 0.3, "words": [], "highlights": []}


def test_similar_claims_are_searched_with_the_cleaned_text_and_the_minimum_similarity() -> None:
    index = Index([Match("One"), Match("Two")])
    result = analysis.analyse(Detector(), index, "this viral photo is a hoax", 0.99)
    assert [m["claim"] for m in result["similar_claims"]] == ["One", "Two"]
    assert index.queries == [("this viral photo is a hoax", analysis.SIMILAR_CLAIMS, analysis.MIN_SIMILARITY)]


def test_warnings_for_long_short_and_cut_texts() -> None:
    assert "long_text" in analysis.analyse(Detector(), None, LONG, 0.99)["warnings"]
    assert "very_short" in analysis.analyse(Detector(), None, "viral hoax", 0.99)["warnings"]
    assert analysis.analyse(Detector(), None, "the council approved the budget today", 0.99)["warnings"] == []


def test_a_cut_note_from_the_predictor_becomes_a_warning() -> None:
    class Cutting(Detector):
        def predict(self, text: str) -> Pred:
            p = super().predict(text)
            p.note = "Only the first 150 words were used."
            return p

    assert "cut_text" in analysis.analyse(Cutting(), None, "the council approved the budget today", 0.99)["warnings"]


def test_text_over_the_limit_is_refused() -> None:
    with pytest.raises(ValueError, match="longer than"):
        analysis.analyse(Detector(), None, "a" * (analysis.MAX_CHARS + 1), 0.99)
    analysis.analyse(Detector(), None, "viral " * 800, 0.99)               # exactly at/below the limit is fine (4800 characters)


def test_the_result_carries_tau_and_the_verdict_fields() -> None:
    result = analysis.analyse(Detector(), None, "this viral photo is a hoax", 0.97)
    assert result["tau"] == 0.97 and {"verdict", "language", "p_fake", "confidence", "cleaned_text", "note", "warnings"} <= set(result)


def test_for_a_link_the_title_is_analysed_when_it_is_a_headline() -> None:
    assert analysis.page_text_to_analyse("Council approves budget", "Body text " * 50) == ("Council approves budget", "title")
    text, which = analysis.page_text_to_analyse("Home", "word " * 400, max_words=150)
    assert which == "text" and len(text.split()) == 150
    assert analysis.page_text_to_analyse("", "short body", 150) == ("short body", "text")
