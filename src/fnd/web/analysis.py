"""Turn one text into everything the page shows. No web code in here, so it can be tested directly.

The result has: the verdict (fake / real / uncertain / unsupported), the confidence, which words pushed the model
(only when some single word clearly does), similar fact-checked claims (only when really close), and warnings.
"""

from __future__ import annotations

from typing import Any, Protocol

from fnd.explain import DRIVER_THRESHOLD, has_clear_driver, occlusion, word_spans
from fnd.retrieval import MIN_SIMILARITY

MAX_CHARS = 5000                 # longer input is refused (the model reads at most 150 words anyway)
LONG_TEXT_WORDS = 30             # accuracy on unfamiliar sources fell from 0.72 (up to 8 words) to 0.56 (over 30 words) in Stage 5
VERY_SHORT_WORDS = 6             # accuracy on our own split was lowest for texts of up to 8 words
MAX_HIGHLIGHT_WORDS = 8
SIMILAR_CLAIMS = 3


class DetectorLike(Protocol):
    """What the analysis needs from a detector (the real one is `fnd.predict.Detector`)."""

    def predict(self, text: str) -> Any: ...
    def probabilities(self, texts: list[str]) -> Any: ...


class IndexLike(Protocol):
    """What the analysis needs from the claim search (the real one is `fnd.retrieval.FactCheckIndex`)."""

    def search(self, text: str, k: int = 5, min_similarity: float = ..., exclude_exact: bool = False) -> list[Any]: ...


def explanation_for(detector: DetectorLike, cleaned: str) -> dict[str, Any]:
    """Which words moved the model, as character spans of `cleaned` (all occurrences of each chosen word)."""
    attributions = occlusion(detector, cleaned)
    if not has_clear_driver(attributions):
        return {"available": False, "reason": "no_clear_driver", "method": "occlusion", "threshold": DRIVER_THRESHOLD, "words": [], "highlights": []}
    chosen = [a for a in attributions if abs(a.weight) >= DRIVER_THRESHOLD][:MAX_HIGHLIGHT_WORDS]
    weights = {a.word.casefold(): a.weight for a in chosen}
    highlights = [{"start": start, "end": end, "weight": round(weights[word.casefold()], 2)} for start, end, word in word_spans(cleaned) if word.casefold() in weights]
    words = [{"word": a.word, "weight": round(a.weight, 2), "towards": "fake" if a.weight > 0 else "real"} for a in chosen]
    return {"available": True, "reason": "", "method": "occlusion", "threshold": DRIVER_THRESHOLD, "words": words, "highlights": highlights}


def analyse(detector: DetectorLike, index: IndexLike | None, text: str, tau: float) -> dict[str, Any]:
    """The complete answer for one text (see module docstring). Raises ValueError for text over MAX_CHARS."""
    if len(text) > MAX_CHARS:
        raise ValueError(f"The text is longer than {MAX_CHARS} characters.")
    prediction = detector.predict(text)
    result: dict[str, Any] = {**prediction.to_dict(), "tau": tau, "explanation": None, "similar_claims": [], "warnings": []}
    if prediction.verdict == "unsupported":
        result["note_code"] = prediction.language if prediction.language in ("empty", "hinglish", "other") else "too_short"      # lets the page show the note in its own language
        return result
    words = prediction.cleaned_text.split()
    if len(words) > LONG_TEXT_WORDS:
        result["warnings"].append("long_text")
    if len(words) < VERY_SHORT_WORDS:
        result["warnings"].append("very_short")
    if prediction.note:
        result["warnings"].append("cut_text")
    result["explanation"] = explanation_for(detector, prediction.cleaned_text)
    if index is not None:
        result["similar_claims"] = [m.to_dict() for m in index.search(prediction.cleaned_text, k=SIMILAR_CLAIMS, min_similarity=MIN_SIMILARITY)]
    return result


def page_text_to_analyse(title: str, text: str, max_words: int = 150) -> tuple[str, str]:
    """For a link: the model was trained on headlines and short claims, so analyse the page TITLE when it has at least
    3 words, else the opening of the article. Returns (text, which) with which = "title" or "text"."""
    if len(title.split()) >= 3:
        return title, "title"
    return " ".join(text.split()[:max_words]), "text"


__all__ = ["MAX_CHARS", "MIN_SIMILARITY", "analyse", "explanation_for", "page_text_to_analyse"]
