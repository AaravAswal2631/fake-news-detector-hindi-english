"""One place that turns a piece of text into an answer. The explanations, the search and the website all use it.

What happens to a text, in order:
  1. the same cleaning as in training (links, @handles, "Fact check:" prefixes ... removed);
  2. language check on the cleaned text: Hindi and English get a verdict; romanised Hindi ("Hinglish"), other
     languages, empty and too-short input do not (the model never saw them, so any answer would be a guess);
  3. cut to the first `max_words` words (training texts had at most 150);
  4. the model gives P(fake); confidence = max(P(fake), P(real));
  5. confidence below `tau` -> "uncertain" instead of "fake" / "real".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fnd.clean import clean_text
from fnd.config import load_config, project_path
from fnd.langid import detect_language
from fnd.train_transformer import encode, pick_device, predict_fake_probability

NOTES = {
    "empty": "Nothing to check: the text is empty.",
    "hinglish": "This looks like Hindi typed in English letters (Hinglish). The model was trained on Hindi in Devanagari script and on English only, so it gives no verdict. Try the Devanagari version.",
    "other": "The language is not Hindi or English, so the model gives no verdict.",
    "too_short": "After cleaning, fewer than 3 words are left: too little to judge.",
    "cut": "Only the first {n} words were used.",
}


@dataclass(frozen=True)
class Prediction:
    """The answer for one text."""

    verdict: str                 # "fake", "real", "uncertain", or "unsupported" (no verdict possible)
    language: str                # "hi", "en", "hinglish", "other", "empty"
    p_fake: float | None
    confidence: float | None     # of the answer the model leans to; None if unsupported
    cleaned_text: str            # what the model actually saw
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Plain dict (for JSON)."""
        return asdict(self)


def verdict_for(p_fake: float, tau: float) -> str:
    """"fake" / "real" if the model is at least `tau` sure, else "uncertain"."""
    confidence = max(p_fake, 1.0 - p_fake)
    if confidence < tau:
        return "uncertain"
    return "fake" if p_fake >= 0.5 else "real"


class Detector:
    """Loads one fine-tuned model and answers questions about texts."""

    def __init__(self, weights: Path | None = None, tau: float | None = None, max_words: int | None = None, device: torch.device | None = None) -> None:
        cfg = load_config()
        app = cfg["app"]
        self.weights = Path(weights) if weights else project_path("models") / "transformers" / app["run"] / "weights"
        if not self.weights.exists():
            raise FileNotFoundError(f"model weights not found at {self.weights}; train them with fnd.train_transformer (Stage 4)")
        self.tau = app["tau"] if tau is None else tau
        self.max_words = app["max_words"] if max_words is None else max_words
        self.max_length = cfg["training"]["max_length"]
        self.batch_size = cfg["training"]["eval_batch_size"]
        self.device = device or pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.weights)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.weights).to(self.device).eval()

    def probabilities(self, texts: list[str]) -> np.ndarray:
        """P(fake) for already-cleaned texts (used directly by the explanation code, which perturbs texts itself)."""
        if not texts:
            return np.zeros(0)
        ids = encode(self.tokenizer, texts, self.max_length)
        return predict_fake_probability(self.model, ids, self.tokenizer.pad_token_id, self.device, self.batch_size)

    def predict(self, text: str) -> Prediction:
        """Full pipeline for one text."""
        if not text or not text.strip():
            return Prediction("unsupported", "empty", None, None, "", NOTES["empty"])
        cleaned = clean_text(text)                      # clean first: links and hashtags must not confuse the language check
        words = cleaned.split()
        language = detect_language(cleaned) if words else "other"
        if len(words) < 3:
            return Prediction("unsupported", language, None, None, cleaned, NOTES["too_short"])
        if language in ("hinglish", "other"):
            return Prediction("unsupported", language, None, None, cleaned, NOTES[language])
        note = ""
        if len(words) > self.max_words:
            cleaned, note = " ".join(words[: self.max_words]), NOTES["cut"].format(n=self.max_words)
        p_fake = float(self.probabilities([cleaned])[0])
        return Prediction(verdict_for(p_fake, self.tau), language, round(p_fake, 4), round(max(p_fake, 1 - p_fake), 4), cleaned, note)
