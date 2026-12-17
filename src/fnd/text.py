"""Small text helpers used across the project (no heavy libraries needed)."""

from __future__ import annotations

import re
import unicodedata

# A "word" for Hindi and English. Python's default \w drops Hindi vowel signs and
# viram (they are marks, not letters), which shreds words like "वीडियो"; the extra
# range keeps them. Used by TF-IDF and LIME so both see the same words.
TOKEN_PATTERN = r"[\wऀ-ॣ०-ॿ]+"

_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HANDLE = re.compile(r"@\w+")
# Invisible joiners/spaces, plus the nukta (the dot under letters like ज़ and फ़).
# Writers use the dot inconsistently (फर्जी / फ़र्ज़ी), so for *comparing* text we drop it.
_IGNORED = re.compile("[​‌‍﻿़]")
_NOT_WORD = re.compile(r"[^\wऀ-ॣ०-ॿ]+")


def _fold(text: object) -> str:
    """Unicode-normalise (NFKC), drop ignorable characters, lower-case."""
    return _IGNORED.sub("", unicodedata.normalize("NFKC", str(text))).casefold()


def normalise_text(text: object) -> str:
    """Return a comparison key: the same story typed slightly differently matches.

    Removes links, @handles, punctuation, case, invisible characters and the nukta,
    and merges different Unicode spellings of the same Hindi letter. This is for
    spotting duplicates only: it must NOT be used to prepare text for the models.
    """
    folded = _HANDLE.sub(" ", _URL.sub(" ", _fold(text)))
    return _NOT_WORD.sub(" ", folded).strip()


def script_shares(text: object) -> dict[str, float]:
    """Share of letters that are Devanagari, Latin, or something else (sums to 1).

    Hindi digits and the danda (।) are ignored. Empty text gives all zeros.
    """
    dev = lat = other = 0
    for ch in str(text):
        if "ऀ" <= ch <= "ॿ":
            if ch in "।॥" or "०" <= ch <= "९":
                continue
            dev += 1
        elif ch.isascii():
            lat += ch.isalpha()
        elif ch.isalpha() or unicodedata.category(ch).startswith("M"):
            other += 1
    total = dev + lat + other
    if total == 0:
        return {"devanagari": 0.0, "latin": 0.0, "other": 0.0}
    return {"devanagari": dev / total, "latin": lat / total, "other": other / total}


# Words that fact-checkers use when explaining that something is false. If these
# are much more common in one label than the other, a model can "cheat" on them.
DEBUNK_WORDS = tuple(
    dict.fromkeys(  # removes entries that become identical after folding
        _fold(w)
        for w in (
        "fact check", "fact-check", "factcheck", "viral", "fake", "false", "misleading", "hoax", "debunk",
        "फैक्ट चेक", "फ़ैक्ट चेक", "फैक्ट-चेक", "पड़ताल", "वायरल", "दावा", "दावे", "भ्रामक", "फर्जी",
        "फ़र्ज़ी", "फेक", "झूठ", "गलत", "ग़लत", "अफवाह",
        )
    )
)
DEBUNK_PREFIXES = tuple(
    dict.fromkeys(_fold(w) for w in ("fact check", "fact-check", "factcheck", "claim:", "फैक्ट चेक", "फ़ैक्ट चेक", "फैक्ट-चेक", "फ़ैक्ट-चेक"))
)


def has_debunk_word(text: object) -> bool:
    """True if the text contains any fact-checker vocabulary."""
    folded = _fold(text)
    return any(word in folded for word in DEBUNK_WORDS)


def starts_with_debunk_prefix(text: object) -> bool:
    """True if the text starts like a fact-check headline ("Fact Check: ...")."""
    return _fold(text).lstrip(" \t\n\"'“‘[(").startswith(DEBUNK_PREFIXES)
