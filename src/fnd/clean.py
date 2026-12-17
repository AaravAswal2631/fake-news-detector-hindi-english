"""Clean text before it reaches a model.

Unlike `normalise_text` (which builds a key for spotting duplicates), `clean_text`
keeps the words readable: the models see its output. It only removes things that
are NOT news content and that differ between our datasets, because anything that
differs between datasets can become a shortcut for "fake" or "real":

* links, @handles, "RT", the # sign       (social-media posts vs headlines)
* broken characters (U+FFFD), invisible characters, curly quotes and long dashes
* "Fact Check:" / "Claim:" / "Video:" prefixes and trailing site names (house style)
* the full stop (or danda ।) at the very end: sentences have it, headlines do not
"""

from __future__ import annotations

import re
import unicodedata

_URL = re.compile(r"(?:https?://|www\.)\S+|\b(?:pic\.twitter\.com|t\.co|bit\.ly)/\S+", re.IGNORECASE)
_HANDLE = re.compile(r"(?<!\w)@\w+")
_RETWEET = re.compile(r"^\s*RT\s*:?\s+", re.IGNORECASE)
_INVISIBLE = re.compile("[​‌‍﻿�]")
_SPACES = re.compile(r"\s+")

_QUOTES = str.maketrans(
    {"‘": "'", "’": "'", "‚": "'", "‛": "'", "“": '"', "”": '"', "„": '"', "‟": '"',
     "–": "-", "—": "-", "‒": "-", "−": "-", "…": "...", " ": " "}
)

# "Fact Check:", "Fact-checked |", "Claim -", "फ़ैक्ट चेक:", "दावा:" ... at the very start.
_NUKTA = "़?"
# Also section labels that news sites put in front of headlines ("Video:", "वीडियो |").
_PREFIX = re.compile(
    r"^\s*(?:(?:fact[\s-]*check(?:ed)?|claims?|videos?|photos?|watch|"
    rf"फ{_NUKTA}ैक्ट[\s-]*चेक|फ{_NUKTA}ैक्ट[\s-]*चैक|क्लेम|दावा|वीडियो|फोटो|तस्वीरें)\s*[:|\-]\s*)+",
    re.IGNORECASE,
)
# A capitalised "Claim" used as a label without a colon: "Claim Bengal police arrested ...".
_CLAIM_LABEL = re.compile(r"^Claims?\s+(?=[A-Z\"'])")
# "... | BOOM", "... - Alt News" at the very end: the name of the fact-checking site.
_SITES = (
    r"boom(?:live)?|alt\s*news|newschecker|vishvas\s*news|factly|fact\s*crescendo|newsmeter|newsmobile|india\s*today|"
    r"the\s*quint|logically(?:\s*facts)?|youturn|the\s*logical\s*indian|factcheck\.org|fact\s*check"
)
_SUFFIX = re.compile(rf"\s*[|\-]\s*(?:{_SITES})\s*$", re.IGNORECASE)


def clean_text(text: object) -> str:
    """Return the text with the shortcuts above removed (never raises, "" for empty)."""
    if text is None or (isinstance(text, float) and text != text):  # None or NaN
        return ""
    s = unicodedata.normalize("NFKC", str(text)).translate(_QUOTES)
    s = _INVISIBLE.sub("", s)
    s = _URL.sub(" ", s)
    s = _RETWEET.sub("", s)
    s = _HANDLE.sub(" ", s)
    s = s.replace("#", "")
    s = _SPACES.sub(" ", s).strip(" -|:")  # leftovers such as the ":" of "RT @user:"
    s = _CLAIM_LABEL.sub("", _PREFIX.sub("", s))
    s = _SUFFIX.sub("", s)
    # Headlines rarely end with a full stop but sentences do: drop it (and the Hindi danda)
    # so that this cannot be used to tell the two apart. "?" and "!" carry meaning: kept.
    return _SPACES.sub(" ", s).strip(" -|:").rstrip(".।").rstrip()
