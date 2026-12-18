"""Simple, explainable language checks for Hindi and English.

Why not a library? Our texts are short, and we need exactly three answers:
"is this Hindi", "is this English", "is this something else" (Marathi, Spanish...).
Counting a few hundred common function words does that, and every decision can be
explained in a viva. The same checks are reused by the web app.
"""

from __future__ import annotations

import re

from fnd.text import script_shares

_LATIN_WORD = re.compile(r"[a-z']+")
_DEVANAGARI_WORD = re.compile(r"[ऀ-ॣ०-ॿ]+")
_ACCENTED = re.compile("[àáâãäåçèéêëìíîïñòóôõöùúûüýÿß]")

# Very common English words that are NOT common words in the other Latin-script
# languages in our data (Spanish, French, Portuguese, German, Indonesian, Tagalog).
ENGLISH_WORDS = frozenset(
    "the of and to in is that for with was are has have by on at as from this it not be an or but were will would "
    "his her their they he she we you who which after over about says said new".split()
)
# Common words of the other languages that are not English words.
FOREIGN_LATIN_WORDS = frozenset(
    "de la el los las del que y en un una por para con se es lo su sus al "          # Spanish
    "não uma os dos das com para pelo pela mais "                                    # Portuguese
    "les des du est et une pour dans qui sur pas au aux ce cette sont "              # French
    "der die das und ist nicht mit von den dem ein eine auf zu im "                  # German
    "yang dan di ini itu dengan untuk dari pada tidak ng sa ang mga na si ay".split()  # Indonesian, Tagalog
)

# Words that show a Devanagari text is Marathi or Nepali, not Hindi.
_MARATHI_WORDS = frozenset("आहे आहेत आणि झाले झाला झाली नाही मध्ये करून म्हणून यांनी केली सुपुत्र".split())
_MARATHI_ENDINGS = ("च्या", "ांनी")
_NEPALI_WORDS = frozenset("छ छन् हुन्छ गरेको भएको गर्न गरेर".split())


def is_english(text: str) -> bool:
    """True if the text is written in English (Latin letters and no stronger foreign evidence).

    Telegraphic headlines with no function words at all get the benefit of the doubt,
    so that real headlines are not removed more often than fake claims.
    """
    if script_shares(text)["latin"] < 0.9:
        return False
    words = _LATIN_WORD.findall(text.casefold())
    english = sum(w in ENGLISH_WORDS for w in words)
    foreign = sum(w in FOREIGN_LATIN_WORDS for w in words)
    if len(_ACCENTED.findall(text.casefold())) >= 2:
        return False
    return foreign <= english


def is_hindi(text: str) -> bool:
    """True if the text is mostly Devanagari and has no Marathi or Nepali marker words."""
    if script_shares(text)["devanagari"] < 0.5:
        return False
    for word in _DEVANAGARI_WORD.findall(text):
        if word in _MARATHI_WORDS or word in _NEPALI_WORDS or word.endswith(_MARATHI_ENDINGS):
            return False
    return True


# Hindi written in Latin letters ("Hinglish"). The models were never trained on it, so the app must
# recognise it and say so instead of treating it as English. Only words that are not ordinary English words.
HINGLISH_WORDS = frozenset(
    "hai hain nahi nahin kya yeh woh aur bhi hua hui liye isse usse tarah puri pura farzi jhooth jhoot sach mat karo kar kiya "
    "gaya gayi wala wali raha rahi rahe tha thi koi kuch sab apne unka uska mein hota hoti hote ho ko ke ka ki se".split()
)


def is_romanised_hindi(text: str) -> bool:
    """True for Hindi typed in Latin letters: at least 3 Hinglish words, or 2 making up a third of the words."""
    words = _LATIN_WORD.findall(text.casefold())
    hits = sum(w in HINGLISH_WORDS for w in words)
    return script_shares(text)["latin"] >= 0.9 and (hits >= 3 or (hits >= 2 and hits * 3 >= len(words)))


def detect_language(text: str) -> str:
    """"hi", "en", "hinglish" (romanised Hindi), "other" (any other language or script) or "empty"."""
    if not text or not text.strip():
        return "empty"
    shares = script_shares(text)
    if shares["devanagari"] >= 0.5:
        return "hi" if is_hindi(text) else "other"
    if shares["latin"] >= 0.9:
        if is_romanised_hindi(text):
            return "hinglish"
        return "en" if is_english(text) else "other"
    return "other"
