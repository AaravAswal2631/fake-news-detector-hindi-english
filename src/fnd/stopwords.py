"""Stop-word lists for the classical models (the transformers do not use them).

Both lists keep negations ("not", "नहीं"): removing them would flip the meaning of a claim.
The Hindi list is hand-made from very common function words; it is deliberately short.
"""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from fnd.text import TOKEN_PATTERN

NEGATIONS_EN = frozenset("no not nor none never nothing neither cannot without n't".split())
NEGATIONS_HI = frozenset("नहीं न ना मत बिना".split())

# Function words only. Informative verbs such as "कहा" (said) are NOT included.
_HINDI = """
है हैं था थी थे हो होता होती होते हुआ हुई हुए का की के में से को और पर ने यह वह ये वे इस उस इन उन एक भी ही तो कि कर
करके लिए रहे रहा रही गया गई गए जो जब तक द्वारा या साथ बाद अपने अपनी उनके कुछ सब इसके उसके वाला वाली वाले सकता
सकती सकते जा जाता जाती जाते जिसके जिन जिस कोई किसी क्या कैसे कब कहाँ
"""
STOPWORDS_HI = frozenset(_HINDI.split()) - NEGATIONS_HI
STOPWORDS_EN = frozenset(ENGLISH_STOP_WORDS) - NEGATIONS_EN

_TOKEN = re.compile(TOKEN_PATTERN)


def stopword_list() -> list[str]:
    """Combined Hindi + English list, as scikit-learn's `stop_words=` expects.

    Only words that our tokenizer keeps whole are included, so that scikit-learn's
    consistency check passes (a stop word split into pieces would never match).
    """
    return sorted(w for w in STOPWORDS_HI | STOPWORDS_EN if _TOKEN.findall(w) == [w])
