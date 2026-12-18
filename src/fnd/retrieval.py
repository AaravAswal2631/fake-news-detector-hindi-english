"""Find fact-checks of claims that look like the text a user typed in (offline, free, no model download).

Why this part matters: the classifier above judges how a text *looks*. Showing "a fact-checker already looked at
something very similar, rated it X, here is the article" does not depend on that style shortcut, and lets the
user verify with a real source.

How it works:
  1. every claim in the ClaimReview feed (Hindi and English, 3 to 150 words) is cleaned like our training texts
     and turned into a vector of character 3-5-grams weighted by TF-IDF;
  2. a query gets the same treatment; similarity = cosine of the two vectors (0 = nothing in common, 1 = identical);
  3. we return the best matches of the same language, only if the similarity reaches `MIN_SIMILARITY` (0.60);
     from `STRONG_SIMILARITY` (0.70) a match is called "close", between the two "possible".

A match says "a fact-checker looked at something like this and rated it X". It does NOT say that the user's text is
false: a real news report of an event can match a debunked claim about the same event.

Limit: character overlap finds the same claim written in similar words. It does not find a Hindi claim whose
fact-check is in English (that needs a multilingual sentence-embedding model, which we have not added).

Run with:  python -I -m fnd.retrieval build
           python -I -m fnd.retrieval search "text to look up"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from fnd.clean import clean_text
from fnd.config import project_path
from fnd.data.loaders import rating_to_label
from fnd.langid import detect_language
from fnd.text import normalise_text

MIN_WORDS, MAX_WORDS = 3, 150
MIN_SIMILARITY = 0.60          # below this nearly every match was a different claim (precision check: reports/retrieval_eval.md)
STRONG_SIMILARITY = 0.70       # from here on, every judged match was the same claim
INDEX_NAME = "claimreview_index.joblib"


@dataclass(frozen=True)
class Match:
    """One similar fact-checked claim."""

    claim: str
    rating: str                # the fact-checker's own wording, e.g. "False", "Misleading", "गलत"
    verdict: str               # our coarse reading of the rating: "false", "true" or "other"
    publisher: str
    url: str
    date: str
    language: str
    similarity: float
    strength: str              # "close" (>= STRONG_SIMILARITY) or "possible" (check it yourself)

    def to_dict(self) -> dict[str, Any]:
        """Plain dict (for JSON)."""
        return asdict(self)


def _vectoriser() -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=600_000, sublinear_tf=True, dtype=np.float32)


def read_fact_checks(feed_path: Path) -> pd.DataFrame:
    """One row per fact-check of a Hindi or English claim: claim, rating, publisher, url, date, language.

    Cleans the claim like training texts, drops too-short/long ones, and keeps only one copy of each claim
    (the most recent).
    """
    feed = json.loads(feed_path.read_text(encoding="utf-8"))
    rows = []
    for element in feed["dataFeedElement"]:
        for item in element.get("item") or []:
            url = (item.get("url") or "").strip()
            claim = clean_text(item.get("claimReviewed") or "")
            if not url.startswith(("http://", "https://")) or not MIN_WORDS <= len(claim.split()) <= MAX_WORDS:
                continue
            rating = re.sub(r"\s+", " ", (item.get("reviewRating") or {}).get("alternateName") or "").strip()
            rows.append({"claim": claim, "rating": rating[:120], "publisher": ((item.get("author") or {}).get("name") or "").strip(),
                         "url": url, "date": (item.get("datePublished") or "")[:10]})
    del feed
    frame = pd.DataFrame(rows)
    frame["language"] = frame["claim"].map(detect_language)
    frame = frame[frame["language"].isin(["hi", "en"])].copy()
    frame["key"] = frame["claim"].map(normalise_text)
    frame = frame.sort_values("date", ascending=False).drop_duplicates("key").drop(columns="key")
    label = frame["rating"].map(rating_to_label)
    frame["verdict"] = np.where(label == 1, "false", np.where(label == 0, "true", "other"))
    return frame.reset_index(drop=True)


class FactCheckIndex:
    """A searchable collection of fact-checked claims."""

    def __init__(self, frame: pd.DataFrame, vectoriser: TfidfVectorizer, matrix: sp.csr_matrix) -> None:
        self.frame, self.vectoriser, self.matrix = frame, vectoriser, matrix

    @classmethod
    def build(cls, frame: pd.DataFrame) -> "FactCheckIndex":
        """Fit the vectoriser on the claims and store their vectors."""
        vectoriser = _vectoriser()
        return cls(frame, vectoriser, vectoriser.fit_transform(frame["claim"]).tocsr())

    def save(self, path: Path) -> None:
        """Write the index to disk."""
        joblib.dump({"frame": self.frame, "vectoriser": self.vectoriser, "matrix": self.matrix}, path, compress=3)

    @classmethod
    def load(cls, path: Path | None = None) -> "FactCheckIndex":
        """Read an index written by `save` (default location: models/retrieval)."""
        path = path or project_path("models") / "retrieval" / INDEX_NAME
        if not path.exists():
            raise FileNotFoundError(f"no search index at {path}; build it with: python -I -m fnd.retrieval build")
        data = joblib.load(path)
        return cls(data["frame"], data["vectoriser"], data["matrix"])

    def search(self, text: str, k: int = 5, min_similarity: float = MIN_SIMILARITY, exclude_exact: bool = False) -> list[Match]:
        """The best `k` matches of the same language with similarity >= `min_similarity`, best first.

        `exclude_exact` skips a claim identical to the query (for testing with claims taken from the index).
        """
        cleaned = clean_text(text)
        language = detect_language(cleaned)
        if language not in ("hi", "en") or len(cleaned.split()) < MIN_WORDS:
            return []
        scores = (self.matrix @ self.vectoriser.transform([cleaned]).T).toarray().ravel()
        scores[(self.frame["language"] != language).to_numpy()] = 0.0
        if exclude_exact:
            scores[(self.frame["claim"] == cleaned).to_numpy()] = 0.0
        best = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        out = []
        for i in best[np.argsort(-scores[best])]:
            if scores[i] < min_similarity:
                break
            r = self.frame.iloc[i]
            out.append(Match(r["claim"], r["rating"] or "rating not given", r["verdict"], r["publisher"], r["url"], r["date"], r["language"], round(float(scores[i]), 3),
                         "close" if scores[i] >= STRONG_SIMILARITY else "possible"))
        return out


def robustness(index: FactCheckIndex, n: int = 500, seed: int = 42) -> dict[str, Any]:
    """Can we still find a claim when the query is a damaged copy of it? (top-1 = the original)

    Damage = deleting a share of the words at random. Only a mechanical check: real users paraphrase more than this.
    """
    rng = np.random.default_rng(seed)
    sample = index.frame[index.frame["claim"].str.split().str.len() >= 8].sample(n, random_state=seed)
    out: dict[str, Any] = {"n": n}
    for share in (0.0, 0.2, 0.4):
        hits = 0
        for claim in sample["claim"]:
            words = claim.split()
            kept = [w for w in words if rng.random() >= share] or words[:3]
            top = index.search(" ".join(kept), k=1, min_similarity=0.0)
            hits += bool(top) and top[0].claim == claim
        out[f"top1_found_after_deleting_{int(share * 100)}pc_of_words"] = round(hits / n, 3)
    return out


def main(argv: list[str] | None = None) -> None:
    """Command line: build the index or run a query."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="read the ClaimReview feed and write the search index")
    search = sub.add_parser("search", help="look up one text")
    search.add_argument("text")
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--min-similarity", type=float, default=MIN_SIMILARITY)
    args = parser.parse_args(argv)
    if args.command == "build":
        frame = read_fact_checks(project_path("raw") / "claimreview" / "claimreview.json")
        index = FactCheckIndex.build(frame)
        target = project_path("models") / "retrieval"
        target.mkdir(exist_ok=True)
        index.save(target / INDEX_NAME)
        print(f"indexed {len(frame)} fact-checked claims ({frame['language'].value_counts().to_dict()}); {frame['verdict'].value_counts().to_dict()}")
        stats = robustness(index)
        (project_path("reports") / "retrieval_robustness.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(stats)
        return
    for m in FactCheckIndex.load().search(args.text, args.k, args.min_similarity):
        print(f"{m.similarity:.2f} [{m.rating}] {m.claim[:120]}\n     {m.publisher}, {m.date}: {m.url}")


if __name__ == "__main__":
    main()
