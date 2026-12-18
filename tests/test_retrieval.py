"""Search index behaviour on a tiny made-up feed. CPU only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fnd import retrieval as rt


def item(claim: str, rating: str, url: str, date: str = "2024-01-01", publisher: str = "FactCo") -> dict:
    return {"claimReviewed": claim, "reviewRating": {"alternateName": rating}, "url": url, "datePublished": date, "author": {"name": publisher}}


FEED = {"dataFeedElement": [{"item": [
    item("Drinking hot water every hour cures coronavirus infection completely", "False", "https://a.example/1"),
    item("Drinking hot water every hour cures coronavirus infection completely", "Misleading", "https://a.example/old", date="2020-03-01"),   # same claim, older: dropped
    item("The Prime Minister announced a free laptop scheme for all students in India", "False", "https://a.example/2"),
    item("Viral photo shows flooded streets of Mumbai this week after heavy monsoon rain", "True", "https://a.example/3"),
    item("गर्म पानी पीने से कोरोना वायरस पूरी तरह ठीक हो जाता है यह दावा वायरल है", "फर्जी", "https://a.example/4"),
    item("सरकार ने सभी छात्रों को मुफ्त लैपटॉप देने की घोषणा की है यह खबर वायरल है", "गलत", "https://a.example/5"),
    item("El gobierno dijo que la ley fue aprobada por el congreso en la sesión del martes", "Falso", "https://a.example/6"),      # Spanish: not indexed
    item("Too short", "False", "https://a.example/7"),                                                                              # too short: not indexed
    item("A claim without any link to the fact check article at all in the feed", "False", ""),                                       # no url: not indexed
    item("Another claim to pad the index so that the vectoriser has enough text to learn from here", "False", "https://a.example/8"),
    item("Yet another unrelated statement about cricket scores in the last match played yesterday", "False", "https://a.example/9"),
]}]}


@pytest.fixture(scope="module")
def index(tmp_path_factory: pytest.TempPathFactory) -> rt.FactCheckIndex:
    path: Path = tmp_path_factory.mktemp("feed") / "feed.json"
    path.write_text(json.dumps(FEED), encoding="utf-8")
    return rt.FactCheckIndex.build(rt.read_fact_checks(path))


def test_read_keeps_only_usable_hindi_and_english_claims_once(index: rt.FactCheckIndex) -> None:
    frame = index.frame
    assert len(frame) == 7                                         # 11 items - old duplicate - Spanish - too short - no url
    assert set(frame["language"]) == {"hi", "en"} and frame["url"].str.startswith("http").all()
    hot = frame[frame["claim"].str.startswith("Drinking hot water")]
    assert len(hot) == 1 and hot.iloc[0]["url"] == "https://a.example/1"          # the most recent copy wins


def test_search_finds_the_same_claim_written_differently(index: rt.FactCheckIndex) -> None:
    top = index.search("Does drinking hot water every hour cure the coronavirus infection?", k=3, min_similarity=0.2)
    assert top and top[0].url == "https://a.example/1" and top[0].verdict == "false" and top[0].rating == "False"
    assert top[0].similarity > top[-1].similarity or len(top) == 1


def test_search_stays_in_the_query_language(index: rt.FactCheckIndex) -> None:
    hindi = index.search("गर्म पानी पीने से कोरोना वायरस ठीक हो जाता है", k=5, min_similarity=0.1)
    assert hindi and all(m.language == "hi" for m in hindi) and hindi[0].url == "https://a.example/4"


def test_unrelated_text_and_unsupported_input_return_nothing(index: rt.FactCheckIndex) -> None:
    assert index.search("Quantum chromodynamics lattice simulation results published", min_similarity=0.5) == []
    assert index.search("") == [] and index.search("Yeh video puri tarah se farzi hai, isse share mat karo") == []
    assert index.search("two words") == []


def test_exclude_exact_skips_the_identical_claim(index: rt.FactCheckIndex) -> None:
    claim = "The Prime Minister announced a free laptop scheme for all students in India"
    assert index.search(claim, k=1, min_similarity=0.5)[0].url == "https://a.example/2"
    assert all(m.url != "https://a.example/2" for m in index.search(claim, k=3, min_similarity=0.0, exclude_exact=True))


def test_save_and_load_round_trip(index: rt.FactCheckIndex, tmp_path: Path) -> None:
    index.save(tmp_path / "i.joblib")
    again = rt.FactCheckIndex.load(tmp_path / "i.joblib")
    assert again.frame.equals(index.frame) and again.search("free laptop scheme students India", min_similarity=0.3)[0].url == "https://a.example/2"


def test_missing_index_gives_a_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="build"):
        rt.FactCheckIndex.load(tmp_path / "nope.joblib")


def test_strength_label_follows_the_similarity_tiers(index: rt.FactCheckIndex) -> None:
    close = index.search("The Prime Minister announced a free laptop scheme for all students in India", k=1)[0]
    assert close.similarity >= rt.STRONG_SIMILARITY and close.strength == "close"
    possible = index.search("free laptop scheme students India announced", k=3, min_similarity=0.2)
    assert possible and all(m.strength == ("close" if m.similarity >= rt.STRONG_SIMILARITY else "possible") for m in possible)
    assert rt.MIN_SIMILARITY < rt.STRONG_SIMILARITY
