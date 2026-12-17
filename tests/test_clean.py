"""Tests for clean_text: it must remove dataset-specific shortcuts and keep the news."""

from __future__ import annotations

import pytest

from fnd.clean import clean_text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("RT @user: Cases rise again https://t.co/abc123", "Cases rise again"),
        ("Cases #COVID19 rise pic.twitter.com/xyz", "Cases COVID19 rise"),
        ("Visit www.example.com now", "Visit now"),
        ("Indian Air Force Day: Kohli pays tribute to nation�s heroes", "Indian Air Force Day: Kohli pays tribute to nations heroes"),
        ("“One Nation” – it’s here… now", "\"One Nation\" - it's here... now"),
        ("The bridge collapsed.", "The bridge collapsed"),
        ("पुल गिर गया।", "पुल गिर गया"),
        ("Did the bridge collapse?", "Did the bridge collapse?"),
        ("Claim Bengal police arrested a woman", "Bengal police arrested a woman"),
        ("Video: Modi at the rally", "Modi at the rally"),
        ("वीडियो: मोदी की रैली में भीड़", "मोदी की रैली में भीड़"),
        ("Fact Check: Did the PM say this?", "Did the PM say this?"),
        ("FACT-CHECKED | Claim: Bridge collapsed", "Bridge collapsed"),
        ("फ़ैक्ट चेक: क्या ऐसा हुआ?", "क्या ऐसा हुआ?"),
        ("फैक्ट-चेक: वीडियो पुराना है", "वीडियो पुराना है"),
        ("Video is old - BOOM", "Video is old"),
        ("Video is old | Alt News", "Video is old"),
        ("   many    spaces \n here ", "many spaces here"),
    ],
)
def test_clean_text_removes_shortcuts(raw: str, expected: str) -> None:
    assert clean_text(raw) == expected


def test_clean_text_keeps_news_content_and_hindi_intact() -> None:
    for text in ("The council approved the budget on Monday", "दिल्ली में आज बारिश हुई", "वीडियो में 5 लोग दिख रहे हैं", "Rs. 5 crore raised, says Dr. Rao"):
        assert clean_text(text) == text


def test_clean_text_does_not_cut_words_that_merely_contain_a_prefix() -> None:
    assert clean_text("Claimants wait for payout") == "Claimants wait for payout"
    assert clean_text("The fact check team arrived") == "The fact check team arrived"
    assert clean_text("Boom in housing prices continues") == "Boom in housing prices continues"
    assert clean_text("Claims of fraud rise in the state") == "Claims of fraud rise in the state"
    assert clean_text("Video games sales rose 5% in 2020") == "Video games sales rose 5% in 2020"


@pytest.mark.parametrize("empty", [None, float("nan"), "", "   ", "https://t.co/only", "@a @b"])
def test_clean_text_returns_empty_string_for_nothing(empty: object) -> None:
    assert clean_text(empty) == ""


def test_clean_text_is_idempotent() -> None:
    once = clean_text("RT @a: Fact Check: “Big” news https://x.co/1 #tag - BOOM")
    assert once == "\"Big\" news tag"
    assert clean_text(once) == once
