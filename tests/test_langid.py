"""Language checks must reject look-alikes (Spanish, French, Marathi, Nepali) and keep short headlines."""

from __future__ import annotations

import pytest

from fnd.langid import is_english, is_hindi

ENGLISH = [
    "Arbidol is a miracle cure for COVID-19.",
    "Sriramulu could face same fate as Reddys, BJP says as Karnataka minister threatens to quit",
    "Sachin Tendulkar slams BCCI",                     # no function words: benefit of the doubt
    "Onion costliest at Rs 100 a kg in Bengaluru; lowest at Rs 35/kg in just 2 cities",
    "The cafe in Zoe's street was closed",
]
NOT_ENGLISH = [
    "El 90% de las mujeres que ingresan (a las cárceles) son jefas de hogar y el 85%, cuando ingresan, son madres",
    "une page Facebook portant le logo et le nom du Port Autonome de Douala et prétendant recruter pour divers postes",
    "Regiones Metropolitana, O'Higgins y Maule pasan de alerta a alarma por precipitaciones",
    "Der Präsident hat die Rede nicht gehalten und die Presse ist weg",
    "Video ini menunjukkan banjir di Jakarta dan tidak benar",
    "यह पूरी तरह हिंदी में लिखा हुआ वाक्य है",
    "",
]
HINDI = [
    "दिल्ली में आज बारिश हुई",
    "प्रधानमंत्री ने आज संसद में बजट पेश किया और कहा कि विकास होगा",
    "वायरल वीडियो में केले बेचते हुए दिख रहा व्यक्ति पाकिस्तानी नहीं है",  # "केले" = bananas is Hindi
    "Video: नरेंद्र मोदी के मंच पर ममता बनर्जी",
]
NOT_HINDI = [
    "पंजाबचे सुपुत्र धर्मेंद्र यांनी या नश्वर जगाचा निरोप घेतला",       # Marathi
    "मुंबईत पाऊस झाला आणि लोकल उशिरा धावत आहे",                       # Marathi
    "सरकारले नयाँ नीति ल्याएको छ र जनता खुसी हुन्छ",                    # Nepali
    "Delhi me aaj barish hui",                                            # romanised: not Devanagari
    "",
]


@pytest.mark.parametrize("text", ENGLISH)
def test_english_accepted(text: str) -> None:
    assert is_english(text)


@pytest.mark.parametrize("text", NOT_ENGLISH)
def test_other_languages_rejected_as_english(text: str) -> None:
    assert not is_english(text)


@pytest.mark.parametrize("text", HINDI)
def test_hindi_accepted(text: str) -> None:
    assert is_hindi(text)


@pytest.mark.parametrize("text", NOT_HINDI)
def test_marathi_nepali_and_romanised_rejected_as_hindi(text: str) -> None:
    assert not is_hindi(text)


@pytest.mark.parametrize("text, expected", [
    ("The council approved the budget on Monday", "en"),
    ("दिल्ली में आज बारिश हुई", "hi"),
    ("Yeh video puri tarah se farzi hai, isse share mat karo", "hinglish"),
    ("Delhi me aaj barish hui hai aur sab log ghar pe hain", "hinglish"),
    ("पंजाबचे सुपुत्र धर्मेंद्र यांनी या नश्वर जगाचा निरोप घेतला", "other"),
    ("El gobierno dijo que la ley fue aprobada por el congreso", "other"),
    ("今日は雨です", "other"),
    ("12345 67890", "other"),
    ("", "empty"),
    ("   \n ", "empty"),
    ("Modi says India will host the summit, ke liye", "en"),     # one stray Hindi word is not Hinglish
])
def test_detect_language(text: str, expected: str) -> None:
    from fnd.langid import detect_language
    assert detect_language(text) == expected
