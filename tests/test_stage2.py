"""Stage 2 tests: every rule of the dataset builder, on small made-up tables."""

from __future__ import annotations

import pandas as pd
import pytest

from fnd import build_dataset as bd
from fnd.data.loaders import COLUMNS
from fnd.text import normalise_text


def en(i: int, tag: str = "") -> str:
    return f"Officials announce plan number {i} for the {tag} district budget"


def hi(i: int) -> str:
    return f"यह खबर नंबर {i} के बारे में बहुत जरूरी जानकारी है"


def table(name: str, rows: list[tuple]) -> pd.DataFrame:
    """rows: (text, label or None, language, origin)."""
    frame = pd.DataFrame(rows, columns=["text", "label", "language", "origin"])
    frame["label"] = pd.array(frame["label"], dtype="Int8")
    frame["source"] = name
    frame["orig_split"] = None
    frame["raw_label"] = None
    return frame[COLUMNS]


def toy_frames(n: int = 60) -> dict[str, pd.DataFrame]:
    return {
        "constraint_hi": table("constraint_hi", [(hi(i), i % 2, "hi", None) for i in range(n)]),
        "constraint_en": table("constraint_en", [(en(i, "alpha"), i % 2, "en", None) for i in range(n)]),
        "claimreview": table("claimreview", [(en(1000 + i, "beta"), 1, "en", "factly.in") for i in range(n)]),
        "bsakash_real": table("bsakash_real", [(hi(2000 + i), 0, "hi", "bhaskar.com") for i in range(n)]),
        "ifnd": table("ifnd", [(en(3000 + i, "gamma"), 0, "en", "THEPRINT") for i in range(n)]),
        "liar2": table("liar2", [(en(9000 + i, "delta"), i % 2, "en", None) for i in range(10)]),
        "xfact_hi": table("xfact_hi", [(hi(9000 + i), 1, "hi", "aajtak.in") for i in range(10)]),
        "isot": table("isot", [(en(8000 + i, "epsilon"), i % 2, "en", "politicsNews") for i in range(10)]),
    }


def keys(df: pd.DataFrame) -> set[str]:
    return set(df["text"].map(normalise_text))


def all_train_rows(result: bd.BuildResult) -> pd.DataFrame:
    return pd.concat(result.splits.values())


# ----------------------------------------------------------- selection rules ---


def test_politifact_unlabelled_marathi_and_other_languages_are_excluded_from_claimreview() -> None:
    rows = [
        (en(1), 1, "en", "politifact.com"), (en(2), 1, "en", "factly.in"), (en(3), None, "en", "factly.in"),
        (hi(4), 1, "mr", "marathi.factcrescendo.com"), ("বাংলা দাবি আছে এখানে", 1, "other", "x.org"), (hi(5), 1, "hi", "vishvasnews.com"),
    ]
    kept = bd.select_rows("claimreview", table("claimreview", rows))
    assert kept["text"].tolist() == [en(2), hi(5)]


def test_only_the_real_half_of_ifnd_is_used() -> None:
    kept = bd.select_rows("ifnd", table("ifnd", [(en(1), 0, "en", "A"), (en(2), 1, "en", "AUGMENT"), (en(3), None, "en", "B")]))
    assert kept["label"].tolist() == [0]


def test_constraint_keeps_only_labelled_rows() -> None:
    kept = bd.select_rows("constraint_hi", table("constraint_hi", [(hi(1), 1, "hi", None), (hi(2), None, "hi", None)]))
    assert len(kept) == 1


# ------------------------------------------------------------- build rules ---


def test_cleaning_is_applied_and_short_or_wrong_language_texts_are_dropped() -> None:
    frames = toy_frames()
    frames["claimreview"] = table("claimreview", [
        ("Fact Check: " + en(1, "beta") + " https://t.co/x", 1, "en", "factly.in"),
        ("two words", 1, "en", "factly.in"),
        ("यह पूरी तरह हिंदी में लिखा हुआ वाक्य है", 1, "en", "factly.in"),  # Hindi text labelled English
    ])
    result = bd.build(frames, seed=42)
    claim = all_train_rows(result).query("source == 'claimreview'")["text"].tolist()
    assert claim == [en(1, "beta")]


def test_spanish_labelled_english_and_marathi_labelled_hindi_are_dropped() -> None:
    frames = toy_frames()
    frames["claimreview"] = table("claimreview", [
        ("El gobierno dijo que la ley fue aprobada por el congreso", 1, "en", "x.org"),
        ("पंजाबचे सुपुत्र धर्मेंद्र यांनी या नश्वर जगाचा निरोप घेतला", 1, "hi", "x.org"),
        (en(1, "beta"), 1, "en", "factly.in"),
    ])
    assert all_train_rows(bd.build(frames, 42)).query("source == 'claimreview'")["text"].tolist() == [en(1, "beta")]


def test_texts_found_in_a_test_dataset_never_reach_training() -> None:
    frames = toy_frames()
    leaked = en(9000 + 3, "delta")  # exactly a LIAR2 text
    frames["ifnd"] = table("ifnd", [(leaked, 0, "en", "A"), (leaked.upper() + "!!", 0, "en", "A"), (en(5000, "gamma"), 0, "en", "A")])
    train_keys = keys(all_train_rows(bd.build(frames, 42)))
    assert normalise_text(leaked) not in train_keys
    assert normalise_text(en(5000, "gamma")) in train_keys


def test_a_text_with_both_labels_is_dropped_everywhere() -> None:
    frames = toy_frames()
    both = en(7777, "zeta")
    frames["constraint_en"] = table("constraint_en", [(both, 1, "en", None), (en(1, "alpha"), 1, "en", None)])
    frames["ifnd"] = table("ifnd", [(both, 0, "en", "A"), (en(3001, "gamma"), 0, "en", "A")])
    assert normalise_text(both) not in keys(all_train_rows(bd.build(frames, 42)))


def test_duplicate_keeps_the_copy_from_the_higher_priority_source() -> None:
    frames = toy_frames()
    same = en(6666, "eta")
    frames["constraint_en"] = table("constraint_en", [(same, 0, "en", None)])
    frames["ifnd"] = table("ifnd", [(same.lower(), 0, "en", "A"), (en(3001, "gamma"), 0, "en", "A")])
    rows = all_train_rows(bd.build(frames, 42))
    match = rows[rows["text"].map(normalise_text) == normalise_text(same)]
    assert match["source"].tolist() == ["constraint_en"]


def test_cap_limits_each_language_source_label_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bd, "CAP_PER_GROUP", 10)
    rows = all_train_rows(bd.build(toy_frames(), 42))
    assert rows.groupby(["language", "source", "label"]).size().max() <= 10


# ------------------------------------------------------------------ splits ---


def test_splits_do_not_share_any_text_and_have_the_requested_proportions() -> None:
    result = bd.build(toy_frames(200), 42)
    sets = [keys(df) for df in result.splits.values()]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    total = sum(len(df) for df in result.splits.values())
    assert 0.68 < len(result.splits["train"]) / total < 0.72
    assert 0.13 < len(result.splits["val"]) / total < 0.17
    assert 0.13 < len(result.splits["test"]) / total < 0.17


def test_every_split_has_the_same_mix_of_groups() -> None:
    result = bd.build(toy_frames(200), 42)
    shares = {name: df.groupby(["language", "source", "label"]).size() / len(df) for name, df in result.splits.items()}
    assert (shares["train"] - shares["test"]).abs().max() < 0.02


def test_build_is_repeatable_and_the_seed_matters() -> None:
    a, b, c = (bd.build(toy_frames(), s) for s in (42, 42, 7))
    assert a.splits["train"].equals(b.splits["train"])
    assert not a.splits["train"]["id"].equals(c.splits["train"]["id"])


def test_output_tables_have_the_documented_columns_and_types() -> None:
    result = bd.build(toy_frames(), 42)
    for df in [*result.splits.values(), *result.evals.values()]:
        assert list(df.columns) == bd.OUT_COLUMNS
        assert df["label"].dtype.kind == "i" and df["id"].is_unique
    assert set(result.evals) == set(bd.EVAL_VIEWS)
    assert result.evals["xfact_hi"]["label"].eq(1).all()


def test_funnel_counts_never_increase() -> None:
    funnel = bd.build(toy_frames(), 42).funnel
    for source in bd.TRAIN_PRIORITY:
        counts = [n for _, n in sorted(funnel[source].items())]
        assert counts == sorted(counts, reverse=True)
