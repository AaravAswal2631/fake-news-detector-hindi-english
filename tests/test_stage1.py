"""Stage 1 tests: text helpers, downloading, loaders and audit measurements.

All tests use tiny files created on the fly, so they run offline. The last test
reads the real downloaded data and is skipped if it has not been downloaded.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from fnd import audit
from fnd.config import PROJECT_ROOT
from fnd.data import download, loaders
from fnd.data.sources import SOURCES, Source
from fnd.text import has_debunk_word, normalise_text, script_shares, starts_with_debunk_prefix

HI_FAKE = "यह वीडियो फर्जी है"
HI_REAL = "दिल्ली में आज बारिश हुई"


# ------------------------------------------------------------------ text.py ---


def test_normalise_text_matches_different_spellings_of_the_same_story() -> None:
    a = "Breaking: PM visits Delhi!! https://t.co/abc @someone"
    b = "breaking pm visits delhi"
    assert normalise_text(a) == normalise_text(b)


def test_normalise_text_merges_hindi_letter_variants_and_invisible_characters() -> None:
    assert normalise_text("ज़") == normalise_text("ज़")
    assert normalise_text("फ‍र्जी") == normalise_text("फर्जी")
    assert normalise_text("फ़र्ज़ी ख़बर") == normalise_text("फर्जी खबर")  # with and without the dot (nukta)


def test_normalise_text_keeps_hindi_vowel_signs() -> None:
    assert normalise_text("वीडियो, फर्जी है।") == "वीडियो फर्जी है"


def test_script_shares() -> None:
    assert script_shares(HI_FAKE)["devanagari"] == 1.0
    assert script_shares("hello world")["latin"] == 1.0
    mixed = script_shares("abcd हिंदी")
    assert 0 < mixed["devanagari"] < 1 and 0 < mixed["latin"] < 1
    assert abs(sum(mixed.values()) - 1) < 1e-9
    assert script_shares("1234 ।")["devanagari"] == 0.0  # digits and danda do not count
    assert script_shares("") == {"devanagari": 0.0, "latin": 0.0, "other": 0.0}
    assert script_shares("বাংলা")["other"] == 1.0


def test_debunk_detection() -> None:
    assert has_debunk_word("This VIRAL video is misleading")
    assert has_debunk_word("यह दावा गलत है")
    assert not has_debunk_word("The council approved the budget")
    assert starts_with_debunk_prefix('  "Fact Check: no, he did not say that')
    assert starts_with_debunk_prefix("फ़ैक्ट चेक: क्या ऐसा हुआ?")
    assert not starts_with_debunk_prefix("The fact check was late")


# -------------------------------------------------------------- download.py ---


def _local_source(tmp_path: Path, content: bytes = b"hello data") -> Source:
    origin = tmp_path / "origin.txt"
    origin.write_bytes(content)
    return Source("demo", "demo", "none", {"demo.txt": origin.as_uri()}, pinned=True)


def test_download_records_fingerprint_and_skips_second_time(tmp_path: Path) -> None:
    source, raw, manifest = _local_source(tmp_path), tmp_path / "raw", {}
    download.fetch_source(source, raw, manifest)
    entry = manifest["demo"]["demo.txt"]
    assert (raw / "demo" / "demo.txt").read_bytes() == b"hello data"
    assert entry["bytes"] == 10 and len(entry["sha256"]) == 64
    assert not list((raw / "demo").glob("*.part"))
    # second run: file exists, fingerprint matches, nothing is fetched again
    (tmp_path / "origin.txt").write_bytes(b"CHANGED upstream")
    download.fetch_source(source, raw, manifest)
    assert (raw / "demo" / "demo.txt").read_bytes() == b"hello data"


def test_download_detects_a_changed_local_file_and_force_repairs_it(tmp_path: Path) -> None:
    source, raw, manifest = _local_source(tmp_path), tmp_path / "raw", {}
    download.fetch_source(source, raw, manifest)
    (raw / "demo" / "demo.txt").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="differs from the fingerprint"):
        download.fetch_source(source, raw, manifest)
    download.fetch_source(source, raw, manifest, force=True)
    assert (raw / "demo" / "demo.txt").read_bytes() == b"hello data"


def test_download_refuses_plain_http(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        download.download_file("http://example.com/x", tmp_path / "x")


def test_every_pinned_source_has_a_fixed_version_in_its_url() -> None:
    for source in SOURCES.values():
        for url in source.files.values():
            assert url.startswith("https://")
            if source.pinned and ("github" in url or "huggingface" in url):
                assert any(len(part) == 40 for part in url.split("/")), f"no commit id in {url}"


# --------------------------------------------------------------- loaders.py ---


def _xlsx_bytes(rows: list[list[str]]) -> bytes:
    workbook = openpyxl.Workbook()
    for row in rows:
        workbook.active.append(row)
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def _check_schema(frame: pd.DataFrame) -> None:
    assert list(frame.columns[: len(loaders.COLUMNS)]) == loaders.COLUMNS
    assert str(frame["label"].dtype) == "Int8"


def test_rating_to_label() -> None:
    assert loaders.rating_to_label("FALSE") == 1
    assert loaders.rating_to_label(" Mostly False. ") == 1
    assert loaders.rating_to_label("भ्रामक") == 1
    assert loaders.rating_to_label("True") == 0
    assert loaders.rating_to_label("Pants on Fire!") == 1
    assert loaders.rating_to_label("Four Pinocchios") == 1
    assert loaders.rating_to_label("Half True") is None
    assert loaders.rating_to_label("Partly False") is None
    assert loaders.rating_to_label("Mixture") is None
    assert loaders.rating_to_label("") is None


def test_load_claimreview(tmp_path: Path) -> None:
    def item(claim: str, rating: str, url: str) -> dict:
        return {"item": [{"claimReviewed": claim, "reviewRating": {"alternateName": rating}, "url": url, "datePublished": "2023-05-01"}]}

    feed = {"dataFeedElement": [
        item(HI_FAKE, "झूठ", "https://www.vishvasnews.com/a"),
        item("Video shows a flood in Delhi", "False", "https://factly.in/b"),
        item("Budget raised by 4%", "True", "https://factly.in/c"),
        item("मराठी दावा", "False", "https://marathi.factcrescendo.com/d"),
        item("বাংলা দাবি", "False", "https://x.org/e"),
        {"item": None},
    ]}
    folder = tmp_path / "claimreview"
    folder.mkdir()
    (folder / "claimreview.json").write_text(json.dumps(feed, ensure_ascii=False), encoding="utf-8")
    frame = loaders.load_claimreview(folder)
    _check_schema(frame)
    assert frame["language"].tolist() == ["hi", "en", "en", "mr", "other"]
    assert frame["label"].tolist() == [1, 1, 0, 1, 1]
    assert frame["origin"].tolist()[:2] == ["vishvasnews.com", "factly.in"]
    assert frame["year"].iloc[0] == "2023"


def test_load_constraint_hi_keeps_only_fake_and_non_hostile(tmp_path: Path) -> None:
    for name in ("train", "valid", "test"):
        pd.DataFrame(
            {"Unique ID": [1, 2, 3, 4], "Post": [HI_FAKE, HI_REAL, "नफ़रत", "सब"],
             "Labels Set": ["fake", "non-hostile", "hate,offensive", "defamation,fake"]}
        ).to_csv(tmp_path / f"{name}.csv", index=False, encoding="utf-8-sig")
    frame = loaders.load_constraint_hi(tmp_path)
    _check_schema(frame)
    assert frame["label"].tolist()[:4] == [1, 0, pd.NA, 1]
    assert set(frame["orig_split"]) == {"train", "valid", "test"}


def test_load_constraint_en_and_liar2_and_ifnd(tmp_path: Path) -> None:
    for name in ("Constraint_Train.csv", "Constraint_Val.csv", "english_test_with_labels.csv"):
        pd.DataFrame({"id": [1, 2], "tweet": ["a cure", "cases rise"], "label": ["fake", "real"]}).to_csv(tmp_path / name, index=False)
    en = loaders.load_constraint_en(tmp_path)
    _check_schema(en)
    assert en["label"].tolist()[:2] == [1, 0]

    for name in ("train", "valid", "test"):
        pd.DataFrame({"id": range(6), "label": [0, 1, 2, 3, 4, 5], "statement": list("abcdef")}).to_csv(tmp_path / f"{name}.csv", index=False)
    liar = loaders.load_liar2(tmp_path)
    _check_schema(liar)
    assert liar["label"].tolist()[:6] == [1, 1, pd.NA, pd.NA, 0, 0]

    pd.DataFrame({"id": [1, 2, 3], "Statement": ["Fact Check: x", "Mayor opens bridge", "odd"], "Web": ["ALTNEWS", "THEPRINT", "X"],
                  "Label": ["Fake", "TRUE", "other"]}).to_csv(tmp_path / "IFND.csv", index=False)
    ifnd = loaders.load_ifnd(tmp_path)
    _check_schema(ifnd)
    assert ifnd["label"].tolist() == [1, 0, pd.NA]


def test_load_xfact_hi_filters_language_and_maps_labels(tmp_path: Path) -> None:
    for name in ("train.all", "dev.all", "test.all", "ood"):
        pd.DataFrame(
            {"language": ["hi", "pt", "hi", "hi"], "site": ["aajtak.in", "x.br", "aajtak.in", "aajtak.in"], "claim": [HI_FAKE, "texto", "दावा", "तीसरा"],
             "label": ["false", "false", "partly true/misleading", "mostly false"]}
        ).to_csv(tmp_path / f"{name}.tsv", sep="\t", index=False)
    frame = loaders.load_xfact_hi(tmp_path)
    _check_schema(frame)
    assert len(frame) == 12 and set(frame["language"]) == {"hi"}
    assert frame["label"].tolist()[:3] == [1, pd.NA, 1]


def test_load_isot_and_bsakash_and_evidence_sets(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("News _dataset/Fake.csv", pd.DataFrame({"title": ["T1"], "text": ["WATCH this"], "subject": ["News"], "date": ["x"]}).to_csv(index=False))
        z.writestr("News _dataset/True.csv", pd.DataFrame({"title": ["T2"], "text": ["WASHINGTON (Reuters) - news"], "subject": ["worldnews"], "date": ["x"]}).to_csv(index=False))
    (tmp_path / "isot.zip").write_bytes(buffer.getvalue())
    isot = loaders.load_isot(tmp_path)
    _check_schema(isot)
    assert isot["label"].tolist() == [1, 0] and isot["title"].tolist() == ["T1", "T2"]

    header = ["URL", "Title", "Authors", "Summary", "Keywords", "dates"]
    (tmp_path / "authentic.xlsx").write_bytes(_xlsx_bytes([header, ["https://www.bhaskar.com/a", HI_REAL, "", "", "", ""]]))
    (tmp_path / "fake.xlsx").write_bytes(_xlsx_bytes([header, ["https://www.vishvasnews.com/b", "Fact Check: " + HI_FAKE, "", "", "", ""]]))
    assert loaders.load_bsakash_real(tmp_path)["label"].tolist() == [0]
    fake = loaders.load_bsakash_fake(tmp_path)
    assert fake["label"].tolist() == [1] and fake["origin"].tolist() == ["vishvasnews.com"]

    (tmp_path / "fake_news_test.json").write_text(json.dumps([{"input": HI_FAKE, "output": "Fake"}, {"input": HI_REAL, "output": "Real"}], ensure_ascii=False), encoding="utf-8")
    assert loaders.load_llamalens_hi(tmp_path)["label"].tolist() == [1, 0]

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("Hindi_fake_news/1.txt", HI_FAKE)
        z.writestr("Hindi_real_news/1.txt", HI_REAL)
        z.writestr("__MACOSX/Hindi_real_news/._1.txt", "junk")
        z.writestr("Hindi_real_news/empty.txt", "")
    (tmp_path / "hindi_news.zip").write_bytes(buffer.getvalue())
    zen = loaders.load_zenodo_hi(tmp_path)
    assert sorted(zen["label"].tolist()) == [0, 1] and len(zen) == 2

    cols = ["id", "Fact_Check_Source", "Statement", "Language", "Label"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("b.xlsx", _xlsx_bytes([cols, ["1", "Alt News", HI_FAKE, "Hindi", "0"], ["2", "X", "tamil text", "Tamil", "1"]]))
    (tmp_path / "bharatfakenewskosh.zip").write_bytes(buffer.getvalue())
    bfnk = loaders.load_bfnk(tmp_path)
    assert len(bfnk) == 1 and bfnk["label"].isna().all() and bfnk["raw_label"].tolist() == ["0"]


def test_read_xlsx_pads_short_rows() -> None:
    frame = loaders._read_xlsx(_xlsx_bytes([["a", "b", "c"], ["1"], ["2", "3", "4"]]))
    assert frame.shape == (2, 3) and frame["c"].isna().tolist() == [True, False]


def test_host_handles_missing_and_odd_links() -> None:
    assert loaders._host("https://www.example.com/a?b=1") == "example.com"
    assert loaders._host(float("nan")) is None and loaders._host(None) is None
    assert loaders._host("not a link") is None


def test_every_view_points_at_a_known_source() -> None:
    assert {v.source for v in loaders.VIEWS.values()} <= set(SOURCES)
    assert {v.role for v in loaders.VIEWS.values()} == {"train", "test", "evidence"}


# ----------------------------------------------------------------- audit.py ---


def _toy(n: int = 600, leak: str | None = None) -> pd.DataFrame:
    """Half fake, half real. `leak` makes fake texts longer ("length") or tagged ("tag")."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        fake = i % 2 == 0
        words = [f"word{rng.integers(0, 40)}" for _ in range(rng.integers(8, 14))]
        if leak == "length" and fake:
            words += ["extra"] * 30
        if leak == "tag" and fake:
            words.append("zzmarker")
        rows.append((f"{i} " + " ".join(words), int(fake), "en", "toy", "siteA" if fake else "siteB", None, None))
    frame = pd.DataFrame(rows, columns=loaders.COLUMNS)
    frame["label"] = pd.array(frame["label"], dtype="Int8")
    return frame


def test_style_only_model_finds_a_length_shortcut_but_not_in_fair_data() -> None:
    assert audit.shortcut_auc(_toy(), seed=42) < 0.65
    assert audit.shortcut_auc(_toy(leak="length"), seed=42) > 0.95


def test_top_words_reveals_a_leaked_marker() -> None:
    assert "zzmarker" in audit.top_words(_toy(leak="tag"), seed=42)["fake"]


def test_shortcut_tests_skip_tiny_datasets() -> None:
    tiny = _toy(40)
    assert audit.shortcut_auc(tiny, 42) is None and audit.top_words(tiny, 42) is None


def test_origin_purity() -> None:
    assert audit.origin_purity(_toy())["purity"] == 1.0
    mixed = _toy()
    mixed["origin"] = "same-site"
    assert audit.origin_purity(mixed)["purity"] == 0.5
    mixed["origin"] = None
    assert audit.origin_purity(mixed) is None


def test_profile_counts_duplicates_empties_and_conflicts() -> None:
    frame = pd.DataFrame(
        {"text": ["Same story.", "same story", "Other", "", "Other"], "label": pd.array([1, 0, 1, 1, 1], dtype="Int8"),
         "language": "en", "source": "t", "origin": None, "orig_split": None, "raw_label": None}
    )
    p = audit.profile(frame, seed=42)
    assert p["rows"] == 5 and p["empty_text"] == 1
    assert p["exact_duplicate_rows"] == 1      # "Other" twice
    assert p["near_duplicate_rows"] == 2       # "Same story" + "Other"
    assert p["same_text_both_labels"] == 1     # "same story" is both fake and real
    assert p["labels"] == {"fake": 4, "real": 1}


def test_profile_of_unlabelled_dataset_groups_by_raw_label() -> None:
    frame = pd.DataFrame(
        {"text": ["फैक्ट चेक: यह", "दावा गलत", "सामान्य खबर"], "label": pd.array([None] * 3, dtype="Int8"), "language": "hi",
         "source": "t", "origin": None, "orig_split": None, "raw_label": ["0", "0", "1"]}
    )
    p = audit.profile(frame, seed=42)
    assert set(p["by_group"]) == {"0", "1"} and p["by_group"]["0"]["debunk_word_pct"] == 100.0


def test_overlap_between_datasets() -> None:
    a = pd.DataFrame({"text": ["Breaking news about the flood today", "unique to a here"]})
    b = pd.DataFrame({"text": ["breaking news about the flood today!", "unique to b over here"]})
    result = audit.overlap({"a": a, "b": b})
    assert [(r["a"], r["b"], r["shared_texts"]) for r in result] == [("a", "b", 1)]
    a["origin"] = ["siteX", "siteY"]
    assert audit.overlap({"a": a, "b": b})[0]["where"] == {"a": {"siteX": 1}}


def test_profile_reports_broken_characters_per_label() -> None:
    frame = pd.DataFrame(
        {"text": ["nation�s heroes", "clean text here", "other � one", "fine"], "label": pd.array([0, 0, 1, 1], dtype="Int8"),
         "language": "en", "source": "t", "origin": None, "orig_split": None, "raw_label": None}
    )
    groups = audit.profile(frame, seed=42)["by_group"]
    assert groups["real"]["broken_char_pct"] == 50.0 and groups["fake"]["broken_char_pct"] == 50.0
    assert groups["real"]["empty_pct"] == 0.0


def test_markdown_report_has_every_section() -> None:
    result = {"seed": 42, "datasets": {"toy": {"role": "train", "source": "toy", **audit.profile(_toy(), 42)}}, "overlap_between_datasets": []}
    md = audit.to_markdown(result)
    for heading in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6."):
        assert heading in md


# ------------------------------------------------------------- real data ---


@pytest.mark.data
@pytest.mark.parametrize("name", list(loaders.VIEWS))
def test_real_data_loads_into_the_standard_table(name: str) -> None:
    view = loaders.VIEWS[name]
    folder = PROJECT_ROOT / "data" / "raw" / view.source
    if not all((folder / f).exists() for f in SOURCES[view.source].files):
        pytest.skip(f"{view.source} not downloaded")
    frame = loaders.load_view(name, PROJECT_ROOT / "data" / "raw")
    _check_schema(frame)
    assert len(frame) > 100
    assert (frame["text"].str.len() > 0).mean() > 0.9
