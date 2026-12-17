"""Read each dataset into one standard table.

Every loader returns a DataFrame with the columns in COLUMNS:

    text       the claim, headline or post (unchanged: cleaning happens in Stage 2)
    label      1 = fake, 0 = real, <NA> = not usable for training (see each loader)
    language   "hi", "en", "mr" (Marathi) or "other"
    source     name of the dataset view
    origin     publisher / site / topic, used to test if the origin gives away the label
    orig_split the split the dataset authors gave (train/valid/test), if any
    raw_label  the original label text, kept so nothing is lost

Raw files are only ever read here (CSV, TSV, JSON, XLSX and ZIP members in memory).
"""

from __future__ import annotations

import csv
import io
import json
import unicodedata
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import openpyxl
import pandas as pd

from fnd.text import script_shares

COLUMNS = ["text", "label", "language", "source", "origin", "orig_split", "raw_label"]

# ----- label rules for ClaimReview ratings (compared after lower-casing) -----
# Fake: the fact-checker says the claim is wrong or wrongly presented.
FAKE_RATINGS = {
    "false", "fake", "misleading", "mostly false", "altered", "missing context", "fabricated", "hoax",
    "pants on fire", "four pinocchios", "fact crescendo rating: false", "fact crescendo rating false",
    "भ्रामक", "झूठ", "झूठी", "असत्य", "फ़ेक", "फेक", "फर्जी", "गलत", "ग़लत",
}
# Real: the fact-checker says the claim is correct.
TRUE_RATINGS = {"true", "mostly true", "correct", "real", "real news", "सच", "सही", "सत्य"}
# Everything else ("partly false", "mixture", "half true", "unproven"...) is left
# unlabelled on purpose: it is neither clearly fake nor clearly real.

# ----- LIAR2 numeric labels (verified against the dataset's published counts) -----
LIAR2_FAKE = {0, 1}   # 0 pants-on-fire, 1 false
LIAR2_REAL = {4, 5}   # 4 mostly-true, 5 true  (2 barely-true and 3 half-true are left out)

# ----- X-Fact labels -----
XFACT_FAKE = {"false", "mostly false"}


def _clean_rating(rating: str) -> str:
    return unicodedata.normalize("NFKC", rating).strip().strip(".!").casefold()


def rating_to_label(rating: str) -> int | None:
    """Map a fact-checker's rating text to 1 (fake), 0 (real) or None (unclear)."""
    cleaned = _clean_rating(rating)
    if cleaned in FAKE_RATINGS:
        return 1
    if cleaned in TRUE_RATINGS:
        return 0
    return None


def _frame(
    text: list[str],
    label: list[int | None],
    language: str | list[str],
    source: str,
    origin: list[str | None] | None = None,
    orig_split: str | list[str] | None = None,
    raw_label: list[str] | None = None,
    **extra: list,
) -> pd.DataFrame:
    """Assemble the standard table (and any extra columns)."""
    n = len(text)
    data = {
        "text": pd.Series(text, dtype="string").fillna(""),
        "label": pd.array(label, dtype="Int8"),
        "language": language if isinstance(language, list) else [language] * n,
        "source": [source] * n,
        "origin": origin if origin is not None else [None] * n,
        "orig_split": orig_split if isinstance(orig_split, list) else [orig_split] * n,
        "raw_label": raw_label if raw_label is not None else [None] * n,
    }
    data.update(extra)
    return pd.DataFrame(data)


def _host(url: object) -> str | None:
    """Website name of a link, without a leading 'www.' (None if there is no link)."""
    if not isinstance(url, str):  # missing cells arrive as None or NaN
        return None
    host = urlparse(url).netloc.lower()
    return host.removeprefix("www.") or None


def _read_xlsx(content: bytes | Path) -> pd.DataFrame:
    """Read the first sheet of an .xlsx as text (first row = column names)."""
    source = io.BytesIO(content) if isinstance(content, bytes) else content
    workbook = openpyxl.load_workbook(source, read_only=True, data_only=True)
    rows = workbook.worksheets[0].iter_rows(values_only=True)
    header = [str(h) for h in next(rows)]
    width = len(header)
    # Spreadsheets may store short rows (trailing empty cells): pad them to the header's width.
    frame = pd.DataFrame([(list(row) + [None] * width)[:width] for row in rows], columns=header)
    workbook.close()
    return frame


# ------------------------------------------------------------------ loaders ---


def load_claimreview(folder: Path) -> pd.DataFrame:
    """Claims reviewed by fact-checkers. Almost all are false: this is our "fake" side."""
    feed = json.loads((folder / "claimreview.json").read_text(encoding="utf-8"))
    rows: list[tuple[str, str, str | None, str]] = []
    for element in feed["dataFeedElement"]:
        for item in element.get("item") or []:
            claim = (item.get("claimReviewed") or "").strip()
            rating = ((item.get("reviewRating") or {}).get("alternateName") or "").strip()
            rows.append((claim, rating, _host(item.get("url")), (item.get("datePublished") or "")[:4]))
    del feed
    text = [r[0] for r in rows]
    language = []
    for claim, _, host, _ in rows:
        shares = script_shares(claim)
        if shares["devanagari"] >= 0.5:
            language.append("mr" if host and "marathi" in host else "hi")
        else:
            language.append("en" if shares["latin"] >= 0.9 else "other")
    return _frame(
        text, [rating_to_label(r[1]) for r in rows], language, "claimreview",
        origin=[r[2] for r in rows], raw_label=[r[1] for r in rows], year=[r[3] for r in rows],
    )


def load_constraint_hi(folder: Path) -> pd.DataFrame:
    """Hindi social-media posts. Fake = tagged "fake"; Real = "non-hostile" only.

    Posts that are hostile but not fake (hate, offensive, defamation) are unlabelled:
    they are not "real news" either.
    """
    parts = []
    for name in ("train", "valid", "test"):
        raw = pd.read_csv(folder / f"{name}.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
        tags = raw["Labels Set"].str.split(",").map(set)
        label = [1 if "fake" in t else 0 if t == {"non-hostile"} else None for t in tags]
        parts.append(_frame(raw["Post"].tolist(), label, "hi", "constraint_hi", orig_split=name, raw_label=raw["Labels Set"].tolist()))
    return pd.concat(parts, ignore_index=True)


def _bsakash(folder: Path, name: str, label: int, source: str) -> pd.DataFrame:
    raw = _read_xlsx(folder / f"{name}.xlsx")
    return _frame(
        raw["Title"].fillna("").astype(str).tolist(), [label] * len(raw), "hi", source,
        origin=[_host(u) for u in raw["URL"]], raw_label=[name] * len(raw),
    )


def load_bsakash_real(folder: Path) -> pd.DataFrame:
    """Hindi headlines from news sites: our Hindi "real" side."""
    return _bsakash(folder, "authentic", 0, "bsakash_real")


def load_bsakash_fake(folder: Path) -> pd.DataFrame:
    """Headlines of fact-check articles about fake news (audited, not trained on)."""
    return _bsakash(folder, "fake", 1, "bsakash_fake")


def load_constraint_en(folder: Path) -> pd.DataFrame:
    """English COVID-19 posts, labelled real/fake by the shared-task organisers."""
    files = {"train": "Constraint_Train.csv", "valid": "Constraint_Val.csv", "test": "english_test_with_labels.csv"}
    parts = []
    for split, name in files.items():
        raw = pd.read_csv(folder / name, dtype=str, keep_default_na=False)
        label = [{"fake": 1, "real": 0}.get(v) for v in raw["label"]]
        parts.append(_frame(raw["tweet"].tolist(), label, "en", "constraint_en", orig_split=split, raw_label=raw["label"].tolist()))
    return pd.concat(parts, ignore_index=True)


def load_ifnd(folder: Path) -> pd.DataFrame:
    """Indian English headlines. Real half = news headlines; fake half = fact-check headlines."""
    raw = pd.read_csv(folder / "IFND.csv", dtype=str, keep_default_na=False, encoding_errors="replace")
    label = [{"Fake": 1, "TRUE": 0}.get(v) for v in raw["Label"]]
    return _frame(raw["Statement"].tolist(), label, "en", "ifnd", origin=raw["Web"].tolist(), raw_label=raw["Label"].tolist())


def load_liar2(folder: Path) -> pd.DataFrame:
    """US political statements rated by PolitiFact. Middle ratings are left unlabelled."""
    parts = []
    for name in ("train", "valid", "test"):
        raw = pd.read_csv(folder / f"{name}.csv", usecols=["label", "statement"], dtype={"label": int, "statement": str}, keep_default_na=False)
        label = [1 if v in LIAR2_FAKE else 0 if v in LIAR2_REAL else None for v in raw["label"]]
        parts.append(_frame(raw["statement"].tolist(), label, "en", "liar2", orig_split=name, raw_label=raw["label"].astype(str).tolist()))
    return pd.concat(parts, ignore_index=True)


def load_xfact_hi(folder: Path) -> pd.DataFrame:
    """Hindi claims from X-Fact. They are nearly all false, so only recall can be tested."""
    parts = []
    for name in ("train.all", "dev.all", "test.all", "ood"):
        raw = pd.read_csv(
            folder / f"{name}.tsv", sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False,
            usecols=["language", "site", "claim", "label"], encoding="utf-8",
        )
        raw = raw[raw["language"] == "hi"]
        label = [1 if v in XFACT_FAKE else None for v in raw["label"]]
        parts.append(_frame(raw["claim"].tolist(), label, "hi", "xfact_hi", origin=raw["site"].tolist(), orig_split=name.split(".")[0], raw_label=raw["label"].tolist()))
    return pd.concat(parts, ignore_index=True)


def _zip_member(archive: zipfile.ZipFile, basename: str) -> bytes:
    """Read a file inside a zip by its base name (never writes to disk)."""
    for member in archive.namelist():
        if member.rsplit("/", 1)[-1] == basename and "__MACOSX" not in member:
            return archive.read(member)
    raise FileNotFoundError(basename)


def load_isot(folder: Path) -> pd.DataFrame:
    """Long English articles: Reuters (real) vs. sites flagged as unreliable (fake)."""
    with zipfile.ZipFile(folder / "isot.zip") as archive:
        parts = []
        for name, label in (("Fake.csv", 1), ("True.csv", 0)):
            raw = pd.read_csv(io.BytesIO(_zip_member(archive, name)), dtype=str, keep_default_na=False)
            parts.append(
                _frame(raw["text"].tolist(), [label] * len(raw), "en", "isot", origin=raw["subject"].tolist(), raw_label=[name] * len(raw), title=raw["title"].tolist())
            )
    return pd.concat(parts, ignore_index=True)


def load_llamalens_hi(folder: Path) -> pd.DataFrame:
    """Hindi articles, fake = fact-check write-ups (rejected: audited only)."""
    records = json.loads((folder / "fake_news_test.json").read_text(encoding="utf-8"))
    label = [{"Fake": 1, "Real": 0}.get(r["output"]) for r in records]
    return _frame([r["input"] for r in records], label, "hi", "llamalens_hi", orig_split="test", raw_label=[r["output"] for r in records])


def load_zenodo_hi(folder: Path) -> pd.DataFrame:
    """Hindi articles, fake = fact-check write-ups (rejected: audited only)."""
    text: list[str] = []
    label: list[int | None] = []
    with zipfile.ZipFile(folder / "hindi_news.zip") as archive:
        for info in archive.infolist():
            parts = info.filename.split("/")
            if info.is_dir() or not info.file_size or "__MACOSX" in parts:
                continue
            kind = {"Hindi_fake_news": 1, "Hindi_real_news": 0}.get(parts[0])
            if kind is None:
                continue
            text.append(archive.read(info).decode("utf-8", errors="replace"))
            label.append(kind)
    return _frame(text, label, "hi", "zenodo_hi", raw_label=["fake" if v else "real" for v in label])


def load_bfnk(folder: Path) -> pd.DataFrame:
    """Hindi rows of BharatFakeNewsKosh (rejected). Label meaning is undocumented, so unlabelled."""
    with zipfile.ZipFile(folder / "bharatfakenewskosh.zip") as archive:
        name = next(n for n in archive.namelist() if n.endswith(".xlsx"))
        raw = _read_xlsx(archive.read(name))
    raw = raw[raw["Language"] == "Hindi"]
    return _frame(
        raw["Statement"].fillna("").astype(str).tolist(), [None] * len(raw), "hi", "bfnk",
        origin=raw["Fact_Check_Source"].tolist(), raw_label=raw["Label"].astype(str).tolist(),
    )


# ------------------------------------------------------------------ registry ---


@dataclass(frozen=True)
class View:
    """One dataset as the project uses it.

    role: "train"    may be used to train models
          "test"     only ever used to evaluate
          "evidence" rejected: kept only to document why in the report
    """

    name: str
    source: str  # key in sources.SOURCES (the download folder)
    role: str
    loader: Callable[[Path], pd.DataFrame]


VIEWS: dict[str, View] = {
    v.name: v
    for v in [
        View("claimreview", "claimreview", "train", load_claimreview),
        View("constraint_hi", "constraint_hi", "train", load_constraint_hi),
        View("bsakash_real", "bsakash_hi", "train", load_bsakash_real),
        View("constraint_en", "constraint_en", "train", load_constraint_en),
        View("ifnd", "ifnd", "train", load_ifnd),
        View("liar2", "liar2", "test", load_liar2),
        View("xfact_hi", "xfact", "test", load_xfact_hi),
        View("isot", "isot", "test", load_isot),
        View("bsakash_fake", "bsakash_hi", "evidence", load_bsakash_fake),
        View("llamalens_hi", "llamalens_hi", "evidence", load_llamalens_hi),
        View("zenodo_hi", "zenodo_hi", "evidence", load_zenodo_hi),
        View("bfnk", "bfnk", "evidence", load_bfnk),
    ]
}


def load_view(name: str, raw_dir: Path) -> pd.DataFrame:
    """Load a dataset view by name from `raw_dir` (normally data/raw)."""
    view = VIEWS[name]
    return view.loader(raw_dir / view.source)
