"""Where every dataset comes from, pinned to an exact version.

GitHub and Hugging Face links contain a commit ID, so the file can never change
under us. The other hosts have no versions, so `data/manifest.json` records a
SHA-256 fingerprint of each download and later runs check against it.
"""

from __future__ import annotations

from dataclasses import dataclass

GH = "https://raw.githubusercontent.com"
HF = "https://huggingface.co/datasets"

_CONSTRAINT_HI = "mohit19014/Hindi-Hostility-Detection-CONSTRAINT-2021/fda938f4dc46a648d12d82c6dcdf5ef683281dc9"
_BSAKASH = "BSAkash/Hindi-Fake-News-Detection-Dataset/e297b4b3b98c15f2a6ea7f72840668f1341e611a"
_CONSTRAINT_EN = "diptamath/covid_fake_news/030deba36d118c124709fd72d7d5f14c7bc69053"
_XFACT = "utahnlp/x-fact/c58b1ea78753977528485469428ff356a4b837e4"
_IFND = "rathore11/IndianNews/resolve/6e49442a3030fb804b2267a60b1553738859fdbf"
_LIAR2 = "chengxuphd/liar2/resolve/12ad1a68e4256d0fab1701396e18873393cdc248"
_LLAMALENS = "QCRI/LlamaLens-Hindi/resolve/f5a1ded673989957ad50f2fbd487ec15b7a2736b"


@dataclass(frozen=True)
class Source:
    """One downloadable dataset: a folder name and the files inside it."""

    key: str
    title: str
    licence: str
    files: dict[str, str]  # file name on disk -> URL
    pinned: bool  # True if the URL is tied to a fixed version


SOURCES: dict[str, Source] = {
    s.key: s
    for s in [
        Source(
            "claimreview",
            "Google Fact Check Tools ClaimReview feed (claims rated by fact-checkers)",
            "Not stated in the feed; each claim belongs to its fact-checking publisher",
            {"claimreview.json": "https://storage.googleapis.com/datacommons-feeds/claimreview/latest/data.json"},
            pinned=False,
        ),
        Source(
            "constraint_hi",
            "CONSTRAINT-2021 Hindi hostility posts (Bhardwaj et al.)",
            "Research use only, cite arXiv:2011.03588",
            {f"{n}.csv": f"{GH}/{_CONSTRAINT_HI}/Dataset/{n}.csv" for n in ("train", "valid", "test")},
            pinned=True,
        ),
        Source(
            "bsakash_hi",
            "Hindi Fake News Detection Dataset (Akash et al.)",
            "MIT",
            {f"{n}.xlsx": f"{GH}/{_BSAKASH}/{n}.xlsx" for n in ("authentic", "fake")},
            pinned=True,
        ),
        Source(
            "constraint_en",
            "CONSTRAINT-2021 English COVID-19 posts (copy by diptamath)",
            "MIT on the repository; original data from Patwa et al.",
            {n: f"{GH}/{_CONSTRAINT_EN}/data/{n}" for n in ("Constraint_Train.csv", "Constraint_Val.csv", "english_test_with_labels.csv")},
            pinned=True,
        ),
        Source(
            "ifnd",
            "IFND Indian Fake News Dataset (Sharma and Garg), Hugging Face copy",
            "Original: research use only; the copy says Apache-2.0",
            {"IFND.csv": f"{HF}/{_IFND}/IFND.csv"},
            pinned=True,
        ),
        Source(
            "liar2",
            "LIAR2 (Xu and Kechadi), PolitiFact statements",
            "Apache-2.0",
            {f"{n}.csv": f"{HF}/{_LIAR2}/{n}.csv" for n in ("train", "valid", "test")},
            pinned=True,
        ),
        Source(
            "xfact",
            "X-Fact multilingual claims (Gupta and Srikumar), Hindi rows used",
            "MIT",
            {n: f"{GH}/{_XFACT}/data/x-fact/{n}" for n in ("train.all.tsv", "dev.all.tsv", "test.all.tsv", "ood.tsv")},
            pinned=True,
        ),
        Source(
            "isot",
            "ISOT Fake News Dataset (University of Victoria)",
            "Not stated by UVic; a Kaggle copy says CC BY-NC-SA 4.0",
            {"isot.zip": "https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2023/03/News-_dataset.zip"},
            pinned=False,
        ),
        # The three below are NOT used for training. They are downloaded only so the
        # report can show, with numbers, why they were rejected.
        Source(
            "llamalens_hi",
            "LlamaLens Hindi fake-news test split (rejected)",
            "CC BY-NC-SA 4.0",
            {"fake_news_test.json": f"{HF}/{_LLAMALENS}/fake-news/test.json"},
            pinned=True,
        ),
        Source(
            "zenodo_hi",
            "Zenodo Hindi fake/real news articles (rejected)",
            "CC BY 4.0",
            {"hindi_news.zip": "https://zenodo.org/api/records/11408513/files/Hindi_F%26R_News.zip/content"},
            pinned=False,
        ),
        Source(
            "bfnk",
            "BharatFakeNewsKosh (rejected)",
            "CC BY-NC 4.0",
            {"bharatfakenewskosh.zip": "https://www.kaggle.com/api/v1/datasets/download/man2191989/bharatfakenewskosh"},
            pinned=False,
        ),
    ]
}
